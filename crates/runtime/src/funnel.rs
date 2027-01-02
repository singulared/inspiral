//! The funnel: every launch of a listed kernel is `issue`'s, the one
//! caller of hipModuleLaunchKernel for them. A launch is a `Dispatch`: a symbol (`KernelId`), its geometry and its
//! entry's `Args` (`abi::k::<entry>::Args`) as bytes. kernels.rs's launchers are pure functions that return them.
//! `Dispatch::new` and `Dispatches::add`, the only makers of one, copy the `Args` in once, where the dispatch is
//! returned or held, and refuse a symbol of another entry and a null pointer in a field the list does not say `Maybe`
//! or `MaybeOut`, so `issue` checks nothing. `issue_on` reads a launcher's
//! result where it lies: a launcher of one launch copies its bytes that once; one of several (or of none) moves its
//! `Dispatches` once more, into its caller's result (a return by value, which Rust does not elide).
//! kernelParams point into the bytes at the list's offsets (`FIELDS`), in a fixed array of `FIELDS_MAX`, so nothing
//! is allocated, and `extra` is never used (it would blind the launch capture and take a short buffer silently).
//! `issue` also counts the notes dispatches carry: the Rust ops' runs per layer. LEGACY's kernels are
//! launched by hand in legacy.rs; lib.rs's tests hold every other launch to this file. A launch of the ops is
//! lowered where its plan is finished: its dispatches, or its one product for a BLAS library (`Blas`), are made then
//! (`lower_into`, `lower_blas`) and held by the plan's tape, their pointer arguments placeholders until the plan is
//! bound (`pointers`, `point`), and a run issues them from there, to the kernels and the stream it asked for once
//! (`Issuer`).

use std::array::from_fn;
#[cfg(any(test, feature = "test-support"))]
use std::cell::RefCell;
use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::ops::{Deref, DerefMut};
use std::ptr::{null_mut, NonNull};
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};

use inspiral_kernel_abi::{for_each_kernel, k, FieldInfo, Kernel, KernelId, Kind, ARGS_MAX, ENTRIES, FIELDS_MAX,
                          N_KERNELS};

#[cfg(any(test, feature = "test-support"))]
use super::exec::Step;
use super::kernels::{self, Gpu};
use super::{blaslt, hipblas, rocblas};

/// A stream a launch goes on. Never the null stream: work there is unordered with ggml's non-blocking streams and the
/// executor's (ops.rs's contract).
#[derive(Clone, Copy)]
pub struct Stream(NonNull<c_void>);

impl Stream {
    /// `s`, or None for the null stream
    pub fn new(s: *mut c_void) -> Option<Stream> { NonNull::new(s).map(Stream) }

    pub fn as_ptr(self) -> *mut c_void { self.0.as_ptr() }
}

/// A kernel function of the loaded module: never null; process-wide and immutable once loaded.
#[derive(Clone, Copy)]
pub struct Function(NonNull<c_void>);

// a function handle is the HIP runtime's, the same on every thread
unsafe impl Send for Function {}
unsafe impl Sync for Function {}

impl Function {
    /// `f`, or None for a null handle
    pub fn new(f: *mut c_void) -> Option<Function> { NonNull::new(f).map(Function) }

    pub fn as_ptr(self) -> *mut c_void { self.0.as_ptr() }
}

/// A launch's geometry: the grid, the block's width (every kernel's block is one row of threads) and the dynamic LDS
/// bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Geom {
    pub grid: [u32; 3],
    pub block: u32,
    pub lds: u32,
}

/// An entry's `Args`, which name their entry: what `Dispatch::new` takes, so the entry it launches follows from them.
///
/// # Safety
///
/// `Dispatch::new` reads the arguments' bytes by `K::ENTRY` and checks no more of it than its symbols. So for each
/// symbol in `K::ENTRY.ids`, `K::ENTRY.fields` are the parameters of its kernel, as the list has them
/// (`KernelId::entry`). Each field lies within `Self`, over bytes that every value of `Self` initializes, never
/// padding, and within `ARGS_MAX`.
///
/// The entries of the list have theirs from the list's macro. Others say that they keep this:
///
/// ```
/// # use inspiral_kernel_abi::{FieldInfo, Kernel, KernelId};
/// # use inspiral_runtime::funnel::EntryArgs;
/// # #[derive(Clone, Copy)]
/// # struct Args;
/// # struct K;
/// # impl Kernel for K {
/// #     type Args = Args;
/// #     const NAME: &'static str = "none";
/// #     const IDS: &'static [KernelId] = &[];
/// #     const FIELDS: &'static [FieldInfo] = &[];
/// # }
/// unsafe impl EntryArgs for Args { type K = K; }
/// ```
///
/// Safe code cannot:
///
/// ```compile_fail,E0200
/// # use inspiral_kernel_abi::{FieldInfo, Kernel, KernelId};
/// # use inspiral_runtime::funnel::EntryArgs;
/// # #[derive(Clone, Copy)]
/// # struct Args;
/// # struct K;
/// # impl Kernel for K {
/// #     type Args = Args;
/// #     const NAME: &'static str = "none";
/// #     const IDS: &'static [KernelId] = &[];
/// #     const FIELDS: &'static [FieldInfo] = &[];
/// # }
/// impl EntryArgs for Args { type K = K; }
/// ```
pub unsafe trait EntryArgs: Copy {
    type K: Kernel<Args = Self>;
}

macro_rules! entry_args {
    ($( $entry:ident [$($ids:tt)*] { $($fields:tt)* } )*) => {
        // the list's macro makes `Args` and `FIELDS` from the same fields (abi's layout test holds their offsets)
        $( unsafe impl EntryArgs for k::$entry::Args { type K = k::$entry::K; } )*
    };
}
for_each_kernel!(entry_args);

/// An entry's `Args` as bytes: each field's at its offset in the list (`FIELDS`), zero between and after them.
#[repr(C, align(8))]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ArgBytes(pub [u8; ARGS_MAX]);

/// One launch of a listed kernel, all that `issue` needs: the symbol, its geometry, its arguments' bytes, and the note
/// it counts when issued (`lower_noted`). `what` names the launch in an error, as its launcher always has. Its fields
/// are this file's, made by `new` and `Dispatches::add` alone, so every dispatch has passed their refusals.
#[must_use = "a dispatch launches nothing until it is issued"]
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Dispatch {
    id: KernelId,
    geom: Geom,
    args: ArgBytes,
    note: Option<(NoteOp, u16)>,
    what: &'static str,
}

impl Dispatch {
    /// Symbol `id` launched with `a` at `geom`, the fields' bytes copied once (`take`, whose refusals are its own).
    pub fn new<A: EntryArgs>(id: KernelId, geom: Geom, a: &A, what: &'static str) -> Result<Dispatch, String> {
        let mut d = Dispatch { id, geom, args: ArgBytes([0; ARGS_MAX]), note: None, what };
        d.take(a)?;
        Ok(d)
    }

    /// `a`'s fields into the bytes, each at its offset in the list. Refused: a symbol of another entry, a null pointer
    /// in a field that is not `Maybe` or `MaybeOut`, and 2^32 threads or more along x. HIP multiplies the grid by the
    /// block in 32 bits, so it would launch the low word's part of the work, and its own check of the product, which
    /// comes after, passes. A grid y or z past HIP's limit is HIP's Err at the run.
    #[inline(always)]
    fn take<A: EntryArgs>(&mut self, a: &A) -> Result<(), String> {
        let (entry, id, what) = (<A::K as Kernel>::ENTRY, self.id, self.what);
        let sym = || id.name().to_string_lossy();
        if !entry.ids.contains(&id) {
            return Err(format!("{what}: {} is launched as {}, its entry is {}", sym(), entry.name, id.entry().name));
        }
        let (blocks, threads) = (self.geom.grid[0], self.geom.block);
        if blocks.checked_mul(threads).is_none() {
            return Err(format!("{what}: {blocks} blocks of {threads} threads: more than a launch takes"));
        }
        let base = (a as *const A).cast::<u8>();
        for f in entry.fields {
            let (at, size) = (f.offset as usize, f.size as usize);
            // the field's bytes alone, as padding is uninitialized: the repr(C) `Args` holds them at the offset
            // `FIELDS` gives (abi's layout test)
            let field = unsafe { slice::from_raw_parts(base.add(at), size) };
            self.args.0[at..at + size].copy_from_slice(field);
            if matches!(f.kind, Kind::In | Kind::Out | Kind::InOut) && field.iter().all(|&b| b == 0) {
                return Err(format!("{what}: {}'s {} ({:?}) is null: only Maybe and MaybeOut fields may be", sym(),
                                   f.name, f.kind));
            }
        }
        Ok(())
    }

    /// Its pointer arguments, each with its field and its value, a null one too: what a tape relocates.
    pub(super) fn pointers(&self) -> impl Iterator<Item = (&'static FieldInfo, usize)> + '_ {
        FIELDS_OF[self.id as usize].iter().filter(|f| f.kind.pointer()).map(move |f| {
            let at = f.offset as usize;
            (f, usize::from_ne_bytes(from_fn(|k| self.args.0[at + k])))
        })
    }

    /// The pointer argument at byte `at` of the arguments pointed at `to`: a relocation, applied.
    pub(super) fn point(&mut self, at: u8, to: usize) {
        self.args.0[at as usize..at as usize + size_of::<usize>()].copy_from_slice(&to.to_ne_bytes());
    }

    /// The launch's name in an error.
    pub(super) fn what(&self) -> &'static str { self.what }

    /// The launch as a golden's line holds it: its symbol and geometry, then each argument under its field's name in
    /// hex, a pointer whole and a value's four bytes as a word, then its note.
    #[cfg(test)]
    pub(super) fn text(&self) -> String {
        let Geom { grid: [gx, gy, gz], block, lds } = self.geom;
        let mut s = format!("{} grid {gx}x{gy}x{gz} block {block} lds {lds}", self.id.name().to_string_lossy());
        for f in FIELDS_OF[self.id as usize] {
            let bytes = &self.args.0[f.offset as usize..(f.offset + f.size) as usize];
            s += &format!(" {}={:#x}", f.name, bytes.iter().rev().fold(0u64, |v, &b| v << 8 | b as u64));
        }
        s + &self.note.map_or(String::new(), |(op, layer)| format!(" note={op:?}@{layer}"))
    }
}

/// A launcher's one launch, as `issue_on` and `Dispatches::push` take launches.
impl AsRef<[Dispatch]> for Dispatch {
    fn as_ref(&self) -> &[Dispatch] { slice::from_ref(self) }
}

impl AsMut<[Dispatch]> for Dispatch {
    fn as_mut(&mut self) -> &mut [Dispatch] { slice::from_mut(self) }
}

/// Up to N dispatches in launch order, held in place: what a launcher of several launches (or of none) returns, so a
/// launch allocates nothing. One past N is refused, never dropped.
#[must_use = "dispatches launch nothing until they are issued"]
#[derive(Clone, Copy)]
pub struct Dispatches<const N: usize> {
    n: usize,
    d: [MaybeUninit<Dispatch>; N],
}

impl<const N: usize> Dispatches<N> {
    /// none
    pub const fn new() -> Dispatches<N> { Dispatches { n: 0, d: [const { MaybeUninit::uninit() }; N] } }

    /// Symbol `id` launched with `a` at `geom`, alone (`add`).
    pub fn one<A: EntryArgs>(id: KernelId, geom: Geom, a: &A, what: &'static str) -> Result<Dispatches<N>, String> {
        let mut ds = Dispatches::new();
        ds.add(id, geom, a, what)?;
        Ok(ds)
    }

    /// Symbol `id` launched with `a` at `geom` after the others, made in its place (`take`'s refusals); one past N
    /// refused.
    pub fn add<A: EntryArgs>(&mut self, id: KernelId, geom: Geom, a: &A, what: &'static str) -> Result<(), String> {
        let slot = self.d.get_mut(self.n).ok_or_else(|| format!("{what}: more than {N} launches"))?;
        slot.write(Dispatch { id, geom, args: ArgBytes([0; ARGS_MAX]), note: None, what }).take(a)?;
        self.n += 1;
        Ok(())
    }

    /// A launcher's launches (its `Dispatch` or `Dispatches`) after the others, in their order, each copied into its
    /// place from where it lies; the launcher's refusal is returned, and one past N refused.
    pub fn push<D: AsRef<[Dispatch]>>(&mut self, ds: Result<D, String>) -> Result<(), String> {
        let ds = ds.as_ref().map_err(String::clone)?.as_ref();
        for d in ds {
            let slot = self.d.get_mut(self.n).ok_or_else(|| format!("{}: more than {N} launches", d.what))?;
            slot.write(*d);
            self.n += 1;
        }
        Ok(())
    }
}

impl<const N: usize> Default for Dispatches<N> {
    fn default() -> Dispatches<N> { Dispatches::new() }
}

impl<const N: usize> Deref for Dispatches<N> {
    type Target = [Dispatch];

    fn deref(&self) -> &[Dispatch] {
        // the first n are written (`add`, `push`)
        unsafe { slice::from_raw_parts(self.d.as_ptr().cast::<Dispatch>(), self.n) }
    }
}

impl<const N: usize> DerefMut for Dispatches<N> {
    fn deref_mut(&mut self) -> &mut [Dispatch] {
        unsafe { slice::from_raw_parts_mut(self.d.as_mut_ptr().cast::<Dispatch>(), self.n) }
    }
}

impl<const N: usize> AsRef<[Dispatch]> for Dispatches<N> {
    fn as_ref(&self) -> &[Dispatch] { self }
}

impl<const N: usize> AsMut<[Dispatch]> for Dispatches<N> {
    fn as_mut(&mut self) -> &mut [Dispatch] { self }
}

/// Launch `d` on `s`, then count its note.
pub unsafe fn issue(gpu: &Gpu, s: Stream, d: &Dispatch) -> Result<(), String> {
    let Geom { grid: [gx, gy, gz], block, lds } = d.geom;
    let (hip, f) = (gpu.hip, gpu.table.function(d.id));
    launched(d, |p| hip.check((hip.module_launch_kernel)(f.as_ptr(), gx, gy, gz, block, 1, 1, lds, s.as_ptr(), p,
                                                         null_mut()), d.what))
}

/// `launch` given `d`'s kernelParams, then `d`'s note counted if it launched: `issue`'s body but the HIP call.
fn launched(d: &Dispatch, launch: impl FnOnce(*mut *mut c_void) -> Result<(), String>) -> Result<(), String> {
    let mut p = [null_mut(); FIELDS_MAX];
    params(d, &mut p);
    launch(p.as_mut_ptr())?;
    count(d.note);
    Ok(())
}

/// A launcher's result issued on `stream` directly, as a per-operation test launches: its refusal as it is, else its
/// launches read where they lie, in their order up to the first error, after the loaded kernels and the stream (named
/// by the first launch); nothing at all for none.
pub unsafe fn issue_on<D: AsRef<[Dispatch]>>(stream: *mut c_void, ds: Result<D, String>) -> Result<(), String> {
    // borrowed where it lies, not moved out of the result (a copy); a refusal's text is the launcher's
    let ds = ds.as_ref().map_err(String::clone)?.as_ref();
    let Some(first) = ds.first() else { return Ok(()) };
    let to = Issuer::new(stream, first.what)?;
    ds.iter().try_for_each(|d| unsafe { to.kernel(d) })
}

/// Where launches are issued: the loaded kernels and a stream, asked for once for all of them, or a test's tap.
#[derive(Clone, Copy)]
pub(super) enum Issuer {
    Device(&'static Gpu, Stream),
    #[cfg(any(test, feature = "test-support"))]
    Tap,
}

impl Issuer {
    /// To `stream` (`ready`; `what` names the launches in an error), or to this thread's tap where a test set one.
    pub(super) fn new(stream: *mut c_void, what: &str) -> Result<Issuer, String> {
        #[cfg(any(test, feature = "test-support"))]
        if TAP.with(|t| t.borrow().is_some()) { return Ok(Issuer::Tap); }
        let (gpu, s) = ready(stream, what)?;
        Ok(Issuer::Device(gpu, s))
    }

    /// `d` launched, then its note counted (`issue`).
    pub(super) unsafe fn kernel(self, d: &Dispatch) -> Result<(), String> {
        match self {
            Issuer::Device(gpu, s) => unsafe { issue(gpu, s, d) },
            #[cfg(any(test, feature = "test-support"))]
            Issuer::Tap => launched(d, |_| tap(Step::Kernel(*d))),
        }
    }

    /// `b` handed to its library.
    pub(super) unsafe fn blas(self, b: &Blas) -> Result<(), String> {
        match self {
            Issuer::Device(_, s) => unsafe { b.issue(s) },
            #[cfg(any(test, feature = "test-support"))]
            Issuer::Tap => tap(Step::Blas(*b)),
        }
    }
}

/// One product of a BLAS library, all that its wrapper needs: its numbers and its three operands, the two factors and
/// the result, each a tensor's first byte. The wrapper makes the call at the run and looks up there what is not the
/// launch's: the library, its handle, the shape's plan or solution.
#[must_use = "a product computes nothing until it is issued"]
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Blas { gemm: Gemm, at: [usize; 3] }

/// A product's numbers, by its library: what the wrapper takes.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Gemm {
    /// hipBLAS as ggml calls it, in f16 (`half`: `hgemm_like_ggml`) or f32 (`sgemm_like_ggml`)
    Hip { half: bool, m: i32, n: i32, k: i32, lda: i32, stride_a: i64, ldb: i32, stride_b: i64, batch: i32 },
    /// hipBLASLt
    Lt { k: u64, n: u64, m: u64 },
    Roc(rocblas::Gemm),
}

/// A product's operands as the fields a tape relocates (`Dispatch::pointers`): the factors read, the result written
/// whole, as beta is 0.
static OPERANDS: [FieldInfo; 3] = [FieldInfo { name: "a", offset: 0, size: 8, kind: Kind::In },
                                   FieldInfo { name: "b", offset: 8, size: 8, kind: Kind::In },
                                   FieldInfo { name: "c", offset: 16, size: 8, kind: Kind::Out }];

impl Blas {
    /// Its pointer arguments, each with its field and its value (`Dispatch::pointers`).
    pub(super) fn pointers(&self) -> impl Iterator<Item = (&'static FieldInfo, usize)> + '_ {
        OPERANDS.iter().zip(self.at)
    }

    /// The operand at byte `at` pointed at `to`: a relocation, applied.
    pub(super) fn point(&mut self, at: u8, to: usize) { self.at[at as usize / size_of::<usize>()] = to; }

    /// Its launch's name, for an error.
    pub(super) fn what(&self) -> &'static str { self.gemm.what() }

    /// The library's call on `s`, by its wrapper.
    unsafe fn issue(&self, s: Stream) -> Result<(), String> {
        let ([a, b, c], s) = (self.at, s.as_ptr());
        unsafe {
            match self.gemm {
                Gemm::Hip { half: false, m, n, k, lda, stride_a, ldb, stride_b, batch } => {
                    hipblas::sgemm_like_ggml(s, m, n, k, a as *const f32, lda, stride_a, b as *const f32, ldb,
                                             stride_b, c as *mut f32, batch)
                }
                Gemm::Hip { half: true, m, n, k, lda, stride_a, ldb, stride_b, batch } => {
                    hipblas::hgemm_like_ggml(s, m, n, k, a as *const u16, lda, stride_a, b as *const u16, ldb,
                                             stride_b, c as *mut u16, batch)
                }
                Gemm::Lt { k, n, m } => {
                    blaslt::run(k, n, m, a as *const c_void, b as *const c_void, c as *mut c_void, s)
                }
                Gemm::Roc(g) => rocblas::run(g, a as *const c_void, b as *const c_void, c as *mut c_void, s),
            }
        }
    }

    /// The product as a golden's line holds it: its numbers, then its operands in hex.
    #[cfg(test)]
    pub(super) fn text(&self) -> String {
        let [a, b, c] = self.at;
        format!("{:?} a={a:#x} b={b:#x} c={c:#x}", self.gemm)
    }
}

impl Gemm {
    /// The launch that makes it.
    fn what(&self) -> &'static str {
        match self {
            Gemm::Hip { half: false, .. } => "sgemm",
            Gemm::Hip { half: true, .. } => "hgemm",
            Gemm::Lt { .. } => "dense_gemm",
            Gemm::Roc(_) => "dense_gemm_rb",
        }
    }
}

/// What a lowered launch hands its sink, read where it lies.
#[derive(Clone, Copy)]
pub enum Made<'a> { Kernel(&'a Dispatch), Blas(&'a Blas) }

/// What a lowered launch hands its steps to, in their order, where its plan is finished (`lower_into`, `lower_blas`).
pub type Sink<'a> = &'a mut dyn FnMut(Made);

/// A launcher's result handed to `sink`, a lowered launch's form of `issue_on`: its refusal as it is, else its
/// launches in their order, read where they lie; nothing is issued, and neither the kernels nor a stream are asked for.
pub fn lower_into<D: AsRef<[Dispatch]>>(sink: Sink, ds: Result<D, String>) -> Result<(), String> {
    ds.as_ref().map_err(String::clone)?.as_ref().iter().for_each(|d| sink(Made::Kernel(d)));
    Ok(())
}

/// The product `gemm` of the factors `a` and `b` into `c` handed to `sink`. Refused: a null operand, as `Dispatch`
/// refuses one in a field that may not be.
pub fn lower_blas(sink: Sink, gemm: Gemm, a: *const c_void, b: *const c_void, c: *mut c_void) -> Result<(), String> {
    let at = [a as usize, b as usize, c as usize];
    if at.contains(&0) { return Err(format!("{}: a null operand", gemm.what())); }
    sink(Made::Blas(&Blas { gemm, at }));
    Ok(())
}

/// `lower_into` for a node of a Rust op: its first launch carries the node's note, one run of `op` in `layer`, which
/// `issue` counts each time that launch is made (none: nothing counted).
pub fn lower_noted<D: AsRef<[Dispatch]> + AsMut<[Dispatch]>>(sink: Sink, mut ds: Result<D, String>, op: NoteOp,
                                                              layer: u32) -> Result<(), String> {
    if let Ok(ds) = &mut ds { noted(ds.as_mut(), op, layer) }
    lower_into(sink, ds)
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// A test's tap (`tapped`): the launches issued on this thread while one is set
    static TAP: RefCell<Option<Vec<Step>>> = const { RefCell::new(None) };
}

/// The tests' reading of what a run issues, where no host has the kernels: every launch `f` issues on this thread
/// (`Issuer`'s, a tape's and `issue_on`'s alike), in order, handed over in place of the device: a kernel's with its
/// kernelParams made and its note counted as `issue` does, a product with no library opened.
#[cfg(any(test, feature = "test-support"))]
pub fn tapped<R>(f: impl FnOnce() -> R) -> (R, Vec<Step>) {
    TAP.with(|t| *t.borrow_mut() = Some(Vec::new()));
    let r = f();
    (r, TAP.with(|t| t.borrow_mut().take()).unwrap_or_default())
}

/// `step` handed to this thread's tap.
#[cfg(any(test, feature = "test-support"))]
fn tap(step: Step) -> Result<(), String> {
    TAP.with(|t| if let Some(issued) = t.borrow_mut().as_mut() { issued.push(step) });
    Ok(())
}

/// The loaded kernels and `stream`, for issuing there; `what` names the launch, or the run, in an error.
pub fn ready(stream: *mut c_void, what: &str) -> Result<(&'static Gpu, Stream), String> {
    let gpu = kernels::gpu()?;
    Ok((gpu, Stream::new(stream).ok_or_else(|| format!("{what}: the null stream"))?))
}

/// kernelParams for `d` in `p` (null slots): slot i is field i's address in `d.args`, the slots past the entry's
/// fields left null.
fn params(d: &Dispatch, p: &mut [*mut c_void; FIELDS_MAX]) {
    let base = d.args.0.as_ptr();
    for (slot, f) in p.iter_mut().zip(FIELDS_OF[d.id as usize]) {
        *slot = base.wrapping_add(f.offset as usize) as *mut c_void;
    }
}

/// Each symbol's fields by `KernelId`, its entry's (`KernelId::fields`) as a table: what `params` reads at every
/// launch, an index where `fields` is a call into the abi crate.
static FIELDS_OF: [&[FieldInfo]; N_KERNELS] = {
    let mut of: [&[FieldInfo]; N_KERNELS] = [&[]; N_KERNELS];
    let mut e = 0;
    while e < ENTRIES.len() {
        let mut i = 0;
        while i < ENTRIES[e].ids.len() {
            of[ENTRIES[e].ids[i] as usize] = ENTRIES[e].fields;
            i += 1;
        }
        e += 1;
    }
    of
};

/// Per-layer bookkeeping of the Rust ops in the model (the sparse attention, the indexer and the KDA scan): how
/// many times each layer's node ran, counted from the note on its first launch when `issue` makes it (a node that
/// launches nothing counts nothing). One block of MAX_LAYERS counters per op.
pub const MAX_LAYERS: usize = 64;

/// The op a note counts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NoteOp { SparseAttn = 0, Indexer = 1, Kda = 2 }

const OPS: usize = 3;
static NOTES: [AtomicU64; OPS * MAX_LAYERS] = [const { AtomicU64::new(0) }; OPS * MAX_LAYERS];

fn slot(op: NoteOp, layer: usize) -> usize { op as usize * MAX_LAYERS + layer.min(MAX_LAYERS - 1) }

/// The first of `ds` given the note of one run of `op` in `layer` (`lower_noted`'s); a layer past u16 counts in the
/// last slot, as one past MAX_LAYERS does.
fn noted(ds: &mut [Dispatch], op: NoteOp, layer: u32) {
    if let Some(first) = ds.first_mut() { first.note = Some((op, u16::try_from(layer).unwrap_or(u16::MAX))) }
}

/// Count `note`'s run, if there is one: `issue`'s, after the launch. Host-side and lock-free: safe in a launch.
fn count(note: Option<(NoteOp, u16)>) {
    if let Some((op, layer)) = note { NOTES[slot(op, layer as usize)].fetch_add(1, Ordering::Relaxed); }
}

/// The run's per-layer launches of the sparse attention. Host side, after the last graph.
pub fn sa_report() -> Result<String, String> { report(NoteOp::SparseAttn, "sparse attention") }

/// Runs of the sparse attention over every layer so far, whichever of its kernels made them.
pub fn sa_launches() -> u64 {
    (0..MAX_LAYERS).map(|l| NOTES[slot(NoteOp::SparseAttn, l)].load(Ordering::Relaxed)).sum()
}

/// The same for the KDA layers' Rust kernels: launches of the scan.
pub fn kda_report() -> Result<String, String> { report(NoteOp::Kda, "KDA scan") }

/// The same for the lightning indexer: its launches.
pub fn lid_report() -> Result<String, String> { report(NoteOp::Indexer, "lightning indexer") }

fn report(op: NoteOp, what: &str) -> Result<String, String> {
    let mut lines = Vec::new();
    let mut launches = 0u64;
    for l in 0..MAX_LAYERS {
        let n = NOTES[slot(op, l)].load(Ordering::Relaxed);
        if n == 0 { continue; }
        launches += n;
        lines.push(format!("layer {l}: {n} launches"));
    }
    Ok(format!("{what} (Rust): {launches} launches over {} layers\n  {}", lines.len(), lines.join("\n  ")))
}

#[cfg(test)]
mod tests {
    use std::mem::{size_of, zeroed};
    use std::ptr::{null, null_mut};
    use std::slice;
    use std::sync::atomic::Ordering;

    use inspiral_kernel_abi::{for_each_kernel, k, Entry, In, Kernel, KernelId, Kind, Maybe, MaybeOut, Out, ARGS_MAX,
                              ENTRIES, FIELDS_MAX, N_KERNELS};

    use super::{issue_on, launched, lower_blas, lower_into, lower_noted, noted, params, slot, tapped, Dispatch,
                Dispatches, EntryArgs, Gemm, Geom, Made, NoteOp, MAX_LAYERS, NOTES};
    use crate::exec::Step;
    use crate::tests::non_test;

    const GEOM: Geom = Geom { grid: [3, 2, 1], block: 256, lds: 512 };

    /// A non-null stand-in for a device pointer, distinct per field.
    fn fake(offset: u8) -> usize { 0x7f00_0000_1000 + 0x100 * offset as usize }

    /// A value field's stand-in, distinct per field and never zero.
    fn word(offset: u8) -> u32 { 0xa5a5_0000 | offset as u32 }

    /// `a` with every field set to its stand-in: a pointer to `fake`'s, a value to `word`'s.
    fn filled<A: EntryArgs>(mut a: A) -> A {
        let base = (&mut a as *mut A).cast::<u8>();
        for f in <A::K as Kernel>::ENTRY.fields {
            let at = unsafe { base.add(f.offset as usize) };
            match (f.kind.pointer(), f.size) {
                (true, _) => unsafe { at.cast::<usize>().write_unaligned(fake(f.offset)) },
                (false, 4) => unsafe { at.cast::<u32>().write_unaligned(word(f.offset)) },
                (false, n) => panic!("{}: a {n}-byte value", f.name),
            }
        }
        a
    }

    /// `a` with field `i` zeroed: a null pointer.
    fn without<A: EntryArgs>(mut a: A, i: usize) -> A {
        let f = &<A::K as Kernel>::ENTRY.fields[i];
        unsafe { (&mut a as *mut A).cast::<u8>().add(f.offset as usize).cast::<usize>().write_unaligned(0) };
        a
    }

    /// A symbol of an entry other than `e`.
    fn stranger(e: &Entry) -> KernelId { ENTRIES.iter().find(|o| o.name != e.name).expect("two entries").ids[0] }

    /// One entry: each of its symbols' dispatch holds the `Args`' bytes at `FIELDS`' offsets and zeros elsewhere, the
    /// same made in place (`Dispatches::one`), and issue's kernelParams point at those bytes, the slots past them null;
    /// a symbol of another entry is refused; a null is refused in each In, Out and InOut field and taken in each Maybe
    /// and MaybeOut field, both ways. The symbols go to `seen`, the fields taking a null to `nullable` as
    /// "entry.field".
    fn check<A: EntryArgs>(a: A, seen: &mut Vec<KernelId>, nullable: &mut Vec<String>) {
        let e = <A::K as Kernel>::ENTRY;
        let a = filled(a);
        for &id in e.ids {
            let d = Dispatch::new(id, GEOM, &a, "t").unwrap_or_else(|err| panic!("{}: {err}", e.name));
            assert_eq!((d.id, d.geom, d.note, d.what), (id, GEOM, None, "t"), "{}", e.name);
            let mut fields = [false; ARGS_MAX];
            for f in e.fields {
                let (at, end) = (f.offset as usize, f.offset as usize + f.size as usize);
                assert!(end <= size_of::<A>(), "{}.{} past Args", e.name, f.name);
                let held = unsafe { slice::from_raw_parts((&a as *const A).cast::<u8>().add(at), end - at) };
                assert_eq!(d.args.0[at..end], *held, "{}.{}", e.name, f.name);
                fields[at..end].fill(true);
            }
            assert!(d.args.0.iter().zip(fields).all(|(&b, field)| field || b == 0), "{}: bytes off its fields", e.name);
            let one = Dispatches::<1>::one(id, GEOM, &a, "t").unwrap_or_else(|err| panic!("{}: {err}", e.name));
            assert_eq!((one.len(), one[0].id, one[0].geom, one[0].args), (1, id, GEOM, d.args), "{}", e.name);
            let base = d.args.0.as_ptr() as usize;
            let mut p = [null_mut(); FIELDS_MAX];
            params(&d, &mut p);
            for (i, &slot) in p.iter().enumerate() {
                match e.fields.get(i) {
                    Some(f) => assert_eq!(slot as usize, base + f.offset as usize, "{}.{}", e.name, f.name),
                    None => assert!(slot.is_null(), "{} slot {i} past its fields", e.name),
                }
            }
            seen.push(id);
        }
        let refused = Dispatch::new(stranger(&e), GEOM, &a, "t").unwrap_err();
        assert!(refused.contains(&format!("is launched as {}", e.name)), "{}: {refused}", e.name);
        for (i, f) in e.fields.iter().enumerate().filter(|(_, f)| f.kind.pointer()) {
            let r = Dispatch::new(e.ids[0], GEOM, &without(a, i), "t");
            let in_place = Dispatches::<1>::one(e.ids[0], GEOM, &without(a, i), "t");
            assert_eq!(in_place.as_ref().err(), r.as_ref().err(), "{}.{}", e.name, f.name);
            if matches!(f.kind, Kind::Maybe | Kind::MaybeOut) {
                assert!(r.is_ok(), "{}.{} ({:?}) refused a null", e.name, f.name, f.kind);
                nullable.push(format!("{}.{}", e.name, f.name));
            } else {
                let err = r.expect_err(&format!("{}.{} ({:?}) took a null", e.name, f.name, f.kind));
                assert!(err.contains(&format!("'s {} ({:?}) is null", f.name, f.kind)), "{err}");
            }
        }
    }

    macro_rules! every_entry {
        ($( $entry:ident [$($ids:tt)*] { $($fields:tt)* } )*) => {
            /// `check` over the list, each entry's `Args` zeroed (a field is a raw pointer or a 4-byte value).
            fn every_entry(seen: &mut Vec<KernelId>, nullable: &mut Vec<String>) {
                $( check(unsafe { zeroed::<k::$entry::Args>() }, seen, nullable); )*
            }
        };
    }
    for_each_kernel!(every_entry);

    #[test]
    fn dispatch_bytes_are_the_fields() {
        let (mut seen, mut nullable) = (Vec::new(), Vec::new());
        every_entry(&mut seen, &mut nullable);
        // every symbol once, in the list's order
        assert_eq!(seen.len(), N_KERNELS);
        assert!(seen.iter().enumerate().all(|(i, &id)| id as usize == i));
        // the fields a launcher's caller may pass null
        assert_eq!(nullable, ["exl3_rot.pre", "exl3_rot.post", "exl3_rot.y", "exl3_rot.y16",
                              "gated_residual_down.inject", "moe_combine.s", "sel_expand.cbase", "lid_select.cand"]);
    }

    /// exl3_rot as ops.rs launches it with no scales and an f32 output: three nulls, all Maybe or MaybeOut.
    fn rot() -> k::exl3_rot::Args {
        k::exl3_rot::Args { x: In(0x1000 as *const f32), pre: Maybe(null()), post: Maybe(null()),
                            y: MaybeOut(0x2000 as *mut f32), y16: MaybeOut(null_mut()), d: 128 }
    }

    #[test]
    fn refusals_name_the_launch_the_symbol_and_the_field() {
        assert!(Dispatch::new(KernelId::exl3_rot, GEOM, &rot(), "exl3_rot").is_ok());
        let x_null = k::exl3_rot::Args { x: In(null()), ..rot() };
        assert_eq!(Dispatch::new(KernelId::exl3_rot, GEOM, &x_null, "exl3_rot").unwrap_err(),
                   "exl3_rot: exl3_rot's x (In) is null: only Maybe and MaybeOut fields may be");
        assert_eq!(Dispatch::new(KernelId::rms_norm_256, GEOM, &rot(), "rms_norm").unwrap_err(),
                   "rms_norm: rms_norm_256 is launched as exl3_rot, its entry is rms_norm");
    }

    /// add_f32's `Args` for n floats.
    fn sum(n: u32) -> k::add_f32::Args {
        k::add_f32::Args { a: In(0x1000 as *const f32), b: In(0x2000 as *const f32), y: Out(0x3000 as *mut f32), n }
    }

    fn add(n: u32) -> Result<Dispatch, String> { Dispatch::new(KernelId::add_f32, GEOM, &sum(n), "add_f32") }

    #[test]
    fn dispatches_hold_their_bound_in_order() {
        let args = |ds: &[Dispatch]| ds.iter().map(|d| d.args).collect::<Vec<_>>();
        let made = |ns: &[u32]| ns.iter().map(|&n| add(n).unwrap().args).collect::<Vec<_>>();
        let mut ds = Dispatches::<4>::new();
        assert!(ds.is_empty());
        // made in place: the same as `Dispatch::new` makes
        ds.add(KernelId::add_f32, GEOM, &sum(1), "add_f32").unwrap();
        assert_eq!((ds[0].id, ds[0].geom, ds[0].note, ds[0].what), (KernelId::add_f32, GEOM, None, "add_f32"));
        ds.push(add(2)).unwrap();
        ds.push(Dispatches::<2>::one(KernelId::add_f32, GEOM, &sum(3), "add_f32")).unwrap();
        // `new`'s refusals, and a launcher's returned as it is: nothing is taken
        let x_null = k::add_f32::Args { a: In(null()), ..sum(4) };
        assert_eq!(ds.add(KernelId::add_f32, GEOM, &x_null, "add_f32").unwrap_err(),
                   "add_f32: add_f32's a (In) is null: only Maybe and MaybeOut fields may be");
        assert_eq!(ds.add(KernelId::scale, GEOM, &sum(4), "add_f32").unwrap_err(),
                   "add_f32: scale is launched as add_f32, its entry is scale");
        assert_eq!(ds.push(Err::<Dispatch, _>("add_f32: no elements".into())).unwrap_err(), "add_f32: no elements");
        assert_eq!(args(&ds), made(&[1, 2, 3]));
        // one past the bound is refused, and what was there stays
        let mut two = Dispatches::<2>::new();
        two.push(add(4)).unwrap();
        two.push(add(5)).unwrap();
        assert_eq!(ds.push(Ok(two)).unwrap_err(), "add_f32: more than 4 launches");
        assert_eq!(ds.add(KernelId::add_f32, GEOM, &sum(6), "add_f32").unwrap_err(), "add_f32: more than 4 launches");
        assert_eq!(ds.push(add(6)).unwrap_err(), "add_f32: more than 4 launches");
        assert_eq!(args(&ds), made(&[1, 2, 3, 4]));
        // a node's note goes on its first launch alone, and nowhere for none
        noted(&mut ds, NoteOp::Indexer, 7);
        assert_eq!(ds.iter().map(|d| d.note).collect::<Vec<_>>(), [Some((NoteOp::Indexer, 7)), None, None, None]);
        noted(&mut Dispatches::<1>::new(), NoteOp::Kda, 1);
    }

    #[test]
    fn issue_counts_a_note_once_its_launch_is_made() {
        // layer 70 is past MAX_LAYERS, so it counts in the last layer's slot, which nothing else in the tests counts in
        let read = || NOTES[slot(NoteOp::Kda, MAX_LAYERS - 1)].load(Ordering::Relaxed);
        let before = read();
        let mut d = add(9).unwrap();
        noted(d.as_mut(), NoteOp::Kda, 70);
        // made and noted: nothing counted
        assert_eq!((d.note, read()), (Some((NoteOp::Kda, 70)), before));
        // the launch gets kernelParams pointing at the dispatch's bytes; a failed launch counts nothing
        let at = d.args.0.as_ptr() as usize;
        let failed = launched(&d, |p| {
            let p = unsafe { slice::from_raw_parts(p, 3) };
            assert_eq!(p.iter().map(|&q| q as usize - at).collect::<Vec<_>>(), [0, 8, 16]);
            Err("add_f32: hipErrorLaunchFailure".into())
        });
        assert_eq!((failed.unwrap_err().as_str(), read()), ("add_f32: hipErrorLaunchFailure", before));
        // a made launch counts its note once; a dispatch without one counts nothing
        launched(&d, |_| Ok(())).unwrap();
        launched(&add(9).unwrap(), |_| Ok(())).unwrap();
        assert_eq!(read(), before + 1);
        // a layer past u16 keeps its slot
        noted(d.as_mut(), NoteOp::Kda, 1 << 20);
        assert_eq!(d.note, Some((NoteOp::Kda, u16::MAX)));
    }

    /// `issue_on` returns a launcher's refusal before the kernels or the stream are asked for, and issues nothing for
    /// no launches: neither needs the GPU here. `lower_noted` does as much, its sink handed nothing; nor is it handed a
    /// product with a null operand, refused under its launch's name.
    #[test]
    fn issue_on_passes_refusals_and_none_through() {
        let refused = || Err::<Dispatch, _>("add_f32: no elements".to_string());
        assert_eq!(unsafe { issue_on(null_mut(), refused()) }.unwrap_err(), "add_f32: no elements");
        assert!(unsafe { issue_on(null_mut(), Ok(Dispatches::<2>::new())) }.is_ok());
        let handed = &mut |made: Made| panic!("handed {:?}", Step::of(made));
        assert_eq!(lower_noted(handed, refused(), NoteOp::Kda, 1).unwrap_err(), "add_f32: no elements");
        assert_eq!(lower_noted(handed, Ok(Dispatches::<1>::new()), NoteOp::Kda, 1), Ok(()));
        for [a, b, c] in [[0, 2, 3], [1, 0, 3], [1, 2, 0]] {
            let made = lower_blas(handed, Gemm::Lt { k: 1, n: 1, m: 1 }, a as *const _, b as *const _, c as *mut _);
            assert_eq!(made, Err("dense_gemm: a null operand".to_string()), "{a} {b} {c}");
        }
    }

    /// Off a tap a run hands each step on once, as the tape holds it: a kernel's launch to `issue`, a product to its
    /// library's wrapper, each number and operand in the wrapper's place for it, both on the run's stream, and an Err
    /// comes back: held as text, as no test has a device or opens a library
    #[test]
    fn a_product_goes_to_its_wrapper_as_it_is() {
        let code = non_test(include_str!("funnel.rs")).expect("its code");
        let code = code.split_whitespace().collect::<Vec<_>>().join(" ");
        let hip = [(false, "sgemm", "f32"), (true, "hgemm", "u16")].map(|(half, f, ty)| {
            format!("Gemm::Hip {{ half: {half}, m, n, k, lda, stride_a, ldb, stride_b, batch }} => {{ \
                     hipblas::{f}_like_ggml(s, m, n, k, a as *const {ty}, lda, stride_a, b as *const {ty}, ldb, \
                     stride_b, c as *mut {ty}, batch) }}")
        });
        let operands = "a as *const c_void, b as *const c_void, c as *mut c_void, s)";
        let others = [format!("Gemm::Lt {{ k, n, m }} => {{ blaslt::run(k, n, m, {operands} }}"),
                      format!("Gemm::Roc(g) => rocblas::run(g, {operands},")];
        let product = format!("unsafe fn issue(&self, s: Stream) -> Result<(), String> {{ \
                               let ([a, b, c], s) = (self.at, s.as_ptr()); unsafe {{ match self.gemm {{ {} }} }} }}",
                              [hip, others].concat().join(" "));
        let seam = "#[cfg(any(test, feature = \"test-support\"))]";
        let made = format!("fn new(stream: *mut c_void, what: &str) -> Result<Issuer, String> {{ {seam} \
                            if TAP.with(|t| t.borrow().is_some()) {{ return Ok(Issuer::Tap); }} \
                            let (gpu, s) = ready(stream, what)?; Ok(Issuer::Device(gpu, s)) }}");
        let first = |of: &str, arm: &str| format!("fn {of}) -> Result<(), String> {{ match self {{ {arm},");
        let kernel = first("kernel(self, d: &Dispatch", "Issuer::Device(gpu, s) => unsafe { issue(gpu, s, d) }");
        let blas = first("blas(self, b: &Blas", "Issuer::Device(_, s) => unsafe { b.issue(s) }");
        for text in [product, made, kernel, blas] {
            assert_eq!(code.matches(&text).count(), 1, "{text}");
        }
    }

    /// A launcher's result of two launches: a lowering hands its sink both, and `issue_on` the tests' tap, in their
    /// order
    #[test]
    fn a_result_of_several_launches_goes_whole_and_in_order() {
        let mut two = Dispatches::<2>::new();
        two.push(add(1)).unwrap();
        two.push(add(2)).unwrap();
        let mut lowered = Vec::new();
        assert_eq!(lower_into(&mut |made: Made| lowered.push(Step::of(made)), Ok(two)), Ok(()));
        assert_eq!(lowered, two.iter().map(|d| Step::Kernel(*d)).collect::<Vec<_>>());
        assert_eq!(tapped(|| unsafe { issue_on(null_mut(), Ok(two)) }), (Ok(()), lowered));
    }

    /// A node's launches lowered with its note (`lower_noted`): the first holds it, no other, and nothing is counted;
    /// then every issue of them counts it once
    #[test]
    fn a_lowered_note_is_counted_once_an_issue() {
        // layer 70 counts in the last layer's slot, where no other test counts an indexer's run
        let read = || NOTES[slot(NoteOp::Indexer, MAX_LAYERS - 1)].load(Ordering::Relaxed);
        let before = read();
        let mut two = Dispatches::<2>::new();
        two.push(add(1)).unwrap();
        two.push(add(2)).unwrap();
        let mut lowered = Vec::new();
        let sink = &mut |made: Made| lowered.push(Step::of(made));
        assert_eq!(lower_noted(sink, Ok(two), NoteOp::Indexer, 70), Ok(()));
        noted(&mut two, NoteOp::Indexer, 70);
        assert_eq!((&lowered[..], read()), (&two.iter().map(|d| Step::Kernel(*d)).collect::<Vec<_>>()[..], before));
        assert_eq!(two.iter().map(|d| d.note).collect::<Vec<_>>(), [Some((NoteOp::Indexer, 70)), None]);
        for issues in 1..=2 {
            let each = |d: &Dispatch| unsafe { issue_on(null_mut(), Ok(*d)) };
            assert_eq!(tapped(|| two.iter().try_for_each(each)), (Ok(()), lowered.clone()));
            assert_eq!(read(), before + issues);
        }
    }
}
