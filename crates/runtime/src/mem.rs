//! Device memory of the runtime's own: a plan's region (`Region`), made by the allocation funnel (`hip::alloc`); a
//! persistent owner's memory (`Packed`), placed by `pack`, which re-implements ggml's placement of tensors in a buffer
//! of ggml-cuda's type; the copies of a persistent tensor's bytes on the executor's stream (`h2d`, `d2h`, `fill`,
//! `d2d`); and the region table, against which the effect checks (`ExecOpts::checks`) hold every persistent tensor
//! outside the live regions and every arena entry, a weight's too, inside one live owner.

use std::cell::Cell;
use std::ffi::c_void;
use std::fmt::{self, Arguments, Debug, Display, Formatter};
use std::num::NonZeroU64;
use std::ptr::null_mut;
use std::rc::Rc;
use std::sync::{Mutex, MutexGuard, PoisonError};

use tracing::warn;

use super::funnel::Stream;
use super::hip::{self, DevBuf, Hip, HipError};
use super::backend::{Backend, BackendId};
use super::rec::{Desc, DevPtr, Ext, ExtKey, Name, PlanId, Rec, Seen, ALIGN};
use crate::registry;

/// A plan's home: one plan's own, an arena several plans take turns in, the prefill's scratch or a one-off's, `size`
/// bytes from the funnel (`hip::alloc`, counted), slack included, or in the tests host memory (`host`); named
/// `region:<what>` in a dump's registry while it lives, and in the region table where it was made under the effect
/// checks (`Entry`). Its drop leaves both and frees it. Plans, an arena and a scratch hold it by an `Rc`, so it lives
/// as long as the last of them.
pub struct Region {
    /// before `bytes`, so that a drop leaves the table and the registry before the memory is another's
    entry: Entry,
    bytes: Bytes,
    name: Name,
    /// the Backend that made it, with its own slack and checks: no other runs, moves or reads a plan there
    by: BackendId,
    /// the plan that ran last in it and the base its producer's bytes lie at, its own for one that reads no other
    ran: Cell<Option<(PlanId, usize)>>,
}

/// A region's or a persistent owner's place in a dump's registry and, under the effect checks, in the region table: its
/// drop leaves both
struct Entry {
    base: usize,
    size: usize,
    table: Tabled,
}

/// The region table's list that an `Entry` is in: the live plan regions, the live persistent owners, or neither
#[derive(Clone, Copy, PartialEq, Eq)]
enum Tabled { Region, Owner, Not }

impl Drop for Entry {
    fn drop(&mut self) {
        registry::remove(self.base, self.size);
        match self.table {
            Tabled::Region => table().leave(self.base),
            Tabled::Owner => table().leave_owner(self.base),
            Tabled::Not => {}
        }
    }
}

/// A run in a region, from `Region::begin`: the region names no plan until `done`. So a run that fails, wherever it
/// does, leaves none that a reader or `Backend::read` could take for the last.
#[must_use]
pub(super) struct Running<'a>(&'a Region);

impl Running<'_> {
    /// Plan `id` ran, with its producer's bytes, or its own, at `base`
    pub(super) fn done(self, id: PlanId, base: usize) { self.0.ran.set(Some((id, base))); }
}

/// Why `release` did not free an owner's memory
pub enum Unreleased<T> {
    /// Others hold it too. The owner is given back, for another try once they are gone; if it is dropped, the memory is
    /// freed with the last of them.
    Held { owner: T, why: String },
    /// hipFree refused: the memory is not usable any more, and nothing is left to try
    Failed(String),
}

impl<T> Unreleased<T> {
    /// The same for the owner that `f` makes of this one
    pub(super) fn map<U>(self, f: impl FnOnce(T) -> U) -> Unreleased<U> {
        match self {
            Unreleased::Held { owner, why } => Unreleased::Held { owner: f(owner), why },
            Unreleased::Failed(why) => Unreleased::Failed(why),
        }
    }
}

impl<T> Display for Unreleased<T> {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        let (Unreleased::Held { why, .. } | Unreleased::Failed(why)) = self;
        f.write_str(why)
    }
}

impl<T> Debug for Unreleased<T> {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result { Display::fmt(self, f) }
}

/// A region's or a persistent owner's bytes: device memory, or in the tests host memory in lines of ALIGN
/// (`Region::host`, `Packed::host`) or a fake's address, none of its own (`Packed::fake`)
enum Bytes {
    Dev(DevBuf),
    #[cfg(any(test, feature = "test-support"))]
    Host(Vec<Line>),
    #[cfg(any(test, feature = "test-support"))]
    At(usize),
}

impl Bytes {
    /// Where they begin
    fn base(&self) -> usize {
        match self {
            Bytes::Dev(b) => b.ptr() as usize,
            #[cfg(any(test, feature = "test-support"))]
            Bytes::Host(v) => v.as_ptr() as usize,
            #[cfg(any(test, feature = "test-support"))]
            Bytes::At(at) => *at,
        }
    }

    /// Freed here, with hipFree's Err
    fn release(self) -> Result<(), String> {
        match self {
            Bytes::Dev(b) => b.release(),
            #[cfg(any(test, feature = "test-support"))]
            Bytes::Host(_) | Bytes::At(_) => Ok(()),
        }
    }
}

/// ALIGN bytes, aligned to ALIGN: a host region's unit, so that its base is aligned as hipMalloc's is
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Copy)]
#[repr(align(128))]
struct Line {
    _bytes: [u8; ALIGN],
}

#[cfg(any(test, feature = "test-support"))]
const _: () = assert!(align_of::<Line>() == ALIGN, "a host region's base aligned as the recorder aligns");

impl Region {
    /// `size` bytes of device memory, `region:<what>` to a dump's registry, entered in the region table where `tabled`
    /// (a Backend with the effect checks on). Err for 0 bytes (ggml gives a dummy buffer with no base there), for a
    /// base that is no multiple of ALIGN (the recorder's layouts start at it) and for a table with no free entry; and
    /// `refused`, the caller's text, where hipMalloc fails.
    pub(super) fn new(size: usize, what: &str, tabled: bool, by: BackendId, refused: Arguments)
                      -> Result<Region, String> {
        let dev = || hip::alloc(size, "hipMalloc").map(Bytes::Dev).map_err(|_| refused.to_string());
        Region::made(size, what, tabled, by, dev)
    }

    /// `new`'s host arm, the tests' alone (the seam's: a Backend with no stream): `size` bytes of host memory, its
    /// base aligned to ALIGN, refused and entered as `new`'s are (`made`).
    #[cfg(any(test, feature = "test-support"))]
    pub(super) fn host(size: usize, what: &str, tabled: bool, by: BackendId) -> Result<Region, String> {
        let host = || Ok(Bytes::Host(vec![Line { _bytes: [0; ALIGN] }; size.div_ceil(ALIGN)]));
        Region::made(size, what, tabled, by, host)
    }

    /// `size` bytes from `bytes` as a region, both arms': 0 refused before any is made, its base held to ALIGN, entered
    /// in the table where `tabled`, then in a dump's registry.
    fn made(size: usize, what: &str, tabled: bool, by: BackendId, bytes: impl FnOnce() -> Result<Bytes, String>)
            -> Result<Region, String> {
        if size == 0 { return Err(format!("region:{what}: 0 bytes, which no allocation holds")); }
        let bytes = bytes()?;
        let base = bytes.base();
        if !base.is_multiple_of(ALIGN) {
            return Err(format!("region:{what}: its base {base:#x} is not a multiple of {ALIGN}"));
        }
        if tabled { table().enter(base, size, what)?; }
        registry::add(format_args!("region:{what}"), base, size);
        let entry = Entry { base, size, table: if tabled { Tabled::Region } else { Tabled::Not } };
        Ok(Region { entry, bytes, name: Name::new(what), by, ran: Cell::new(None) })
    }

    /// Where its bytes begin
    pub fn base(&self) -> usize { self.entry.base }

    /// Its bytes, slack included: what it was made with
    pub fn size(&self) -> usize { self.entry.size }

    /// Err, for `what`, unless `be` made it
    pub(super) fn made_by(&self, be: BackendId, what: Arguments) -> Result<(), String> {
        if self.by == be { return Ok(()); }
        Err(format!("{what}: 'region:{}' is another Backend's", self.name))
    }

    /// The plan that ran last in it, its tensors whole, and the base its producer's bytes, or its own, lay at. None
    /// while one runs, after a run that failed, after a chunk, one refused for its size too, and after plans moved in.
    pub(super) fn ran(&self) -> Option<(PlanId, usize)> { self.ran.get() }

    /// No plan's bytes are whole here from now on
    pub(super) fn overwritten(&self) { self.ran.set(None); }

    /// A plan's run here begins
    pub(super) fn begin(&self) -> Running<'_> {
        self.overwritten();
        Running(self)
    }

    /// Free `r` now, where no one else holds it: an Err gives it back with the number of the others, or is hipFree's
    pub(super) fn release(r: Rc<Region>) -> Result<(), Unreleased<Rc<Region>>> {
        let (name, size) = (r.name, r.size());
        freed(r, name, size, |Region { entry, bytes, .. }| {
            drop(entry);
            bytes.release()
        })
    }
}

/// `r`, the memory of `name`, `size` bytes, given to `free` where no one else holds it: an Err gives it back with the
/// number of the others, or is `free`'s
fn freed<T>(r: Rc<T>, name: Name, size: usize, free: impl FnOnce(T) -> Result<(), String>)
            -> Result<(), Unreleased<Rc<T>>> {
    let others = Rc::strong_count(&r) - 1;
    match Rc::try_unwrap(r) {
        Ok(owned) => free(owned).map_err(|e| Unreleased::Failed(format!("release '{name}': {e}"))),
        Err(owner) => {
            let why = format!("release '{name}': its {} KiB are held by others too, {others} of them", size >> 10);
            Err(Unreleased::Held { owner, why })
        }
    }
}

/// A stream of a Backend's own, held by it and by each persistent owner it made, whose tensors are copied on it:
/// destroyed with the last of them, so that a copy finds it after the Backend too. Its work is done then: another
/// stream may be made at its address, and src/shared.rs tells streams apart by their addresses.
pub(super) struct OwnedStream(*mut c_void);

impl OwnedStream {
    /// A stream made on `hip`, with no blocking of the null stream's work
    pub(super) fn new(hip: &Hip) -> Result<OwnedStream, String> {
        let mut stream = null_mut();
        hip.check(unsafe { (hip.stream_create_with_flags)(&mut stream, hip::STREAM_NON_BLOCKING) },
                  "hipStreamCreateWithFlags")?;
        Ok(OwnedStream(stream))
    }

    pub(super) fn as_ptr(&self) -> *mut c_void { self.0 }
}

impl Drop for OwnedStream {
    fn drop(&mut self) {
        let Ok(hip) = hip::get() else { return };
        // after each run and copy there is nothing to wait for, unless their own wait failed
        match hip.check(unsafe { (hip.stream_synchronize)(self.0) }, "hipStreamSynchronize (a stream's end)") {
            Ok(()) => { unsafe { (hip.stream_destroy)(self.0) }; }
            Err(e) => warn!("{e}: the stream is left, not destroyed"),
        }
    }
}

/// A persistent owner's memory: one allocation from the funnel (`hip::alloc`, counted), or in the tests host memory
/// (`host`), of `pack`'s total over the owner's entries in creation order -- the size of the one buffer
/// ggml_backend_alloc_ctx_tensors makes for them (ggml-alloc.c:1182-1225) -- its base held to ALIGN; each entry an Ext
/// at its offset with a key of its own (`ext`, `exts`); named in a dump's registry by its owner (`register`), and in
/// the region table's owners where made under the effect checks. Each of its Exts holds the memory too, and so do a
/// recording that took one and the plan made from it. It leaves both lists and is freed with the last of them, or by
/// `release`.
pub struct Packed(Rc<Owner>);

/// A Packed's memory, which its Exts hold too
pub(super) struct Owner {
    /// before `bytes`, as a Region's
    entry: Entry,
    bytes: Bytes,
    name: Name,
    /// what copies of its tensors go on, None for the tests' host memory alone; after `bytes`, so that it outlives them
    stream: Option<Rc<OwnedStream>>,
}

/// Who keeps an Ext's bytes where they are, and what copies of them go on
#[derive(Clone)]
pub(super) enum Keep {
    Owner(Rc<Owner>),
    /// `Ext::foreign`'s caller, by its contract, with the stream of the Backend it named
    Caller(Option<Rc<OwnedStream>>),
}

impl Keep {
    /// Whether two Exts of one key are kept alike: by one owner, or each by its caller
    pub(super) fn same(&self, o: &Keep) -> bool {
        match (self, o) {
            (Keep::Owner(a), Keep::Owner(b)) => Rc::ptr_eq(a, b),
            (Keep::Caller(_), Keep::Caller(_)) => true,
            _ => false,
        }
    }

    /// The stream its copies go on; None is host memory, the tests' alone
    pub(super) fn stream(&self) -> Option<&Rc<OwnedStream>> {
        match self {
            Keep::Owner(o) => o.stream.as_ref(),
            Keep::Caller(s) => s.as_ref(),
        }
    }
}

impl Packed {
    /// Room for `entries`, an owner's in creation order, of device memory, copied on `stream`; `what` the owner (the
    /// KDA state, the DSA cache, ..): Err `could not allocate {what}`, ggml's text where it made no buffer, for 0 bytes
    /// and where hipMalloc fails, and Err for a base off ALIGN and for a table with no free owner's entry (`made`).
    pub(super) fn new(entries: impl IntoIterator<Item = Desc>, what: &str, tabled: bool, stream: Rc<OwnedStream>)
                      -> Result<Packed, String> {
        let refused = |_| format!("could not allocate {what}");
        let dev = |size| hip::alloc(size, "hipMalloc").map(Bytes::Dev).map_err(refused);
        Packed::made(entries, what, tabled, Some(stream), dev)
    }

    /// `new`'s host arm, the tests' alone (a Backend with no stream): host memory, its base aligned to ALIGN, every
    /// byte 0xA5, as hipMalloc zeroes none, so that a host test sees what an owner's maker zeroes
    #[cfg(any(test, feature = "test-support"))]
    pub fn host(entries: impl IntoIterator<Item = Desc>, what: &str, tabled: bool) -> Result<Packed, String> {
        let host = |size: usize| Bytes::Host(vec![Line { _bytes: [0xA5; ALIGN] }; size.div_ceil(ALIGN)]);
        Packed::made(entries, what, tabled, None, |size| Ok(host(size)))
    }

    /// A fake's, for test fixtures: `size` bytes at `at`, none of its own, host memory to a copy, and in no table, so
    /// that the effect checks refuse a plan over it.
    ///
    /// # Safety
    /// While the Packed, an Ext of it, a recording that took one or a plan of that recording lives, nothing copies,
    /// runs over or reads the `size` bytes at `at`, or they are host memory under `Ext::foreign`'s conditions.
    #[cfg(any(test, feature = "test-support"))]
    pub unsafe fn fake(at: usize, size: usize) -> Packed {
        let entry = Entry { base: at, size, table: Tabled::Not };
        Packed(Rc::new(Owner { entry, bytes: Bytes::At(at), name: Name::new("fake"), stream: None }))
    }

    /// Room for `entries` from `bytes`, both arms': `pack`'s total over them in creation order, the one fold that sizes
    /// either arm, 0 refused before any is made, and an entry that stands for no memory (`Desc::entry_size`) and a
    /// total past 2^64, its base held to ALIGN, entered in the table's owners where `tabled`.
    fn made(entries: impl IntoIterator<Item = Desc>, what: &str, tabled: bool, stream: Option<Rc<OwnedStream>>,
            bytes: impl FnOnce(usize) -> Result<Bytes, String>) -> Result<Packed, String> {
        let size = entries.into_iter().try_fold(0, |at, d| packed(at, &d))
            .map_err(|e| format!("could not allocate {what}: an entry of {e}"))?;
        if size == 0 { return Err(format!("could not allocate {what}")); }
        let bytes = bytes(size)?;
        let base = bytes.base();
        if !base.is_multiple_of(ALIGN) {
            return Err(format!("{what}: its base {base:#x} is not a multiple of {ALIGN}"));
        }
        if tabled { table().enter_owner(base, size, what)?; }
        let entry = Entry { base, size, table: if tabled { Tabled::Owner } else { Tabled::Not } };
        Ok(Packed(Rc::new(Owner { entry, bytes, name: Name::new(what), stream })))
    }

    /// Free its memory now: an Err where others hold it too -- an Ext of it, a recording that took one and is not
    /// cleared, a plan of that recording -- which gives it back with their number, or where hipFree refuses. A drop
    /// frees it as well, but with the last of them, and says nothing.
    pub fn release(self) -> Result<(), Unreleased<Packed>> {
        let (name, size) = (self.0.name, self.size());
        let free = |Owner { entry, bytes, stream, .. }| {
            drop(entry);
            let done = bytes.release();
            drop(stream);
            done
        };
        freed(self.0, name, size, free).map_err(|e| e.map(Packed))
    }

    /// Its bytes: `pack`'s total over the owner's entries, the size of ggml's buffer for them
    pub fn size(&self) -> usize { self.0.entry.size }

    /// The entry of `d` at `off`, as the recorder sees it: at the base plus `off`, unnamed (as the entries of the
    /// caches and the tables stay), its key `ExtKey::fresh`'s, holding the memory as this Packed does. Its bytes past
    /// the owner's are a panic, as ggml_tallocr_alloc aborts where a tensor does not fit its buffer
    /// (ggml-alloc.c:80-83), and so are a `d` that stands for no memory (`Desc::entry_size`) and an `off` within an
    /// element.
    pub fn ext(&self, off: usize, d: Desc) -> Ext {
        let Entry { base, size, .. } = self.0.entry;
        if let Err(e) = d.entry_size() { panic!("an entry of {e}"); }
        if off.checked_add(d.nbytes()).is_none_or(|end| end > size) {
            panic!("an entry out of bounds: {} B at {off} of the owner at {base:#x}, its {size} B", d.nbytes());
        }
        if !d.whole_at(base + off) { panic!("an entry at {off} of the owner at {base:#x}: within a {:?}", d.ty); }
        let at = NonZeroU64::new((base + off) as u64).expect("an entry's address, past a base");
        let seen = Seen { key: ExtKey::fresh(), d, at: DevPtr(at), name: Name::default() };
        Ext::held(seen, Keep::Owner(Rc::clone(&self.0)))
    }

    /// The entries of `ds`, in creation order from the base, each where `pack` places it (`ext`)
    pub fn exts<const N: usize>(&self, ds: [Desc; N]) -> [Ext; N] {
        let mut at = 0;
        ds.map(|d| { let e = self.ext(at, d); at = pack(at, &d); e })
    }

    /// Its bytes are `name`'s in a dump's registry: `kda[il]`, `pool_tables` and the rest
    pub fn register(&self, name: Arguments) { registry::add(name, self.0.entry.base, self.size()) }
}

impl Ext {
    /// A persistent tensor in memory that is not the runtime's: a tool's own buffer, a test's. Its copies go on `be`'s
    /// stream; on a Backend with none (the tests') it is host memory. Its key is one of its own, `ExtKey::fresh`'s, or
    /// `ExtKey::address`'s, by which one buffer met twice in a recording is one node. A panic for a `d` that
    /// stands for no memory, as an entry of a Packed's, for an end past 2^64 and for an `at` within an element.
    ///
    /// # Safety
    /// While this Ext, a clone of it, a recording that took it or a plan of that recording lives, the bytes of `d` at
    /// `at` (`Desc::nbytes`) are allocated, on `be`'s device or, with no stream, in host memory, and the caller's to
    /// read and write. And while a copy or a run that reaches them goes on, nothing else reads or writes them: no other
    /// thread, and no work on another stream that was not waited for before. In host memory, `at` is from a pointer
    /// that may write them, no Rust reference to any of them is used again after it either, and the slice given to a
    /// copy holds none of them.
    pub unsafe fn foreign(be: &Backend, key: ExtKey, d: Desc, at: DevPtr, name: &str) -> Ext {
        pack(at.0.get() as usize, &d);
        if !d.whole_at(at.0.get() as usize) { panic!("a foreign tensor at {:#x}: within a {:?}", at.0, d.ty); }
        Ext::held(Seen { key, d, at, name: Name::new(name) }, Keep::Caller(be.queue()))
    }
}

/// ggml's placement, an entry at a time: an entry of `d` at `at` ends at `at` plus its alloc_size (`Desc::alloc_size`,
/// the HIP buffer type's) rounded up to ALIGN, where the next entry begins. So ggml_backend_alloc_ctx_tensors sizes a
/// context's tensors (ggml-alloc.c:1198) and ggml_tallocr_alloc places them back to back in creation order (:76-92), in
/// one buffer of the sum. A panic for a `d` that stands for no memory (`Desc::entry_size`) and for an end past 2^64,
/// which no Ext has.
pub fn pack(at: usize, d: &Desc) -> usize { packed(at, d).unwrap_or_else(|e| panic!("an entry of {e}")) }

/// `pack`'s end, an Err where it panics
fn packed(at: usize, d: &Desc) -> Result<usize, String> {
    let end = d.entry_size()?.checked_next_multiple_of(ALIGN).and_then(|size| size.checked_add(at));
    end.ok_or_else(|| format!("{:?} of ne {:?} at {at}: an end past 2^64", d.ty, d.ne))
}

// The copies: a persistent tensor's bytes set from the host (`h2d`), read back (`d2h`), filled (`fill`) or copied to
// another's (`d2d`), each by one hipMemcpyAsync or hipMemsetAsync on the stream the tensor holds, the executor's of the
// Backend that made it, then a wait for that stream before the call returns, after its Err too, so that no
// host byte is left to a copy in flight: ggml's set, get and memset copy the same bytes on HIP's per-thread stream and
// wait for each (ggml-cuda.cu:895-917). `n` bytes from `off` past the entry's bytes (`Desc::nbytes`, ggml_nbytes' port)
// are a panic naming the entry, the offset and the size, as ggml's asserts abort (ggml-backend.cpp:345, :360, :419); 0
// bytes copy nothing, as there. A tensor with no stream is the tests' host memory (`stream`).

/// `src` into `e`'s bytes from `off`
pub fn h2d(e: &Ext, off: usize, src: &[u8]) -> Result<(), String> {
    if src.is_empty() { return Ok(()); }
    let at = bounded(e, off, src.len(), "write");
    let Some(s) = stream(e, cfg!(any(test, feature = "test-support")))? else {
        #[cfg(any(test, feature = "test-support"))]
        unsafe { (at as *mut u8).copy_from_nonoverlapping(src.as_ptr(), src.len()) }
        return Ok(());
    };
    let hip = hip::get()?;
    let kind = hip::MEMCPY_HOST_TO_DEVICE;
    let copied = unsafe { (hip.memcpy_async)(at as *mut c_void, src.as_ptr().cast(), src.len(), kind, s.as_ptr()) };
    waited(hip, s, copied, "hipMemcpyAsync (a persistent tensor's write)")
}

/// `e`'s bytes from `off` into `dst`
pub fn d2h(e: &Ext, off: usize, dst: &mut [u8]) -> Result<(), String> {
    if dst.is_empty() { return Ok(()); }
    let at = bounded(e, off, dst.len(), "read");
    let Some(s) = stream(e, cfg!(any(test, feature = "test-support")))? else {
        #[cfg(any(test, feature = "test-support"))]
        unsafe { dst.as_mut_ptr().copy_from_nonoverlapping(at as *const u8, dst.len()) }
        return Ok(());
    };
    let (hip, n) = (hip::get()?, dst.len());
    let kind = hip::MEMCPY_DEVICE_TO_HOST;
    let copied = unsafe { (hip.memcpy_async)(dst.as_mut_ptr().cast(), at as *const c_void, n, kind, s.as_ptr()) };
    waited(hip, s, copied, "hipMemcpyAsync (a persistent tensor's read)")
}

/// `n` bytes of `e` from `off` set to `byte`
pub fn fill(e: &Ext, off: usize, n: usize, byte: u8) -> Result<(), String> {
    if n == 0 { return Ok(()); }
    let at = bounded(e, off, n, "write");
    let Some(s) = stream(e, cfg!(any(test, feature = "test-support")))? else {
        #[cfg(any(test, feature = "test-support"))]
        unsafe { (at as *mut u8).write_bytes(byte, n) }
        return Ok(());
    };
    let hip = hip::get()?;
    let set = unsafe { (hip.memset_async)(at as *mut c_void, byte.into(), n, s.as_ptr()) };
    waited(hip, s, set, "hipMemsetAsync (a persistent tensor's fill)")
}

/// `n` bytes of `src` from its offset into `dst` from its offset, each range held to its entry's bytes as ggml's view
/// assert holds a view to its source (a prefix's rows, a snapshot's lanes). Err for ranges that share a byte, which
/// hipMemcpy does not take; they may touch, and may lie in one entry. Err too for tensors of two Backends on the GPU:
/// the copy waits for one stream, and what the other's Backend left on its own is not waited for; and for one of them
/// in the tests' host memory alone.
pub fn d2d((src, so): (&Ext, usize), (dst, off): (&Ext, usize), n: usize) -> Result<(), String> {
    if n == 0 { return Ok(()); }
    let (from, at) = (bounded(src, so, n, "read"), bounded(dst, off, n, "write"));
    if from.abs_diff(at) < n {
        return Err(format!("d2d: {n} B at {so} of '{}' at {:#x} and at {off} of '{}' at {:#x} overlap", src.name,
                           src.at.0.get(), dst.name, dst.at.0.get()));
    }
    let one = match (src.keep().stream(), dst.keep().stream()) {
        (Some(a), Some(b)) => Rc::ptr_eq(a, b),
        (a, b) => a.is_none() && b.is_none(),
    };
    if !one { return Err(format!("d2d: '{}' and '{}' are not of one Backend", src.name, dst.name)); }
    let Some(s) = stream(dst, cfg!(any(test, feature = "test-support")))? else {
        #[cfg(any(test, feature = "test-support"))]
        unsafe { (at as *mut u8).copy_from(from as *const u8, n) }
        return Ok(());
    };
    let hip = hip::get()?;
    let kind = hip::MEMCPY_DEVICE_TO_DEVICE;
    let copied = unsafe { (hip.memcpy_async)(at as *mut c_void, from as *const c_void, n, kind, s.as_ptr()) };
    waited(hip, s, copied, "hipMemcpyAsync (a persistent tensor's copy)")
}

/// Where `n` bytes from `off` of `e` begin: a panic past its bytes, as ggml's "tensor {what} out of bounds" assert
fn bounded(e: &Ext, off: usize, n: usize, what: &str) -> usize {
    let (at, bytes) = (e.at.0.get() as usize, e.d.nbytes());
    if off.checked_add(n).is_none_or(|end| end > bytes) {
        panic!("tensor {what} out of bounds: {n} B at {off} of '{}' at {at:#x}, its {bytes} B", e.name);
    }
    at + off
}

/// The stream a copy of `e` goes on, which `e` holds; with none, host memory (None) where `host` (the tests: a CPU
/// backend's owner, a fake), else an Err
fn stream(e: &Ext, host: bool) -> Result<Option<Stream>, String> {
    match e.keep().stream().and_then(|s| Stream::new(s.as_ptr())) {
        Some(s) => Ok(Some(s)),
        None if host => Ok(None),
        None => Err(format!("'{}' at {:#x}: a copy with no stream, which only the tests' host memory takes", e.name,
                            e.at.0.get())),
    }
}

/// `copied`, a copy's call on `s`, then `s` waited for, after its Err too; `what` names the copy in its Err
fn waited(hip: &Hip, s: Stream, copied: HipError, what: &str) -> Result<(), String> {
    let synced = unsafe { (hip.stream_synchronize)(s.as_ptr()) };
    hip.check(copied, what).and(hip.check(synced, "hipStreamSynchronize (a persistent tensor's copy)"))
}

/// The live plan regions the table holds at once at most: a region more under the effect checks is refused
const LIVE: usize = 64;

/// Maximum number of live persistent owners in the table. With effect checks enabled, a full table refuses
/// new owners. Only owners whose tensors a plan reads need an entry.
const OWNERS: usize = 256;

/// The region table, for the rule that no external write overlaps scratch, held against every region: each live region
/// made under the effect checks (`ExecOpts::checks`), its base and size, in no order, and its counts -- regions
/// entered, the most live at once, and the finishes and moves that held a plan outside them (`outside`) where one or
/// more was live, so that checks against an empty table count none. Fixed, so that a region made under the checks in a
/// request (a one-off's) grows nothing. Each live persistent owner that plans read, made under the checks, is in it too
/// (`Backend::packed`'s `read`), an entry of the other kind (`owned`), and its counts apart -- owners entered, the most
/// live at once, and the finishes and moves that held one arena entry or more inside them -- so that neither kind
/// changes the other's numbers.
struct Table {
    n: usize,
    live: [(usize, usize); LIVE],
    counts: [u64; 3],
    owners: usize,
    owned: [(usize, usize); OWNERS],
    owner_counts: [u64; 3],
}

impl Table {
    const fn new() -> Table {
        Table { n: 0, live: [(0, 0); LIVE], counts: [0; 3], owners: 0, owned: [(0, 0); OWNERS], owner_counts: [0; 3] }
    }

    /// `size` bytes at `base` live, counted; Err naming `what` where every entry is taken.
    fn enter(&mut self, base: usize, size: usize, what: &str) -> Result<(), String> {
        if self.n == LIVE { return Err(format!("region:{what}: the region table's {LIVE} entries are all live")); }
        self.live[self.n] = (base, size);
        self.n += 1;
        self.counts[0] += 1;
        self.counts[1] = self.counts[1].max(self.n as u64);
        Ok(())
    }

    /// The region at `base` freed.
    fn leave(&mut self, base: usize) {
        if let Some(k) = self.live[..self.n].iter().position(|&(b, _)| b == base) {
            self.n -= 1;
            self.live[k] = self.live[self.n];
        }
    }

    /// `enter` for a persistent owner, `what`: Err naming it where every owner's entry is taken.
    fn enter_owner(&mut self, base: usize, size: usize, what: &str) -> Result<(), String> {
        if self.owners == OWNERS { return Err(format!("{what}: the region table's {OWNERS} owners are all live")); }
        self.owned[self.owners] = (base, size);
        self.owners += 1;
        self.owner_counts[0] += 1;
        self.owner_counts[1] = self.owner_counts[1].max(self.owners as u64);
        Ok(())
    }

    /// The owner at `base` freed.
    fn leave_owner(&mut self, base: usize) {
        if let Some(k) = self.owned[..self.owners].iter().position(|&(b, _)| b == base) {
            self.owners -= 1;
            self.owned[k] = self.owned[self.owners];
        }
    }
}

static TABLE: Mutex<Table> = Mutex::new(Table::new());

fn table() -> MutexGuard<'static, Table> { TABLE.lock().unwrap_or_else(PoisonError::into_inner) }

/// The regions' counts: entered, the most live at once, and the finishes and moves held outside one or more (`Table`)
pub fn regions() -> [u64; 3] { table().counts }

/// The owners' counts: entered, the most live at once, and the finishes and moves that held one arena entry or more
/// inside them (`Table`)
pub fn owners() -> [u64; 3] { table().owner_counts }

/// The effect checks' rule against every region: each persistent tensor `r` interned outside every live plan region of
/// the table (`Rec::clear_of`), counted where one or more is live: at each finish (`ours`, `ordered`) and each move
/// (`Backend::moved`), against the regions live then. And each arena entry it interned whole inside exactly one live
/// persistent owner (`Rec::held_in`), counted where it interned one or more. Allocates nothing.
pub fn outside(r: &Rec) -> Result<(), String> {
    let mut t = table();
    r.clear_of(&t.live[..t.n])?;
    let held = r.held_in(&t.owned[..t.owners])?;
    if t.n > 0 { t.counts[2] += 1; }
    if held > 0 { t.owner_counts[2] += 1; }
    Ok(())
}

/// The live regions the table holds now: the tests' read of a region's leave (`place`'s, a drop's)
#[cfg(test)]
pub fn in_table() -> usize { table().n }

/// The live persistent owners in the table
#[cfg(test)]
pub(crate) fn owners_in_table() -> usize { table().owners }

#[cfg(test)]
mod tests {
    use std::array::from_fn;
    use std::num::NonZeroU64;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use super::{d2d, d2h, fill, h2d, stream, table, Packed, Region, Table, LIVE, OWNERS};
    use crate::backend::{Backend, BackendId, Checks, ExecOpts};
    use crate::mem::pack;
    use crate::ops::copy;
    use crate::rec::{Desc, DevPtr, Ext, ExtKey, Name, Rec, ALIGN};
    use crate::tensor::Ty;
    use crate::tests::non_test;

    /// The host arm makes a region of the size asked, its base aligned to ALIGN, and refuses 0 bytes as `new` does; the
    /// table takes LIVE regions, counted, refuses one more by name, and a region's leave frees its entry, the last
    /// entry's too. Held by their source lines: the base's check and the device arm's allocation of the size the host
    /// arm takes, each twice (a Region's and a Packed's), and the registry's name and removal, a Region's once: no host
    /// arm makes a base off ALIGN or calls hipMalloc, and no test process turns a dump's registry on
    #[test]
    fn a_region_is_aligned_and_tabled() {
        let code = non_test(include_str!("mem.rs")).expect("mem.rs's code");
        for (pin, n) in [("if !base.is_multiple_of(ALIGN) {", 2), ("registry::remove(self.base, self.size);", 1),
                         ("registry::add(format_args!(\"region:{what}\"), base, size);", 1),
                         ("hip::alloc(size, \"hipMalloc\").map(Bytes::Dev)", 2)] {
            assert_eq!(code.matches(pin).count(), n, "{pin}");
        }
        let r = Region::host(ALIGN + 1, "test", false, BackendId::next()).expect("a host region");
        assert_eq!((r.size(), r.base() % ALIGN), (ALIGN + 1, 0), "its size, its base aligned");
        let zero = Some("region:zero: 0 bytes, which no allocation holds");
        assert_eq!(Region::host(0, "zero", false, BackendId::next()).err().as_deref(), zero, "0 bytes");
        let mut t = Table::new();
        for k in 0..LIVE { t.enter(k * ALIGN, ALIGN, "test").expect("a free entry"); }
        let full = format!("region:more: the region table's {LIVE} entries are all live");
        assert_eq!(t.enter(LIVE * ALIGN, ALIGN, "more"), Err(full), "one past LIVE");
        assert_eq!(t.counts, [LIVE as u64, LIVE as u64, 0], "entered and live, the refused one not counted");
        t.leave(0);
        assert_eq!((t.n, t.live[0]), (LIVE - 1, ((LIVE - 1) * ALIGN, ALIGN)), "the last entry in the freed one");
        t.leave(1);
        assert_eq!(t.n, LIVE - 1, "a base not in the table leaves nothing");
        t.leave((LIVE - 2) * ALIGN);
        assert_eq!(t.n, LIVE - 2, "the last entry's leave");
    }

    /// Check `pack` against ggml's offsets for a two-lane KDA state
    /// (windows of 0x48000 B, states of 0x400000, sixteen descriptors of 128 B), the
    /// pool tables and the batched plans' tables -- with an entry of 4 B taking 128 and a Q8_0 row of 96 elements
    /// padded to 512 (16 blocks of 34 B, 640 in all)
    #[test]
    fn pack_is_ggmls_placement() {
        let offsets = |ds: &[Desc]| -> (Vec<usize>, usize) {
            let mut end = 0;
            let offs = ds.iter().map(|d| { let at = end; end = pack(at, d); at }).collect();
            (offs, end)
        };
        let lane = [Desc::new(Ty::F32, &[3, 3 * 8192, 1]), Desc::new(Ty::F32, &[128, 128, 64, 1])];
        let kda = [vec![lane[0]; 2], vec![lane[1]; 2], vec![Desc::new(Ty::I32, &[4, 8]); 16]].concat();
        let (offs, total) = offsets(&kda);
        assert_eq!((&offs[..5], offs[19], total), (&[0, 0x48000, 0x90000, 0x490000, 0x890000][..], 0x890780, 0x890800));
        let pool = [Desc::new(Ty::I32, &[4 * 32768]), Desc::new(Ty::F32, &[4 * 32768])];
        assert_eq!(offsets(&pool), (vec![0, 0x80000], 0x100000), "the pool tables");
        let desc = Desc::new(Ty::I32, &[4, 8]);
        let batch = [Desc::new(Ty::I32, &[4 * 32768]), desc, desc, Desc::new(Ty::F32, &[1])];
        assert_eq!(offsets(&batch), (vec![0, 0x80000, 0x80080, 0x80100], 0x80180), "the batched plans' tables");
        let padded = [Desc::new(Ty::F32, &[1]), Desc::new(Ty::Q8_0, &[96]), Desc::new(Ty::F32, &[33])];
        assert_eq!(offsets(&padded), (vec![0, 128, 768], 1024), "4 B in 128, a Q8_0 row padded");
    }

    /// A recording's persistent tensors held outside the live regions (`Rec::clear_of`): a tensor of 256 B ending at a
    /// region's base or starting at its end meets none, a byte inside it is refused naming the tensor and the region,
    /// as is a tensor around the region; 0 bytes meet nothing, nor does an empty table; a tensor inside the second of
    /// two regions is refused naming that one
    #[test]
    fn a_persistent_tensor_inside_a_region_is_refused() {
        let ext = |key: usize, at: u64, ne: i64| {
            let at = DevPtr(NonZeroU64::new(at).expect("an address"));
            Ext::fixture(ExtKey(key), Desc::new(Ty::F32, &[ne]), at, Name::new("w"))
        };
        let held = |at: u64, ne: i64| {
            let r = Rec::new();
            r.external(&ext(0x40, at, ne));
            r.clear_of(&[(0x1000, 0x200)])
        };
        assert_eq!((held(0xf00, 64), held(0x1200, 64), held(0x1000, 0)), (Ok(()), Ok(()), Ok(())), "outside");
        let inside = |at: u64| format!("regions: a persistent tensor's 256 B at {at:#x} ('w'), inside a live plan \
                                        region 0x1000..0x1200");
        assert_eq!(held(0xf01, 64), Err(inside(0xf01)), "its last byte the region's first");
        assert_eq!(held(0x11ff, 64), Err(inside(0x11ff)), "its first byte the region's last");
        let around = "regions: a persistent tensor's 4096 B at 0x800 ('w'), inside a live plan region 0x1000..0x1200";
        assert_eq!(held(0x800, 1024), Err(around.to_string()), "around the region");
        let r = Rec::new();
        r.external(&ext(0x40, 0x1000, 64));
        assert_eq!(r.clear_of(&[]), Ok(()), "no live region");
        let second = r.clear_of(&[(0x4000, 0x100), (0x1000, 0x200)]);
        assert_eq!(second, Err(inside(0x1000)), "the second of two live regions");
        let r = Rec::new();
        r.external(&ext(0x40, 0x800, 2).with(|e| e.d.nb = [usize::MAX, 0, 0, 0]));
        let wraps = "regions: a persistent tensor's an extent ggml_nbytes wraps at 0x800 ('w'), inside a live plan \
                     region 0x1000..0x1200";
        assert_eq!(r.clear_of(&[(0x1000, 0x200)]), Err(wraps.into()), "an extent that wraps, below it");
    }

    /// A Packed's host arm makes room for its entries, `pack`'s total, its base aligned to ALIGN, and hands out each
    /// entry at its offset (`exts` in creation order from the base: 4 B taking 128, 64 F16 rows past it), a key of its
    /// own each time, `ExtKey::fresh`'s (bit 62, no import's bit 63), unnamed; 0 bytes refused in ggml's words; the
    /// table takes OWNERS owners, counted apart from the regions, refuses one more naming it, and an owner's leave
    /// frees its entry, a middle one's
    #[test]
    fn a_packed_owner_is_placed_and_tabled() {
        let ds = [Desc::new(Ty::I32, &[1]), Desc::new(Ty::F16, &[64, 3]), Desc::new(Ty::F32, &[33])];
        let p = Packed::host(ds, "the test owner", false).expect("a host owner");
        assert_eq!((p.size(), p.ext(0, ds[0]).at.0.get() as usize % ALIGN), (128 + 384 + 256, 0), "pack's, aligned");
        let [a, b, c] = p.exts(ds);
        let off = |e: &Ext| e.at.0.get() - a.at.0.get();
        assert_eq!(([a.d, b.d, c.d], off(&b), off(&c)), (ds, 128, 512), "each where pack places it");
        let again = p.exts(ds);
        let keys = [&a, &b, &c].into_iter().chain(&again).map(|e| e.key.0).collect::<Vec<_>>();
        assert!(keys.iter().all(|&k| k >> 62 == 1 && ExtKey(k).entry()), "bit 62 alone of the top two: {keys:x?}");
        assert!(keys.iter().enumerate().all(|(i, k)| !keys[..i].contains(k)), "a key of its own each");
        assert!(!ExtKey(3 << 62).entry() && !ExtKey(0x40).entry(), "an import's of a plan past 2^30, a test's");
        assert_eq!((a.name.as_bytes(), again[0].at), (&b""[..], a.at), "unnamed, the same address");
        let zero = Packed::host([Desc::new(Ty::F32, &[0])], "the empty owner", false).map(drop).err();
        assert_eq!(zero.as_deref(), Some("could not allocate the empty owner"), "0 bytes");
        let mut t = Table::new();
        for k in 0..OWNERS { t.enter_owner(k * ALIGN, ALIGN, "test").expect("a free owner's entry"); }
        let full = format!("the KDA state: the region table's {OWNERS} owners are all live");
        assert_eq!(t.enter_owner(OWNERS * ALIGN, ALIGN, "the KDA state"), Err(full), "one past OWNERS");
        assert_eq!((t.owner_counts, t.counts, t.n), ([OWNERS as u64, OWNERS as u64, 0], [0; 3], 0), "apart");
        t.leave_owner(5 * ALIGN);
        assert_eq!((t.owners, t.owned[5]), (OWNERS - 1, ((OWNERS - 1) * ALIGN, ALIGN)), "the last in the freed one");
    }

    /// An owner's memory lives as long as the last of its Packed and its Exts, in the region table's owners until then,
    /// its bytes the same; a renamed Ext holds it as well
    #[test]
    fn an_owner_lives_as_long_as_its_last_ext() {
        let d = Desc::new(Ty::F32, &[8]);
        let p = Packed::host([d, d], "the held owner", true).expect("a host owner");
        let [a, b] = p.exts([d, d]);
        let base = a.at.0.get() as usize;
        let live = || { let t = table(); t.owned[..t.owners].contains(&(base, 2 * ALIGN)) };
        let read = |e: &Ext| { let mut got = [0; 32]; d2h(e, 0, &mut got).map(|()| got) };
        assert_eq!((h2d(&b, 0, &[3; 32]), live()), (Ok(()), true));
        drop(p);
        assert_eq!((read(&b), live()), (Ok([3; 32]), true), "by its Exts");
        let b = b.named("b");
        drop(a);
        assert_eq!((read(&b), live(), b.name), (Ok([3; 32]), true, Name::new("b")), "by the last of them");
        drop(b);
        assert!(!live(), "by none");
    }

    /// What no owner is made for, and no entry made of: a dim below 0, elements past an i64, an extent past 2^64, by
    /// its strides, by its padding and by a sum, and a quantized type's blocks not side by side. An entry's end is no
    /// more than its owner's, where the sum with its offset wraps too
    #[test]
    fn no_owner_holds_an_impossible_entry() {
        let (small, below) = (Desc::new(Ty::F32, &[8]), Desc::new(Ty::F32, &[8, -1]));
        let (most, blocks) = (Desc::new(Ty::I8, &[i64::MAX]), Desc::new(Ty::Q8_0, &[32, 4]));
        let wraps = Desc { nb: [usize::MAX, 0, 0, 0], ..Desc::new(Ty::F32, &[2]) };
        let many = Desc { nb: [4, 0, 0, 0], ..Desc::new(Ty::F32, &[2, 1 << 62, 2]) };
        let pads = Desc { ne: [32, 2, 1, 1], nb: [34, usize::MAX - 100, 0, 0], ..blocks };
        let apart = Desc { nb: [0, 34, 136, 136], ..blocks };
        let p = Packed::host([small, small], "w", false).expect("a host owner");
        for d in [below, many, wraps, pads, apart] {
            let of = format!("an entry of {:?} of ne {:?} at strides {:?}: ", d.ty, d.ne, d.nb);
            for ds in [vec![small, d], vec![d, small]] {
                let e = Packed::host(ds, "w", false).map(drop).expect_err("no owner");
                assert!(e.starts_with(&format!("could not allocate w: {of}")), "{e}");
            }
            assert!(catch_unwind(|| pack(0, &d)).is_err(), "pack: {of}");
            assert!(catch_unwind(AssertUnwindSafe(|| p.ext(0, d))).is_err(), "ext: {of}");
        }
        assert!(Packed::host([most, most, small], "w", false).is_err(), "a sum past 2^64");
        assert_eq!((pack(0, &small), pack(ALIGN, &small), pack(0, &blocks)), (ALIGN, 2 * ALIGN, 6 * ALIGN));
        assert!(catch_unwind(|| pack(usize::MAX - 8, &small)).is_err(), "an end past 2^64");
        for off in [usize::MAX, usize::MAX - 31, usize::MAX - ALIGN + 1, 2 * ALIGN - 31] {
            let said = catch_unwind(AssertUnwindSafe(|| p.ext(off, small))).expect_err("past its owner");
            let said = said.downcast_ref::<String>().expect("a text");
            assert!(said.starts_with(&format!("an entry out of bounds: 32 B at {off} of the owner")), "{said}");
        }
        assert_eq!(p.ext(2 * ALIGN - 32, small).at.0.get() - p.ext(0, small).at.0.get(), 2 * ALIGN as u64 - 32);
    }

    /// Memory that is not the runtime's: on a Backend with no stream its copies are the host's, its key what its caller
    /// says; an address's key is one key a buffer, no arena entry's, and none for an address no buffer has
    #[test]
    fn a_foreign_tensor_is_its_callers() {
        let be = Backend::new(false, ExecOpts::default()).expect("a CPU backend");
        let mut bytes = [0u8; 256];
        let at = DevPtr(NonZeroU64::new(bytes.as_mut_ptr() as u64).expect("an address"));
        let (d, key) = (Desc::new(Ty::F32, &[64]), ExtKey::address(at));
        // SAFETY: `bytes` lives past every use of these, and nothing else touches it meanwhile
        let [a, b, c] = [key, key, ExtKey::fresh()].map(|key| unsafe { Ext::foreign(&be, key, d, at, "f") });
        assert_eq!((h2d(&a, 252, &[1, 2, 3, 4]), key.entry()), (Ok(()), false));
        let r = Rec::new();
        let (x, y, z) = (r.external(&a), r.external(&b), r.external(&c));
        assert!(x == y && x != z, "one node a key");
        // no entry of an owner's, whatever its key, so the effect checks take a plan over either
        for t in [x, z] { r.out(unsafe { copy::cast(&r, t, Ty::F32) }.expect("a cast")); }
        let checked = Backend::new(false, ExecOpts { checks: Checks::Effects, ..ExecOpts::default() });
        assert!(checked.expect("a CPU backend").measure(&r).is_ok(), "under the effect checks");
        drop((a, b, c, r));
        assert_eq!(bytes[250..], [0, 0, 1, 2, 3, 4]);
        let (below, last) = (Desc::new(Ty::F32, &[8, -1]), DevPtr(NonZeroU64::new(u64::MAX - 63).expect("an address")));
        for (d, at) in [(below, at), (d, last)] {
            // SAFETY: a panic, before there is an Ext
            let made = catch_unwind(AssertUnwindSafe(|| unsafe { Ext::foreign(&be, key, d, at, "f") }));
            assert!(made.is_err(), "{d:?} at {at:?}");
        }
        for at in [1 << 62, 1 << 63] {
            let at = DevPtr(NonZeroU64::new(at).expect("an address"));
            assert!(catch_unwind(|| ExtKey::address(at)).is_err(), "{at:?}");
        }
    }

    /// No Ext begins within an element of its type: an owner's entry and a foreign tensor there are a panic
    #[test]
    fn an_entry_begins_at_a_whole_element() {
        let be = Backend::new(false, ExecOpts::default()).expect("a CPU backend");
        let p = Packed::host([Desc::new(Ty::F32, &[32])], "w", false).expect("a host owner");
        let base = p.ext(0, Desc::new(Ty::F32, &[8])).at.0.get();
        for (ty, whole) in [(Ty::F32, 4), (Ty::F16, 2), (Ty::I64, 8), (Ty::I8, 1), (Ty::Q8_0, 1)] {
            let d = Desc::new(ty, &[32]);
            for off in 0..=8 {
                let at = DevPtr(NonZeroU64::new(base + off as u64).expect("an address"));
                let entry = catch_unwind(AssertUnwindSafe(|| p.ext(off, Desc::new(ty, &[ty.block().1 as i64])).at));
                // SAFETY: nothing copies, runs over or reads it
                let made = || unsafe { Ext::foreign(&be, ExtKey::address(at), d, at, "f") }.at;
                let foreign = catch_unwind(AssertUnwindSafe(made));
                for (what, got) in [("an entry at ", entry), ("a foreign tensor at ", foreign)] {
                    let Err(said) = got else { assert_eq!(off % whole, 0, "{what}{off} of {ty:?}"); continue };
                    let (said, end) = (said.downcast_ref::<String>().expect("a text"), format!("within a {ty:?}"));
                    assert!(off % whole != 0 && said.starts_with(what) && said.ends_with(&end), "{said}");
                }
            }
        }
    }

    /// An entry past its owner's bytes, a panic, as ggml_tallocr_alloc aborts: an owner of 128 B (32 F32s) refuses an
    /// entry of them at 64
    #[test]
    #[should_panic(expected = "an entry out of bounds: 128 B at 64 of the owner at 0x")]
    fn an_entry_past_its_owner_panics() {
        let d = Desc::new(Ty::F32, &[32]);
        let _ = Packed::host([d], "the test owner", false).expect("a host owner").ext(64, d);
    }

    /// The containment rule (`Rec::held_in`) against owners each a base and a size: an arena entry whole inside one is
    /// held, counted, as is an alias over two lanes inside it and one ending at the first of two adjacent owners' end,
    /// and every entry of a recording, the second of two too; refused, naming the entry and how many owners hold it,
    /// are an entry past its owner's end (a recording's second after one held), an alias one lane too wide, one across
    /// two adjacent owners, one in a plan region and in no owner (which `clear_of` refuses too), one in an owner the
    /// table holds twice, and one whose extent wraps; an Ext made outside an arena, a tool's (`Ext::foreign`), is not
    /// an entry, held nowhere and counted nowhere, whatever its key
    #[test]
    fn an_arena_entry_lies_inside_one_owner() {
        let held = |e: Ext, owners: &[(usize, usize)]| { let r = Rec::new(); r.external(&e); r.held_in(owners) };
        let owners = [(0x1000, 0x400), (0x1400, 0x400)];
        let entry = |at: usize, ne: &[i64]| {
            let d = Desc::new(Ty::F32, ne);
            // SAFETY: nothing copies, runs over or reads them
            unsafe { Packed::fake(at, d.nbytes()) }.ext(0, d).named("e")
        };
        assert_eq!(held(entry(0x1100, &[64]), &owners), Ok(1), "inside the first");
        assert_eq!(held(entry(0x1000, &[64, 2]), &owners), Ok(1), "an alias over two lanes");
        assert_eq!(held(entry(0x1300, &[64]), &owners), Ok(1), "ending at the first's end, the second's start");
        let not = |at: usize, k: usize| format!("owners: an arena entry's 256 B at {at:#x} ('e') lies whole inside {k} \
                                               live persistent owners, not one");
        assert_eq!(held(entry(0x1780, &[64]), &owners[1..]), Err(not(0x1780, 0)), "past its owner's end");
        let two = |last: usize| {
            let r = Rec::new();
            for at in [0x1100, last] { r.external(&entry(at, &[64])); }
            r.held_in(&owners)
        };
        assert_eq!((two(0x1400), two(0x1780)), (Ok(2), Err(not(0x1780, 0))), "a recording's two, the second past");
        let wide = "owners: an arena entry's 1280 B at 0x1000 ('e') lies whole inside 0 live persistent owners, not \
                    one";
        assert_eq!(held(entry(0x1000, &[64, 5]), &owners[..1]), Err(wide.into()), "an alias a lane too wide");
        assert_eq!(held(entry(0x1380, &[64]), &owners), Err(not(0x1380, 0)), "across two adjacent owners");
        let in_region = entry(0x8100, &[64]);
        assert_eq!(held(in_region.clone(), &owners), Err(not(0x8100, 0)), "in a plan region, in no owner");
        let r = Rec::new();
        r.external(&in_region);
        assert!(r.clear_of(&[(0x8000, 0x1000)]).is_err(), "which the regions' rule refuses too");
        assert_eq!(held(entry(0x1100, &[64]), &[owners[0], owners[0]]), Err(not(0x1100, 2)), "an owner held twice");
        let wraps = entry(0x1000, &[2]).with(|e| e.d.nb = [usize::MAX, 0, 0, 0]);
        let wrapped = "owners: an arena entry's an extent ggml_nbytes wraps at 0x1000 ('e') lies whole inside 0 live \
                       persistent owners, not one";
        assert_eq!(held(wraps, &owners), Err(wrapped.into()), "an extent that wraps");
        for key in [ExtKey(0x9000), ExtKey::fresh()] {
            let at = DevPtr(NonZeroU64::new(0x9000).expect("an address"));
            let tools = Ext::fixture(key, Desc::new(Ty::F32, &[64]), at, Name::new("e"));
            assert_eq!(held(tools, &owners), Ok(0), "a tool's, not an entry");
        }
    }

    /// An entry 'w' of 256 B over `bytes`, host memory as a CPU backend's owner's or a fake's is
    fn host(bytes: &mut [u8; 256]) -> Ext {
        let at = DevPtr(NonZeroU64::new(bytes.as_mut_ptr() as u64).expect("an address"));
        Ext::fixture(ExtKey(1), Desc::new(Ty::F32, &[64]), at, Name::new("w"))
    }

    /// The copies on the tests' host memory (no stream): `h2d` writes from an offset up to the entry's last byte,
    /// `fill` sets, `d2h` reads back, and 0 bytes are nothing even past the end, as ggml's set, get and memset return
    /// before their asserts; with no stream outside the tests an Err naming the entry (`stream`, which each copy calls
    /// with the cfg of the tests and of the test-support feature); and the device arm, which no host test runs, held by
    /// its source lines in order, so that a line changed or put among them fails here: each copy's lines after its
    /// let-else (its call with its kind on the stream, then the wait) and its body's count, `stream`'s arms and
    /// `waited`'s wait after the copy, after its Err too
    #[test]
    fn copies_keep_to_their_entry() {
        let mut bytes = [0u8; 256];
        let e = host(&mut bytes);
        assert_eq!(h2d(&e, 250, &[1, 2, 3, 4, 5, 6]), Ok(()), "its last 6 bytes");
        assert_eq!(fill(&e, 1, 2, 0xA5), Ok(()), "bytes 1 and 2");
        let (mut head, mut tail) = ([9u8; 4], [9u8; 8]);
        assert_eq!((d2h(&e, 0, &mut head), d2h(&e, 248, &mut tail)), (Ok(()), Ok(())));
        assert_eq!((head, tail), ([0, 0xA5, 0xA5, 0], [0, 0, 1, 2, 3, 4, 5, 6]), "read back");
        let none = (h2d(&e, 300, &[]), d2h(&e, 300, &mut []), fill(&e, 300, 0, 0xFF));
        assert_eq!(none, (Ok(()), Ok(()), Ok(())), "0 bytes past the end");
        let err = format!("'w' at {:#x}: a copy with no stream, which only the tests' host memory takes", e.at.0.get());
        assert_eq!(stream(&e, false).map(drop), Err(err), "no stream outside the tests");
        assert!(matches!(stream(&e, true), Ok(None)), "the tests' host memory");
        let code = non_test(include_str!("mem.rs")).expect("mem.rs's code");
        let pin = "let Some(s) = stream(e, cfg!(any(test, feature = \"test-support\")))? else {";
        assert_eq!(code.matches(pin).count(), 3, "{pin}");
        let pin = "let Some(s) = stream(dst, cfg!(any(test, feature = \"test-support\")))? else {";
        assert_eq!(code.matches(pin).count(), 1, "{pin}");
        // a function's code lines, trimmed, after its signature to its closing brace
        fn body<'a>(code: &'a str, sig: &str) -> Vec<&'a str> {
            code.lines().skip_while(|l| !l.starts_with(sig)).skip(1).take_while(|l| *l != "}").map(str::trim).collect()
        }
        let arms: [(&str, usize, &[&str]); 4] = [
            ("pub fn h2d(", 11, &["let hip = hip::get()?;", "let kind = hip::MEMCPY_HOST_TO_DEVICE;",
                concat!("let copied = unsafe { (hip.memcpy_async)(at as *mut c_void, src.as_ptr().cast(), src.len(), ",
                        "kind, s.as_ptr()) };"),
                "waited(hip, s, copied, \"hipMemcpyAsync (a persistent tensor's write)\")"]),
            ("pub fn d2h(", 11, &["let (hip, n) = (hip::get()?, dst.len());", "let kind = hip::MEMCPY_DEVICE_TO_HOST;",
                concat!("let copied = unsafe { (hip.memcpy_async)(dst.as_mut_ptr().cast(), at as *const c_void, n, ",
                        "kind, s.as_ptr()) };"),
                "waited(hip, s, copied, \"hipMemcpyAsync (a persistent tensor's read)\")"]),
            ("pub fn fill(", 10, &["let hip = hip::get()?;",
                "let set = unsafe { (hip.memset_async)(at as *mut c_void, byte.into(), n, s.as_ptr()) };",
                "waited(hip, s, set, \"hipMemsetAsync (a persistent tensor's fill)\")"]),
            ("pub fn d2d(", 20, &["let hip = hip::get()?;", "let kind = hip::MEMCPY_DEVICE_TO_DEVICE;",
                concat!("let copied = unsafe { (hip.memcpy_async)(at as *mut c_void, from as *const c_void, n, kind, ",
                        "s.as_ptr()) };"),
                "waited(hip, s, copied, \"hipMemcpyAsync (a persistent tensor's copy)\")"]),
        ];
        for (sig, n, arm) in arms {
            let b = body(&code, sig);
            assert_eq!((b.len(), &b[b.len().saturating_sub(arm.len())..]), (n, arm), "{sig}'s lines, its device arm");
        }
        let line = |l: &str| body(&code, "pub fn d2d(").iter().position(|b| *b == l);
        let (check, arms) = (line("if from.abs_diff(at) < n {"), line(pin));
        assert!(check.is_some() && check < arms, "d2d's overlap refused before either arm");
        let none = concat!("None => Err(format!(\"'{}' at {:#x}: a copy with no stream, which only the tests' host ",
                           "memory takes\", e.name,");
        let arms = ["match e.keep().stream().and_then(|s| Stream::new(s.as_ptr())) {", "Some(s) => Ok(Some(s)),",
                    "None if host => Ok(None),", none, "e.at.0.get())),", "}"];
        assert_eq!(body(&code, "fn stream("), arms, "stream's arms");
        assert_eq!(body(&code, "fn waited("), ["let synced = unsafe { (hip.stream_synchronize)(s.as_ptr()) };",
                   concat!("hip.check(copied, what).and(hip.check(synced, \"hipStreamSynchronize (a persistent ",
                           "tensor's copy)\"))")], "the wait, after the copy's Err too");
    }

    /// The bound is the entry's bytes, not its buffer's: an entry of 252 B (63 F32s, which a buffer pads to 256 at
    /// ALIGN) refuses a write of its 253rd byte
    #[test]
    #[should_panic(expected = "tensor write out of bounds: 1 B at 252 of 'w' at 0x")]
    fn a_write_past_an_unaligned_entry_panics() {
        let mut bytes = [0u8; 256];
        let _ = h2d(&host(&mut bytes).with(|e| e.d = Desc::new(Ty::F32, &[63])), 252, &[0]);
    }

    /// d2d between two entries' host bytes, one's tail into the other from byte 100, each offset held; 0 bytes nothing
    #[test]
    fn a_copy_keeps_to_both_entries() {
        let (mut a, mut b) = (from_fn(|i| i as u8), [0u8; 256]);
        let (ea, eb) = (host(&mut a), host(&mut b));
        assert_eq!(d2d((&ea, 250), (&eb, 100), 6), Ok(()), "a's last 6 into b from 100");
        let mut got = [9u8; 8];
        assert_eq!(d2h(&eb, 98, &mut got), Ok(()));
        assert_eq!(got, [0, 0, 250, 251, 252, 253, 254, 255], "read back");
        assert_eq!(d2d((&ea, 300), (&eb, 300), 0), Ok(()), "0 bytes past both ends");
    }

    /// d2d within one entry: ranges that touch are copied, 0 bytes are nothing, and one shared byte is an Err that
    /// copies nothing
    #[test]
    fn a_copy_takes_no_overlapping_ranges() {
        let mut a: [u8; 256] = from_fn(|i| i as u8);
        let e = host(&mut a);
        let base = e.at.0.get();
        // `half`, a second entry over the last 128 B of `e`'s memory
        let at = DevPtr(NonZeroU64::new(base + 128).expect("an address"));
        let half = Ext::fixture(e.key, Desc::new(Ty::F32, &[32]), at, Name::new("half"));
        for (from, to, n) in [(0, 127, 128), (127, 0, 128), (8, 8, 1), (0, 0, 256), (10, 20, 11), (20, 10, 100)] {
            let err = format!("d2d: {n} B at {from} of 'w' at {base:#x} and at {to} of 'w' at {base:#x} overlap");
            assert_eq!(d2d((&e, from), (&e, to), n), Err(err));
        }
        let err = format!("d2d: 2 B at 127 of 'w' at {base:#x} and at 0 of 'half' at {:#x} overlap", base + 128);
        assert_eq!(d2d((&e, 127), (&half, 0), 2), Err(err), "two entries, one shared byte");
        let mut got = [0u8; 256];
        assert_eq!(d2h(&e, 0, &mut got), Ok(()));
        assert!(got.iter().enumerate().all(|(i, &b)| b == i as u8), "a refused copy wrote");
        assert_eq!(d2d((&e, 8), (&e, 8), 0), Ok(()), "0 bytes onto themselves");
        assert_eq!(d2d((&e, 0), (&half, 0), 128), Ok(()), "up to where the source ends");
        assert_eq!(d2d((&e, 192), (&e, 128), 64), Ok(()), "down to where the source begins");
        assert_eq!(d2h(&e, 0, &mut got), Ok(()));
        assert_eq!([got[127], got[128], got[191], got[192], got[255]], [127, 64, 127, 64, 127], "the touching copies");
        let mut other = [0u8; 256];
        assert_eq!(d2d((&e, 0), (&host(&mut other), 0), 256), Ok(()), "two entries at the same offsets");
    }

    /// d2d's source range past its entry, a panic
    #[test]
    #[should_panic(expected = "tensor read out of bounds: 7 B at 250 of 'w' at 0x")]
    fn a_copy_from_past_its_entry_panics() {
        let (mut a, mut b) = ([0u8; 256], [0u8; 256]);
        let _ = d2d((&host(&mut a), 250), (&host(&mut b), 0), 7);
    }

    /// d2d's destination range past its entry, a panic
    #[test]
    #[should_panic(expected = "tensor write out of bounds: 7 B at 250 of 'w' at 0x")]
    fn a_copy_into_past_its_entry_panics() {
        let (mut a, mut b) = ([0u8; 256], [0u8; 256]);
        let _ = d2d((&host(&mut a), 0), (&host(&mut b), 250), 7);
    }

    /// A write past its entry, its last byte one past, a panic as ggml's assert
    #[test]
    #[should_panic(expected = "tensor write out of bounds: 6 B at 251 of 'w' at 0x")]
    fn a_write_past_its_entry_panics() {
        let mut bytes = [0u8; 256];
        let _ = h2d(&host(&mut bytes), 251, &[0; 6]);
    }

    /// A read longer than its entry, a panic as ggml's assert
    #[test]
    #[should_panic(expected = "tensor read out of bounds: 257 B at 0 of 'w' at 0x")]
    fn a_read_past_its_entry_panics() {
        let mut bytes = [0u8; 256];
        let _ = d2h(&host(&mut bytes), 0, &mut [0; 257]);
    }

    /// A fill whose end wraps past the address space, a panic as ggml's assert, not a fill of a few bytes
    #[test]
    #[should_panic(expected = "tensor write out of bounds: 2 B at 18446744073709551615 of 'w' at 0x")]
    fn a_fill_past_its_entry_panics() {
        let mut bytes = [0u8; 256];
        let _ = fill(&host(&mut bytes), usize::MAX, 2, 0);
    }
}
