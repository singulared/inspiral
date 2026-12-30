//! The executor's Backend: its switches (`ExecOpts`), the device and the stream, a tape's run and the effects audit, a
//! persistent owner's memory (`packed`), the copies. The plans and their regions, the finalizers, the dumps and shift
//! mode are plan.rs's; the tests of both are there.

use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicU64, Ordering};

use super::exec::LAUNCHES;
use super::funnel::Stream;
use super::lk::{DstEff, Eff, Lk};
use super::rec::{Desc, Effects, Id, Io, Mem, Op, PlanId, Planned, Rec, Tn};
use super::tensor::MAX_SRC;
use super::{hip, kernels, mem::Packed};

/// Shift mode, a test instrument: every region one step along before each run that reads no plan's bytes (`toggle`), so
/// that a link keyed by anything but where its bytes are now reads the wrong place. Not for use with the dumps or in a
/// service, which is the caller's to refuse: nothing here does
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Shift {
    #[default]
    Off,
    On {
        /// the planted fault: relink leaves a reader linked where its producer ran before, counted (`shifts`), so that
        /// its reads find the NaN of the bytes left behind (`vacate`) or other tensors' bytes, which a test's digests
        /// must show. It allocates nothing
        fault: bool,
    },
}

/// The checks of the plans' declared effects, test instruments, each with those before it
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Checks {
    #[default]
    Off,
    /// the effect checks: each plan is held to its declared effects at its finish (`Rec::effects`), and to the region
    /// table there and at each move (mem.rs's `outside`)
    Effects,
    /// the effect checks and the effects audit (`audited`), which relies on them
    Audit {
        /// the audit's own control: it holds kda_scan's state, which the launch writes, as if it were only read, so
        /// that it must refuse a run of that launch
        plant: bool,
    },
}

/// The executor's switches, a value: the caller gives them to each Backend::new call and the Backend holds them;
/// nothing here reads the environment. The tests' default: every switch off
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExecOpts {
    /// poison mode, a test's control: every byte a plan owns set to NaN before each of its runs
    pub poison: bool,
    /// shift mode, with its planted fault or without
    pub shift: Shift,
    /// the executor's times on stderr: each run's (`run_tape`) and a prefill chunk's host time (`Laps`)
    pub exec_time: bool,
    /// the regions' and plans' lines on stderr
    pub alloc_log: bool,
    /// census's line for each plan finished (`census`)
    pub census: bool,
    /// the effect checks, alone or with the effects audit
    pub checks: Checks,
}

pub struct Backend {
    /// `DEVICE`, or the tests' "CPU" (`Backend::new(false)`)
    pub(super) name: String,
    /// the plan that ran last, the stamp a reader's guard and `Backend::read` compare: None from a one-off's first
    /// statement and from a plan's run on until it ran, so after any other graph and after a run whose tape failed; a
    /// read back's Err after the stamp leaves it set: the tape ran and was waited for, so the plan's tensors are whole;
    /// None before a move too (`share`, `join`, `place_in`), which leaves no plan's bytes where a reader reads them;
    /// and the base it ran at (`Planned::base`, read after its run; None for an ordered one), where a reader that
    /// passes the guard finds its producer's bytes, and so links its imports at (`Plan::relink`)
    pub(super) last_plan: Cell<Option<(PlanId, Option<usize>)>>,
    /// the executor's own stream, null on a CPU backend, the tests' alone (their seam: `feeds`, `d2h`, `synced`,
    /// `vacate`, `run_tape`)
    pub(super) stream: *mut c_void,
    /// the plan of a graph computed once: each prefill chunk's, one-off's, reserve's and measure's recording finished
    /// into it (`ours`), refilled in place, a chunk and a one-off placed by it and run on its resolved tape --
    /// default-path memory, which the finishes of the caller's sweep of chunks at startup grow to a chunk's, so that no
    /// request makes a block of 64 KiB or more for it (plan_nodes' ordered plans are their own). Borrowed shared across
    /// a chunk's and a one-off's feed, run and reads, whose copies take its slots
    pub(super) held: RefCell<Planned>,
    /// its switches, its caller's, poison mode's among them (every byte a plan owns set to NaN before each of its runs)
    pub(super) opts: ExecOpts,
    /// shift mode's offset (`ExecOpts::shift`): 0 or SHIFT, how far past its region's base every plan, one-off and
    /// chunk links now (`toggle`); 0 with the mode off
    pub(super) shift: Cell<usize>,
    /// the effect checks' working memory (`Checks::Effects` and `Checks::Audit`; a test instrument, not a service's):
    /// every plan `ours` and `ordered` finish is checked (`Rec::effects`, counted by `effects`), and `ours`' resolved
    /// under the own-bytes rule (`Planned::checked`; an ordered plan owns no byte) -- beside `held` and like it grown
    /// by the caller's sweep at startup, so that a request's chunk checked makes no host block of 64 KiB or more; None
    /// with the checks off
    pub(super) effects: Option<RefCell<Effects>>,
    /// the effects audit's working memory (`Checks::Audit`; a test instrument, not a service's), its staging among
    /// it, made here whole: every run is audited (`audited`); None with the audit off. Some only where `effects` is
    pub(super) audit: Option<RefCell<Audit>>,
}

/// The device's name in the logs, the one ggml gives it: GGML_CUDA_NAME and the device's index (ggml's ggml-cuda.h,
/// ggml-cuda.cu's registry), kept byte for byte
pub const DEVICE: &str = "ROCm0";

impl Backend {
    /// The GPU, device 0 (`hip::device`), or none (the tests' alone), with `opts`: the checks' memory, then the audit's
    /// with its plant, before any device work.
    /// `Backend::new(false, ..)`, the tests' seam, makes nothing: no stream, its memory host memory (`region`,
    /// `packed`); outside the tests it is an Err.
    pub fn new(prefer_gpu: bool, opts: ExecOpts) -> Result<Backend, String> {
        let (effects, audit) = match opts.checks {
            Checks::Off => (None, None),
            Checks::Effects => (Some(RefCell::default()), None),
            Checks::Audit { plant } => {
                (Some(RefCell::default()), Some(RefCell::new(Audit::new(plant, STAGE, HELD))))
            }
        };
        if !prefer_gpu && !cfg!(any(test, feature = "test-support")) { return Err("backend init failed".into()); }
        // the executor runs the graphs on a stream of its own
        let mut stream = null_mut();
        if prefer_gpu {
            // the kernels' module and its table load with the GPU backend, so every entry that launches has them before
            // it builds anything; a launch only finds them: no module loads after startup or in the middle of a run.
            // First, before the device is set; and before them the HIP runtime, loaded if the process has none.
            hip::open(None)?;
            kernels::load()?;
            hip::device()?;
            let hip = hip::get()?;
            hip.check(unsafe { (hip.stream_create_with_flags)(&mut stream, hip::STREAM_NON_BLOCKING) },
                      "hipStreamCreateWithFlags")?;
        }
        let name = if prefer_gpu { DEVICE } else { "CPU" }.to_string();
        Ok(Backend { name, last_plan: Cell::new(None), stream, held: RefCell::new(Planned::default()), opts,
                     shift: Cell::new(0), effects, audit })
    }

    pub fn name(&self) -> &str { &self.name }

    /// The executor's stream, None on a CPU backend (the tests'): what a persistent owner made on this Backend copies
    /// its tensors' bytes on (mem.rs's `h2d`, `d2h`, `fill` and `d2d`)
    pub fn stream(&self) -> Option<Stream> { Stream::new(self.stream) }
}

impl Backend {
    /// The tape of `p`, the plan `r` was finished into, its launches on the executor's stream, then a wait for them,
    /// after a launch's Err too, so that none is left in flight behind the next copies: the reads back, the next feeds
    /// and the persistent tensors', all on this stream. In the tests, with no stream, a tape with no launch runs, and
    /// any other is an Err. With the audit on (`Checks::Audit`) the audit's run instead (`audited`), every plan's,
    /// which `r` and `label` are for, with no `exec:` line and no seam.
    pub(super) unsafe fn run_tape(&self, r: &Rec, p: &Planned, label: &str) -> Result<(), String> {
        if let Some(a) = &self.audit {
            return self.audited(r, p, label, &mut a.borrow_mut(), |i| p.tape().launch(i, self.stream));
        }
        let tape = p.tape();
        #[cfg(any(test, feature = "test-support"))]
        if self.stream.is_null() {
            return if tape.ops.is_empty() { Ok(()) } else { Err("a launch with no stream: a CPU backend".into()) };
        }
        let hip = hip::get()?;
        let t0 = std::time::Instant::now();
        let ran = tape.run(self.stream);
        let issued = t0.elapsed();
        let synced = hip.check((hip.stream_synchronize)(self.stream), "hipStreamSynchronize (the executor's stream)");
        ran.and(synced)?;
        // `ExecOpts::exec_time`: how long the host took to issue a run's launches against how long until the GPU
        // finished them -- issue time close to the whole means the launches, not the kernels, set the pace
        if self.opts.exec_time {
            eprintln!("exec: {} launches, issued in {:.3} ms, done in {:.3} ms", tape.ops.len(), issued.as_secs_f64() * 1e3,
                      t0.elapsed().as_secs_f64() * 1e3);
        }
        Ok(())
    }
}

/// The effects audit's staging: the host bytes every copy back goes through, a piece at a time
pub(super) const STAGE: usize = 16 << 20;

/// Capacity of each audit list, allowing at most one entry per persistent source slot.
/// `audited` returns an error if the plan needs more entries.
pub(super) const HELD: usize = 1 << 14;

/// The effects audit's working memory (`Checks::Audit`), made at Backend::new: the staging, and per run the
/// persistent bytes its launches write, its weights -- the persistent bytes a launch reads and none writes, each with a
/// root read there, in the order of their addresses -- and their hashes before it, refilled with their capacity kept;
/// and the plant, the audit's own control
pub(super) struct Audit {
    pub(super) stage: Vec<u8>,
    pub(super) written: Vec<(usize, usize)>,
    pub(super) weights: Vec<(usize, usize, Id)>,
    pub(super) before: Vec<u64>,
    pub(super) plant: bool,
}

impl Audit {
    pub(super) fn new(plant: bool, stage: usize, held: usize) -> Audit {
        Audit { stage: vec![0; stage], written: Vec::with_capacity(held), weights: Vec::with_capacity(held),
                before: Vec::with_capacity(held), plant }
    }
}

/// The audit's counts: its runs, those of them an ordered plan's (a rollback's, a restore's), their launches, the
/// sources and outputs hashed across a launch, the weights hashed across a run, and the bytes found changed, each the
/// run's Err
static AUDITS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// The audit's counts, in AUDITS' order, for the caller to report
pub fn audits() -> [u64; 6] { AUDITS.each_ref().map(|c| c.load(Ordering::Relaxed)) }

/// FNV-1a's step over 8-byte words, the tail's bytes one by one: a word changed changes the hash, each later step a
/// bijection of it
pub(super) fn fold(mut h: u64, bytes: &[u8]) -> u64 {
    const PRIME: u64 = 0x100_0000_01b3;
    let (words, tail) = bytes.as_chunks::<8>();
    for w in words {
        h = (h ^ u64::from_le_bytes(*w)).wrapping_mul(PRIME);
    }
    for &b in tail {
        h = (h ^ b as u64).wrapping_mul(PRIME);
    }
    h
}

impl Backend {
    /// The effects audit: `p`, the plan `r` was finished into, run one launch at a time, each launch's node
    /// `p.order()[p.steps()[i]]`, each issued by `issue`, run_tape's as `Tape::run` issues it (`Tape::launch`: all of
    /// the node's steps), then the wait. Before a launch, the bytes it declares it leaves as they were -- each source
    /// In, Order or Restoring, with the plant kda_scan's state too, and its output where it writes none (Unwritten) --
    /// are copied back and hashed (`hashed`); once it was waited for, hashed again: each the same, or an Err naming the
    /// plan, the launch, the source and its bytes. A source In or Order on a persistent tensor that no launch of the
    /// tape writes (a weight, a table, a cache the plan only reads; by bytes, as the effect checks meet) is hashed once
    /// before the run and once after it instead, each such range once. Counted (`AUDITS`), and its launches as
    /// `Tape::run` counts them. Allocates nothing: a plan with more persistent sources than `a`'s lists were made with
    /// is an Err, so that no list grows in a run. Out of line, so that run_tape's own run carries the switch's test and
    /// none of the audit's code.
    #[inline(never)]
    pub(super) unsafe fn audited(&self, r: &Rec, p: &Planned, label: &str, a: &mut Audit,
                                 issue: impl Fn(usize) -> Result<(), String>) -> Result<(), String> {
        let (tape, Audit { stage, written, weights, before, plant }) = (p.tape(), a);
        let unit = || format!("audit: plan {:?} '{label}'", p.id);
        // a tape tensor's bytes where resolve linked it: its address and its extent
        let span = |j: u32| {
            let t = &tape.tensors[j as usize].t;
            let n = Desc { ty: t.ty, ne: t.ne, nb: t.nb }.checked_nbytes();
            n.map(|n| (t.data as usize, n)).ok_or_else(|| format!("{}: tape tensor {j}: an extent ggml_nbytes wraps",
                                                                 unit()))
        };
        let root = |t: Id| match r.mem(t) { Mem::View { root, .. } => root, _ => t };
        let persistent = |t: Id| matches!(r.mem(root(t)), Mem::External(_));
        let name = |t: Id| format!("'{}' (node {})", r.recorded(t).name, t.index());
        let node = |i: usize| p.order()[p.steps()[i] as usize];
        let full = |n: usize| {
            format!("{}: more than {n} persistent sources, the entries the audit's lists were made with", unit())
        };
        AUDITS[0].fetch_add(1, Ordering::Relaxed);
        AUDITS[1].fetch_add(p.reads().is_some() as u64, Ordering::Relaxed);
        written.clear();
        for (i, op) in tape.ops.iter().enumerate() {
            let n = r.recorded(node(i));
            for (k, f) in n.eff.into_iter().enumerate() {
                if n.src[k].is_some_and(|s| matches!(f, Eff::Out | Eff::OutPart | Eff::InOut) && persistent(s)) {
                    let (lo, len) = span(op.srcs[k])?;
                    if written.len() == written.capacity() { return Err(full(written.len())); }
                    written.push((lo, lo + len));
                }
            }
        }
        // a weight's bytes: a persistent tensor's that no launch of the tape writes, by the declared effects (a
        // persistent scratch, a write none of them names, is refused by the checks, which the caller turns on with the
        // audit)
        let weight = |s: Id, lo: usize, len: usize| {
            persistent(s) && !written.iter().any(|&(a, b)| a < lo + len && lo < b)
        };
        weights.clear();
        for (i, op) in tape.ops.iter().enumerate() {
            let n = r.recorded(node(i));
            for (k, f) in n.eff.into_iter().enumerate() {
                let Some(s) = n.src[k].filter(|_| matches!(f, Eff::In | Eff::Order)) else { continue };
                let (lo, len) = span(op.srcs[k])?;
                if len == 0 || !weight(s, lo, len) { continue; }
                if weights.len() == weights.capacity() { return Err(full(weights.len())); }
                weights.push((lo, lo + len, root(s)));
            }
        }
        weights.sort_unstable_by_key(|w| (w.0, w.1));
        weights.dedup_by_key(|w| (w.0, w.1));
        before.clear();
        for &(lo, hi, _) in weights.iter() {
            before.push(self.hashed(stage, lo, hi - lo)?);
        }
        let mut sources = 0;
        for (i, op) in tape.ops.iter().enumerate() {
            let (t, mut m) = (node(i), 0);
            let n = r.recorded(t);
            // what the launch leaves as it was, hashed before it: its source, or MAX_SRC for its output, the effect
            // the audit takes, its bytes and their hash
            let mut held = [(0, Eff::In, 0, 0, 0); MAX_SRC + 1];
            for (k, f) in n.eff.into_iter().enumerate() {
                let Some(s) = n.src[k] else { continue };
                let planted = *plant && matches!(n.op, Op::Launch(Lk::KdaScan { .. })) && f == Eff::InOut;
                let f = if planted { Eff::In } else { f };
                if !matches!(f, Eff::In | Eff::Order | Eff::Restoring) { continue; }
                let (lo, len) = span(op.srcs[k])?;
                if len == 0 || (f != Eff::Restoring && weight(s, lo, len)) { continue; }
                held[m] = (k, f, lo, len, self.hashed(stage, lo, len)?);
                m += 1;
            }
            if n.dst == DstEff::Unwritten {
                let (lo, len) = span(op.dst)?;
                held[m] = (MAX_SRC, Eff::In, lo, len, self.hashed(stage, lo, len)?);
                m += 1;
            }
            // the launch alone, as Tape::run issues each: its op's steps
            let ran = issue(i);
            ran.and(self.synced("hipStreamSynchronize (an audited launch)"))?;
            for &(k, f, lo, len, h) in &held[..m] {
                if self.hashed(stage, lo, len)? == h { continue; }
                AUDITS[5].fetch_add(1, Ordering::Relaxed);
                let whose = if k == MAX_SRC { t } else { root(n.src[k].unwrap_or(t)) };
                let what = match k {
                    MAX_SRC => "its output, Unwritten".to_string(),
                    _ if f != n.eff[k] => format!("source {k}, In by the audit's plant, declared InOut"),
                    _ => format!("source {k}, {f:?}"),
                };
                let launch = String::from_utf8_lossy(&tape.names[i]);
                return Err(format!("{}: launch {i} '{}' changed {} {lo:#x}..{:#x} ({what})", unit(),
                                   launch.trim_end_matches('\0'), name(whose), lo + len));
            }
            sources += m as u64;
        }
        for (&(lo, hi, t), &h) in weights.iter().zip(before.iter()) {
            if self.hashed(stage, lo, hi - lo)? != h {
                AUDITS[5].fetch_add(1, Ordering::Relaxed);
                return Err(format!("{}: {} {lo:#x}..{hi:#x}, which no launch of the plan writes, changed in the run",
                                   unit(), name(t)));
            }
        }
        AUDITS[2].fetch_add(tape.ops.len() as u64, Ordering::Relaxed);
        AUDITS[3].fetch_add(sources, Ordering::Relaxed);
        AUDITS[4].fetch_add(weights.len() as u64, Ordering::Relaxed);
        LAUNCHES.fetch_add(tape.ops.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    /// The audit's hash of `bytes` at the device's `at`: copied back through `stage` a piece at a time, each piece
    /// waited for (`d2h`, `synced`), so that bytes of any size are hashed in the staging made at Backend::new and the
    /// device's work before is done
    pub(super) unsafe fn hashed(&self, stage: &mut [u8], at: usize, bytes: usize) -> Result<u64, String> {
        let mut h = 0xcbf2_9ce4_8422_2325;
        for o in (0..bytes).step_by(stage.len()) {
            let n = stage.len().min(bytes - o);
            let read = self.d2h(at + o, stage.as_mut_ptr().cast(), n);
            read.and(self.synced("hipStreamSynchronize (the audit's copies)"))?;
            h = fold(h, &stage[..n]);
        }
        Ok(h)
    }
}

impl Backend {
    /// A persistent owner's memory, `entries` placed by `pack`: a Packed from the allocation funnel, as
    /// ggml_backend_alloc_ctx_tensors makes one buffer for a context's tensors, `what` the owner in its Errs; entered
    /// in the region table's owners where the effect checks are on and `read`, an owner plans read (a snapshot entry is
    /// moved by copies alone, so a plan that read one is refused). In the tests, with no stream, host memory.
    pub fn packed(&self, entries: impl IntoIterator<Item = Desc>, what: &str, read: bool) -> Result<Packed, String> {
        let tabled = read && self.effects.is_some();
        #[cfg(any(test, feature = "test-support"))]
        if self.stream.is_null() { return Packed::host(entries, what, tabled); }
        Packed::new(entries, what, tabled)
    }
}

impl Backend {
    /// `inputs` fed: each at its slot in `p`, this call's plan -- a Plan's own, or `held` where this call's `ours`
    /// filled it (`Planned::slot`, its rules) -- by hipMemcpyAsync on the executor's stream, then one wait, before
    /// which no Err returns, so that no host byte is left to a copy in flight: ggml's set (ggml-cuda.cu:903-909) copies
    /// the same bytes on its per-thread stream and waits for each. No wait where nothing is fed (a rollback's and a
    /// restore's runs).
    pub(super) unsafe fn feeds(&self, p: &Planned, inputs: &[(Tn, &[u8])]) -> Result<(), String> {
        if inputs.is_empty() { return Ok(()); }
        let fed = inputs.iter().try_for_each(|&(t, data)| {
            let at = p.slot(Io::Feed, t, data.len())?;
            #[cfg(any(test, feature = "test-support"))]
            if self.stream.is_null() {
                (at as *mut u8).copy_from_nonoverlapping(data.as_ptr(), data.len());
                return Ok(());
            }
            let hip = hip::get()?;
            let e = (hip.memcpy_async)(at as *mut c_void, data.as_ptr().cast(), data.len(), hip::MEMCPY_HOST_TO_DEVICE,
                                       self.stream);
            hip.check(e, "hipMemcpyAsync (a feed)")
        });
        fed.and(self.synced("hipStreamSynchronize (the feeds)"))
    }

    /// `p`'s outputs as `io` reads them, its f32 ones or its i32 ones, read back into `dst`, one slice each, exactly
    /// its bytes: each at its slot (`Planned::slot`, as `feeds`) by `d2h`, then one wait, before which no Err returns
    /// -- ggml's get (ggml-cuda.cu:911-917) copies the same bytes on its per-thread stream and waits for each. No wait
    /// where nothing is read: a rollback's and a restore's runs.
    pub(super) unsafe fn copy_out<E: Copy>(&self, p: &Planned, io: Io, dst: &mut [&mut [E]]) -> Result<(), String> {
        let outs = if io == Io::ReadI32 { p.outs_i32() } else { p.outs() };
        if dst.len() != outs.len() { return Err(format!("{} output slices for {} outputs", dst.len(), outs.len())); }
        if outs.is_empty() { return Ok(()); }
        let read = outs.iter().zip(dst.iter_mut()).try_for_each(|(&t, d)| {
            let bytes = size_of_val(*d);
            self.d2h(p.slot(io, t, bytes)?, d.as_mut_ptr().cast(), bytes)
        });
        read.and(self.synced("hipStreamSynchronize (the reads)"))
    }

    /// `copy_out` into fresh Vecs, each its output's elements (its Desc's): a one-off's reads, its i32 ones too.
    pub(super) unsafe fn copies<E: Copy + Default>(&self, r: &Rec, p: &Planned, io: Io) -> Result<Vec<Vec<E>>, String> {
        let outs = if io == Io::ReadI32 { p.outs_i32() } else { p.outs() };
        let mut host: Vec<Vec<E>> = outs.iter().map(|&t| vec![E::default(); r.d(t).nelements() as usize]).collect();
        let mut dst: Vec<&mut [E]> = host.iter_mut().map(|v| v.as_mut_slice()).collect();
        self.copy_out(p, io, &mut dst)?;
        Ok(host)
    }

    /// `bytes` from the device's `at` into `dst` by hipMemcpyAsync on the executor's stream, not waited for; in the
    /// tests, with no stream, host memory's.
    pub(super) unsafe fn d2h(&self, at: usize, dst: *mut c_void, bytes: usize) -> Result<(), String> {
        #[cfg(any(test, feature = "test-support"))]
        if self.stream.is_null() {
            dst.cast::<u8>().copy_from_nonoverlapping(at as *const u8, bytes);
            return Ok(());
        }
        let hip = hip::get()?;
        let e = (hip.memcpy_async)(dst, at as *const c_void, bytes, hip::MEMCPY_DEVICE_TO_HOST, self.stream);
        hip.check(e, "hipMemcpyAsync (a read)")
    }

    /// The executor's stream waited for, the copies on it done; `what` names the wait in its Err, the one text made.
    /// In the tests, with no stream, nothing to wait for.
    pub(super) unsafe fn synced(&self, what: &'static str) -> Result<(), String> {
        #[cfg(any(test, feature = "test-support"))]
        if self.stream.is_null() { return Ok(()); }
        let hip = hip::get()?;
        hip.check((hip.stream_synchronize)(self.stream), what)
    }
}

impl Drop for Backend {
    fn drop(&mut self) {
        if !self.stream.is_null() { if let Ok(hip) = hip::get() { unsafe { (hip.stream_destroy)(self.stream) }; } }
    }
}

/// MemAvailable, in bytes: on this APU the GPU's pool is system RAM, so this is the device's headroom.
pub fn mem_available() -> Option<u64> {
    std::fs::read_to_string("/proc/meminfo").ok()?.lines().find(|l| l.starts_with("MemAvailable:"))?
        .split_whitespace().nth(1)?.parse::<u64>().ok().map(|kb| kb * 1024)
}
