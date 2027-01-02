//! The plans: a recording (`Rec`) finished into a plan, given a region of memory and run on backend.rs's `Backend`.
//!
//! The file holds:
//! - the finalizers (`impl Backend`), which finish a recording. `plan_with`, `plan_within` and `plan_nodes` make a
//!   `Plan`, kept and run many times; `compute_full_with`, `compute_in` and `compute_in_into` compute once; `reserve`
//!   and `measure` size a buffer
//! - where plans live: a region of their own, an `Arena` that several share, or the prefill's `Scratch`; and `place`,
//!   which moves plans into one of the last two
//! - `Feeds`, a run's inputs, and `Short`, the refusal of a chunk too large for its scratch
//! - instruments: `Laps` (a chunk's host times), the census line, the counts of relinks, poison mode's fill, and shift
//!   mode, which moves every region one step between runs
//!
//! A plan's tensors hold its values only until another plan runs in the same region. The region notes which plan ran in
//! it last (`Region::ran`). So a plan that reads another plan's tensors (`Home::Of`) runs only where that plan ran
//! last, and `Backend::read` reads only the plan that did.
//!
//! Who owns the memory: a plan with bytes of its own, an `Arena` and a `Scratch` each hold their region by an `Rc`, so
//! that no order of drops frees a region under a plan. `release` ends an arena or a scratch and says so if a plan still
//! holds it.
//!
//! The tests at the end are backend.rs's too.

use std::array::from_fn;
use std::cell::{Cell, OnceCell, RefCell};
use std::ffi::{c_int, c_void};
use std::fmt::{self, Arguments, Display, Formatter};
use std::rc::{Rc, Weak};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use super::backend::{mem_available, Backend, ExecOpts, Shift};
use super::rec::{graph_name, Desc, ExtKey, Fit, Import, Io, Mem, PlanId, Planned, Rec, Tn, ALIGN};
use super::{hip, mem::{self, Region, Unreleased}};
use crate::{capture, corpus, registry};

impl ExecOpts {
    /// The bytes each compute region is made larger by (`alloc`, `share`, `reserve`): SHIFT in shift mode, else none.
    /// No fit reads them: Arena::bytes and Scratch::bytes leave them out, so that join, place_in, the chunk's Short,
    /// the batched plans' room and a caller's own placements decide as with the mode off
    fn slack(&self) -> usize { if self.shift == Shift::Off { 0 } else { SHIFT } }
}

impl Backend {
    /// Compute a recording once: plan it, run it in a region of its own, and read back its f32 outputs, then its i32
    /// ones. The outputs, i32 outputs and sinks are the Rec's (`Rec::out`, `out_i32`, `sink`), as in every finalizer.
    /// The Rec's order pins (`Rec::pin`) are nodes expanded BEFORE the outputs and left unflagged, which fixes the
    /// graph order. A pin that a later node reads is executed either way, and only its position changes; one that no
    /// output or sink reaches is executed because it is pinned.
    ///
    /// The plan goes into the Backend's `held` (`ours`), in a region of its need (`alloc`), and its tape, resolved
    /// there, runs. In shift mode the plan is linked at the mode's offset in its region, 0 and one step in turn
    /// (`toggle`, `within`), as for every run that reads no plan's bytes. The region is freed at the call's end, after
    /// an Err too. No plan's bytes are in it, so a reader of the plan that ran before may still follow.
    pub fn compute_full_with(&self, ctx: &Rec, inputs: &[(Tn, &[u8])])
                             -> Result<(Vec<Vec<f32>>, Vec<Vec<i32>>), String> {
        unsafe {
            let label = corpus::take_label();

            // a fresh buffer every call, freed at the end; a caller that computes chunk after chunk keeps one instead
            // (`Scratch`)
            let alloc_log = self.opts.alloc_log;
            let t_alloc = std::time::Instant::now();
            // the recording's plan in a buffer of its own, its tape resolved there
            let (own, bytes) = {
                let mut held = self.held.borrow_mut();
                let _ = self.ours(ctx, None, Fin::ComputeFull, &label, &mut held)?;
                let own = self.alloc(held.need(), "oneoff")?;
                // shift mode: linked one step along, which its region's slack holds
                let shift = self.toggle();
                within(held.need(), shift, own.size(), format_args!("compute_full_with '{label}'"))?;
                held.resolve(own.base() + shift, None)?;
                (own, held.need())
            };
            if alloc_log {
                eprintln!("  compute buffer {} MiB for {} nodes, allocated in {:.1} ms, {:.2} GiB available after",
                          bytes >> 20, self.held.borrow().order().len(), t_alloc.elapsed().as_secs_f64() * 1e3,
                          mem_available().unwrap_or(0) as f64 / (1u64 << 30) as f64);
            }
            let r = (|| {
                // `held`, this call's plan, shared across the poison's ranges (in the closure, so that an Err still
                // frees the buffer below), the feed, the run (exec's executor borrows it too) and the reads
                let held = self.held.borrow();
                let p = &*held;
                if self.opts.poison { poison(&ranges(ctx, p)?)?; }
                self.feeds(p, inputs)?;
                self.exec(ctx, &label, None)?;
                let got = self.copies(ctx, p, Io::Read)?;
                let ints = self.copies(ctx, p, Io::ReadI32)?;
                Ok((got, ints))
            })();
            let t_free = std::time::Instant::now();
            drop(own);
            if alloc_log {
                eprintln!("  compute buffer freed in {:.1} ms", t_free.elapsed().as_secs_f64() * 1e3);
            }
            r
        }
    }
}

impl Backend {
    /// Run the Backend's `held` plan, which its caller placed and resolved, on the executor. The dumps, behind one
    /// check: a corpus records the tape under `label`, and the launch capture puts the run's launches in a unit under
    /// it. A prefill chunk's `laps` end here, before the executor runs it; the chunk host line's count is the walk's.
    /// `r` is the recording `held` was finished from, which the audit reads.
    unsafe fn exec(&self, r: &Rec, label: &str, laps: Option<&mut Laps>) -> Result<(), String> {
        let held = self.held.borrow();
        let run = held.tape();
        let _unit = if registry::on() {
            corpus::tape(label, run);
            capture::unit(label)
        } else {
            None
        };
        if let Some(l) = laps {
            l.print(held.order().len() as c_int);
        }
        self.run_tape(r, &held, label)
    }
}

/// What a prefill chunk's host does before its run, in order, as `Laps` times it: the plan and its checks (the label,
/// the scratch's check, then the recording's finish, `ours`), placing it in the scratch (and resolving its tape there),
/// the feeds, and the tape the executor reads (and the dumps).
enum Stage { Plan, Place, Feed, Tape }

/// `Stage`'s names on the line, in its order
const STAGES: [&str; 4] = ["plan", "place", "feed", "tape"];

/// A prefill chunk's host time where `ExecOpts::exec_time` is on (compute_in_into's): each stage's span, from the end
/// of the one before it, so that the total, their sum, is the time from the finalizer's entry to its run. With the time
/// off it reads no clock.
struct Laps {
    at: Option<Instant>,
    spans: [Duration; 4],
}

impl Laps {
    fn start(on: bool) -> Laps { Laps { at: on.then(Instant::now), spans: [Duration::ZERO; 4] } }

    /// `stage` over: its span the time since the last one's end.
    fn lap(&mut self, stage: Stage) {
        if let Some(at) = &mut self.at {
            let now = Instant::now();
            self.spans[stage as usize] = now - *at;
            *at = now;
        }
    }

    fn total(&self) -> Duration { self.spans.iter().sum() }

    /// The tape's stage over and the chunk's line, `chunk host:`, before run_tape's `exec:` line: its nodes,
    /// each span and the total, in ms.
    fn print(&mut self, nodes: c_int) {
        if self.at.is_some() {
            self.lap(Stage::Tape);
            eprintln!("chunk host: {nodes} nodes{self}");
        }
    }
}

impl Display for Laps {
    /// The spans by name, then the total
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        for (stage, span) in STAGES.iter().zip(self.spans) {
            write!(f, ", {stage} {:.3} ms", span.as_secs_f64() * 1e3)?;
        }
        write!(f, ", total {:.3} ms", self.total().as_secs_f64() * 1e3)
    }
}

impl Backend {
    /// A compute region of `need` bytes, at least ALIGN's, named `region:<what>` (`region`): a plan's (`alone`) or a
    /// one-off's (compute_full_with). In shift mode it is larger by the mode's slack.
    fn alloc(&self, need: usize, what: &str) -> Result<Region, String> {
        let size = need.max(ALIGN) + self.opts.slack();
        self.region(size, what, format_args!("plan: no buffer of {} MiB", size >> 20))
    }

    /// `size` bytes for plans, `region:<what>` to a dump's registry: a Region from the allocation funnel. Its Err is
    /// `refused`'s text where hipMalloc fails, and Region's own otherwise (0 bytes, a base off ALIGN, a full region
    /// table). It is entered in the region table where the effect checks are on (`effects`; mem.rs's `outside`). In the
    /// tests, with no stream, it is host memory.
    fn region(&self, size: usize, what: &str, refused: Arguments) -> Result<Region, String> {
        #[cfg(any(test, feature = "test-support"))]
        if self.stream.is_null() { return Region::host(size, what, self.effects.is_some(), self.id); }
        Region::new(size, what, self.effects.is_some(), self.id, refused)
    }
}

impl Backend {
    /// Poison mode (`ExecOpts::poison`): every byte `plan` owns where it lives now set to 0xFF -- NaN in f32 and f16 --
    /// before the run: its Planned's ranges (`ranges`). A rollback or restore owns nothing: what it reads must survive,
    /// and does.
    unsafe fn poison_plan(&self, plan: &Plan) -> Result<(), String> {
        // a rollback or restore reads another plan's tensors -- views of them, or the tensors themselves -- and owns
        // none
        if plan.reads().is_some() { return Ok(()); }
        let mut owned = plan.owned.borrow_mut();
        if owned.is_none() {
            *owned = Some(ranges(&plan.ctx, &plan.planned.borrow())?);
        }
        poison(owned.as_ref().unwrap())
    }
}

/// The byte ranges a plan or a chunk owns where it lives now, which poison mode fills: `p`'s, `r`'s plan as `resolve`
/// last linked it -- each root it owns at its base plus its offset, its Desc's bytes. Err for a plan not linked.
fn ranges(r: &Rec, p: &Planned) -> Result<Vec<(usize, usize)>, String> {
    let base = p.base().ok_or("poison: the plan is not linked")?;
    let ours: Vec<_> = p.owned().iter().zip(p.offsets()).map(|(&t, &o)| (base + o, r.d(t).nbytes())).collect();
    Ok(ours)
}

/// Poison mode's fill: 0xFF, NaN in f32 and f16. Waited for, since the executor's stream, which the feeds go on, does
/// not wait for the null stream's work (STREAM_NON_BLOCKING), and after a fill's Err too, so that none is left in
/// flight. Only poison mode pays for this wait.
unsafe fn poison(ranges: &[(usize, usize)]) -> Result<(), String> {
    let hip = hip::get()?;
    let fill = |&(p, n): &(usize, usize)| hip.check((hip.memset)(p as *mut c_void, 0xFF, n), "hipMemset (poison)");
    let filled = ranges.iter().try_for_each(fill);
    filled.and(hip.check((hip.device_synchronize)(), "hipDeviceSynchronize (poison)"))
}

/// census's line for a plan, printed where `on` (`ExecOpts::census`): its `n` nodes, each a view or a launch. The nodes
/// are the walk's for the six finalizers of `ours`, and the list plan_nodes was given for an ordered plan (`ordered`)
fn census(on: bool, n: usize) {
    if on { eprintln!("census: {n} nodes"); }
}

/// The finalizers `ours` finishes a recording for, which its Errs name (`FIN`); plan_nodes, `finish_ordered`'s, has
/// no Fin.
#[derive(Clone, Copy)]
enum Fin { PlanWith, PlanWithin, ComputeFull, ComputeIn, Reserve, Measure }

/// Each finalizer's name, by Fin, then plan_nodes': `ours`' Errs and `ordered`'s effects Err name them, and `effects`
/// gives its counts by all seven.
pub const FIN: [&str; 7] = ["plan_with", "plan_within", "compute_full_with", "compute_in_into", "reserve", "measure",
                            "plan_nodes"];

/// The plans each finalizer's effect checks held (`ExecOpts::checks`), by Fin, then plan_nodes'
static EFFECTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// The plans checked, by finalizer (FIN's names), for a caller's report
pub fn effects() -> [(&'static str, u64); 7] { from_fn(|k| (FIN[k], EFFECTS[k].load(Ordering::Relaxed))) }

/// The relinks and the runs of plans (`Plan::relink`): a plan's own, linked again at its home, then a reader's, its
/// imports at its producer's base where that ran. Linking is eager where a plan is made, moved or ordered. So where no
/// base moves without a move every relink count is 0, and the counts of the runs show that the compare ran.
static RELINKS: [[AtomicU64; 2]; 2] = [const { [const { AtomicU64::new(0) }; 2] }; 2];

/// The plans' and the readers' relinks, then their runs, for a caller's report
pub fn relinks() -> [(&'static str, [u64; 2]); 2] {
    let n = |k: usize| RELINKS[k].each_ref().map(|c| c.load(Ordering::Relaxed));
    [("plans", n(0)), ("readers", n(1))]
}

/// Shift mode's step (`ExecOpts::shift`): what every region a plan, a one-off or a chunk is placed in is made larger by
/// (`slack`), and how far past its base they link every other run that reads no plan's bytes (`toggle`); a multiple of
/// the recorder's alignment, so that every place a layout puts a root keeps it
const SHIFT: usize = 1 << 20;
const _: () = assert!(SHIFT.is_multiple_of(ALIGN), "the shift keeps the recorder's alignment");

/// Shift mode's step bound, relink's alone, where `unit` links a plan `shift` past its home: within `slack`, the
/// running Backend's, which its region was made with. The region was checked to hold the plan's need and that slack
/// where the home was written (`within`). Err naming the unit
fn shifted(shift: usize, slack: usize, unit: impl Display) -> Result<(), String> {
    if shift <= slack { return Ok(()); }
    Err(format!("{unit}: {shift:#x} past its region's base, more than the {:#x} of slack it was made with", slack))
}

/// Shift mode's region check: `need` bytes linked `shift` past a region's base end within its `size`. resolve checks
/// nothing about the base it is given, so this comes first: for a made plan, its need and the slack where its home is
/// written (`taped`); for a moved one, the same before anything moves (`place`; a relink's step stays within that
/// slack, `shifted`); for a one-off and a chunk, the toggle's offset. Err naming the unit
fn within(need: usize, shift: usize, size: usize, unit: impl Display) -> Result<(), String> {
    if need + shift <= size { return Ok(()); }
    Err(format!("{unit}: {need} B at {shift:#x} past its region's base would end past the region's {size} B"))
}

/// Shift mode's toggles, then the reader relinks that the planted fault skipped (`Shift::On`'s `fault`)
static SHIFTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The toggles and the skipped reader relinks, for a caller's report in shift mode
pub fn shifts() -> [u64; 2] { SHIFTS.each_ref().map(|c| c.load(Ordering::Relaxed)) }

impl Backend {
    /// The recording's plan, which the finalizer places and runs: `r` finished within `limit` into `out`. A corpus
    /// records its layout (not a measure's, whose one record is its need), and census prints its line, both before a
    /// Short's refusal.
    ///
    /// The inner result is finish's outcome. Its Err for an input no launch reads leaves the plan whole, and the
    /// finalizer decides what it means: `alone` refuses the plan; the four that plan into `held` read the need alone, a
    /// chunk's Short its need past the room, and an unread input is refused at its feed (`Planned::slot`).
    ///
    /// The outer Err is any other Err of finish, its lives check's among them (rec.rs's `held_lives`), a launch's
    /// tensor past the end of a persistent one or of an import (`held_roots`), or, where the effect checks are on, one
    /// of theirs (`Rec::effects`, mem.rs's `outside`), each prefixed `layout: {fin} '{label}': `, so that a log names
    /// the finalizer and the label: ours is finish's only caller outside the tests.
    ///
    /// finish's lives are rounded to ALIGN, and its lives check takes that as given. No alignment is checked here:
    /// every region and owner is held to ALIGN at its making.
    fn ours(&self, r: &Rec, limit: Option<usize>, fin: Fin, label: &str, out: &mut Planned)
            -> Result<Result<Fit, String>, String> {
        let unit = || format!("layout: {} '{label}'", FIN[fin as usize]);
        #[cfg(any(test, feature = "test-support"))]
        r.held_as(self.stream.is_null()).map_err(|e| format!("{}: {e}", unit()))?;
        let fit = r.finish(limit, out);
        let hard = fit.as_ref().err().filter(|e| !e.starts_with("plan: input"));
        if let Some(e) = hard { return Err(format!("{}: {e}", unit())); }
        r.held_roots(out.order()).map_err(|e| format!("{}: {e}", unit()))?;
        // the effect checks, where they are on: the plan's declared effects held, and its links to the own-bytes rule
        // (`checked`), the check's Err prefixed as finish's; then its persistent tensors outside every live plan region
        // (mem.rs's table), prefixed so too
        if let Some(e) = &self.effects {
            r.effects(out, &mut e.borrow_mut()).map_err(|e| format!("{}: {e}", unit()))?;
            mem::outside(r).map_err(|e| format!("{}: {e}", unit()))?;
            out.checked = true;
            EFFECTS[fin as usize].fetch_add(1, Ordering::Relaxed);
        }
        if !matches!(fin, Fin::Measure) { corpus::layout(label, out.lives(), out.layout()); }
        census(self.opts.census, out.order().len());
        Ok(fit)
    }
}

impl Backend {
    /// Shift mode: before a run that reads no plan's bytes -- run_into's of a plan with no reads, a one-off's, a
    /// chunk's -- every region's next link one step along, +0 and +1 MiB in turn, counted (`SHIFTS`); the offset it is
    /// at now, which relink adds to a plan's home and a one-off and a chunk to their buffer's base. A reader never
    /// toggles: its producer ran last, and it links where that ran. With the mode off nothing moves.
    fn toggle(&self) -> usize {
        if self.opts.shift != Shift::Off {
            self.shift.set(self.shift.get() ^ SHIFT);
            SHIFTS[0].fetch_add(1, Ordering::Relaxed);
        }
        self.shift.get()
    }

    /// Shift mode's poison: of `n` bytes at `old`, a plan's place before its relink, the part that `n` at `new` do not
    /// cover, set to 0xFF -- NaN in f32 and f16 -- by hipMemsetAsync on the executor's stream, then a wait, so that a
    /// run that fails before its own wait leaves no fill in flight: a reader still linked there reads NaN, not its
    /// producer's last bytes, which a repeated step leaves equal. In the tests, with no stream, host memory's bytes.
    unsafe fn vacate(&self, old: usize, new: usize, n: usize) -> Result<(), String> {
        let gap = old.abs_diff(new).min(n);
        let at = if new > old { old } else { old + n - gap };
        if gap == 0 { return Ok(()); }
        #[cfg(any(test, feature = "test-support"))]
        if self.stream.is_null() {
            (at as *mut u8).write_bytes(0xFF, gap);
            return Ok(());
        }
        let hip = hip::get()?;
        let filled = hip.check((hip.memset_async)(at as *mut c_void, 0xFF, gap, self.stream),
                               "hipMemsetAsync (a vacated window)");
        filled.and(self.synced("hipStreamSynchronize (a vacated window)"))
    }
}

/// A run's inputs and their bytes, without a heap allocation: a decode step feeds at most this many.
pub struct Feeds<'a> { f: [(Tn, &'a [u8]); 16], n: usize }

impl<'a> Feeds<'a> {
    pub fn new() -> Feeds<'a> { Feeds { f: [(Tn::default(), &[]); 16], n: 0 } }
    pub fn push(&mut self, t: Tn, bytes: &'a [u8]) {
        assert!(self.n < self.f.len(), "more than {} inputs to one run", self.f.len());
        self.f[self.n] = (t, bytes);
        self.n += 1;
    }
    pub fn as_slice(&self) -> &[(Tn, &'a [u8])] { &self.f[..self.n] }
}

/// Where a plan's bytes are
enum Home {
    /// Its layout lies at this region's base: the region made for it, or an arena's or a scratch's, whose plans take
    /// turns there. The plan keeps it alive.
    Own(Rc<Region>),
    /// It owns no byte and reads `producer`'s, in the region `at`. It keeps nothing alive: once the region is gone,
    /// with the last plan, arena or scratch that keeps it, it is refused. `_counted` counts it on its producer while it
    /// lives (`Plan::readers`).
    Of { producer: PlanId, at: Weak<Region>, _counted: Rc<()> },
}

/// A graph built once and run many times, as in the decode loop. The plan keeps its recording and reuses the
/// same tape for each set of inputs. If the plan moves, `relink` updates the addresses before the next run.
pub struct Plan {
    /// the Rec it was recorded in, owned; its plan is its Planned alone
    ctx: Rec,
    /// where its bytes are, set where it is made and by each move (`place`). run_into links the plan there, shift
    /// mode's step along, or a reader where its producer ran, if its Planned was linked elsewhere (`relink`)
    home: Home,
    bytes: usize,       // its layout's bytes, wherever it lives now
    id: PlanId,
    /// the recording's plan, its tape resolved where its bytes are: plan_with's and plan_within's, and plan_nodes'
    /// ordered one, linked at its producer's base. Behind a RefCell, so that run_into relinks it through the `&Plan` it
    /// runs (`relink`), its one mutable borrow, taken only there and only where a base differs; every other borrow
    /// shared and scoped to its statement or its fn
    planned: RefCell<Planned>,
    /// the byte ranges it owns where it lives now (poison mode), made at its first poison since it moved; moved with a
    /// relink
    owned: RefCell<Option<Vec<(usize, usize)>>>,
    label: String,      // a corpus's label for its records: empty, and never allocated, without one
    dumped: Cell<bool>, // its tape is in the corpus since it was made, last moved or relinked
    /// shared with each ordered plan that reads it (`plan_nodes`), and made with the first: it moves with all that live
    readers: OnceCell<Rc<()>>,
}

/// `compute_in_into`'s refusal of a graph larger than the reserved scratch, `need` bytes against the `have` reserved:
/// the prefill computes the chunk in two halves instead (the allocator does not pack monotonically, so no sweep of
/// shapes at startup can promise that every chunk fits). Its Display is the refusal's text, which compute_in's Err
/// gives.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Short {
    pub need: usize,
    pub have: usize,
}

impl Display for Short {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        write!(f, "this chunk needs {} KiB of scratch, {} KiB are reserved (the worst chunk was not the worst)",
               self.need >> 10, self.have >> 10)
    }
}

/// One buffer that several plans take turns in. A plan's run is over once its outputs
/// are read back, and the decode loop runs one plan at a time, so the plans need not each keep a
/// buffer: they can all live at one base, each in its own layout, in a buffer the size
/// of the largest. What that gives up: a plan's tensors hold its values only until the next plan
/// runs there — hence the region's note of the last one, checked by `run` and `read`. Its memory lives until the arena
/// and every plan in it are gone; `release` ends it with a word if one is not.
pub struct Arena {
    buf: Rc<Region>,
    /// the slack its region was made with: shift mode's, by its Backend's switch
    slack: usize,
}

impl Arena {
    /// Free its memory now. While a plan lives in it this is an Err that names the arena and gives it back.
    pub fn release(self) -> Result<(), Unreleased<Arena>> {
        let slack = self.slack;
        Region::release(self.buf).map_err(|e| e.map(|buf| Arena { buf, slack }))
    }

    /// What its plans may take: its region's bytes, shift mode's slack left out
    pub fn bytes(&self) -> usize { self.buf.size().saturating_sub(self.slack) }
}

/// The prefill's buffer, kept from startup on instead of one per chunk.
/// `reserve` sizes it once for the worst chunk, at startup; every chunk after is planned into the
/// same buffer, and the decode plans live there too — prefill and decode never run together.
/// Its memory lives as an `Arena`'s does.
pub struct Scratch {
    buf: Rc<Region>,
    /// the slack `reserve` made it with, its Backend's
    slack: usize,
}

impl Scratch {
    /// Free its memory now, as `Arena::release` does
    pub fn release(self) -> Result<(), Unreleased<Scratch>> {
        let slack = self.slack;
        Region::release(self.buf).map_err(|e| e.map(|buf| Scratch { buf, slack }))
    }

    /// What a chunk or a plan placed in it may take: its region's bytes, shift mode's slack left out
    pub fn bytes(&self) -> usize { self.buf.size().saturating_sub(self.slack) }
}

impl Backend {
    /// Plan a recording to run many times. The outputs (`Rec::out`) are live to its end, so that nothing reuses their
    /// storage; the sinks (`Rec::sink`) are executed and never read (cache write-backs); the Rec's order pins come
    /// first (see `compute_full_with`). The Rec is moved in. The plan is the recording's alone (`alone`). Its inputs,
    /// the tensors `run` writes, are the Rec's own (`Rec::input`).
    pub fn plan_with(&self, ctx: Rec) -> Result<Plan, String> {
        unsafe {
            let label = corpus::take_label();
            match self.alone(ctx, None, Fin::PlanWith, label)? {
                Ok(plan) => Ok(plan),
                Err(_) => unreachable!("no limit"),
            }
        }
    }

    /// `plan_with`, unless the plan would need more than a `limit` given: then nothing is allocated and the need comes
    /// back as `Ok(Err(bytes))` -- the recording's layout's need. For a plan that must fit a buffer that already exists
    /// (the batched plans in the prefill scratch); None where no buffer bounds it.
    pub fn plan_within(&self, ctx: Rec, limit: Option<usize>) -> Result<Result<Plan, usize>, String> {
        unsafe {
            let label = corpus::take_label();
            self.alone(ctx, limit, Fin::PlanWithin, label)
        }
    }

    /// `plan` with its tape where the executor runs it (`place` makes it again after a move): the recording's resolved
    /// at its buffer's base, or, for an ordered plan, which owns nothing, with its imports at `producer`, the base of
    /// the plan it reads. So no run reads a tape for the first time, which may come inside a request.
    unsafe fn taped(&self, mut plan: Plan, producer: Option<usize>) -> Result<Plan, String> {
        let p = plan.planned.get_mut();
        let base = match &plan.home {
            Home::Own(region) => {
                // its need and shift mode's slack within its region, where relink may link it a step along
                within(p.need(), self.opts.slack(), region.size(), format_args!("plan '{}'", plan.label))?;
                region.base()
            }
            Home::Of { .. } => 0,
        };
        p.resolve(base, producer)?;
        // a corpus records every plan as it was made, run or not
        if corpus::on() { corpus::plan(&plan.label, p.tape()); }
        Ok(plan)
    }

    /// A plan of the nodes given, in order, with nothing allocated: every node's memory is already someone's -- views
    /// of `reads`'s tensors, and copies into cache tensors -- which is what a rollback is. It can run only where
    /// `reads` is the last plan that ran in its region: any other there may have overwritten what it reads. And every
    /// tensor of another plan it reads must be `reads`'s, imported from it (`Rec::imports_from`): `run`'s guard sees
    /// `reads` alone. The plan is the Rec's ordered plan of `nodes` (`finish_ordered`, in `ordered`), its tape linked
    /// at `reads`' base (`Plan::base`); it moves with `reads` from here (`place`).
    pub fn plan_nodes(&self, ctx: Rec, nodes: &[Tn], reads: &Plan) -> Result<Plan, String> {
        unsafe {
            let label = corpus::take_label();
            ctx.imports_from(reads.id)?;
            self.ordered(ctx, nodes, reads, label)
        }
    }

    /// plan_with's and plan_within's plan of `r`: `ours`; its refusal past `limit`, recorded in a corpus; then an input
    /// no launch reads refused in finish's words, its first in the Rec's order; a buffer of the need, `region:own`
    /// (`alloc`); plan_with's line of the allocation log, its node count the walk's; the Planned resolved at the
    /// buffer's base (`taped`).
    unsafe fn alone(&self, r: Rec, limit: Option<usize>, fin: Fin, label: String)
                    -> Result<Result<Plan, usize>, String> {
        let mut p = Planned::default();
        let fit = self.ours(&r, limit, fin, &label, &mut p)?;
        if let Ok(Fit::Short { need, have }) = fit {
            corpus::refusal(&label, need, have);
            return Ok(Err(need));
        }
        fit?;
        let buf = self.alloc(p.need(), "own")?;
        if matches!(fin, Fin::PlanWith) && self.opts.alloc_log {
            eprintln!("  plan: inspiral's layout {} MiB for {} nodes", p.need() >> 20, p.order().len());
        }
        r.release_finish();
        let (bytes, id) = (p.need(), p.id);
        let plan = Plan { ctx: r, home: Home::Own(Rc::new(buf)), bytes, id, planned: RefCell::new(p),
                          owned: RefCell::new(None), label, dumped: Cell::new(false), readers: OnceCell::new() };
        self.taped(plan, None).map(Ok)
    }

    /// plan_nodes' plan of `r`: finish_ordered's, its Errs the plan's; the allocation log's count and census's line its
    /// nodes'; linked at the producer's base (`Plan::base`): an import's place is its producer Planned's own
    /// (`export`). An Err for a producer that is an ordered plan itself, another Backend's, or not linked. Counted on
    /// its producer (`readers`).
    unsafe fn ordered(&self, r: Rec, nodes: &[Tn], reads: &Plan, label: String) -> Result<Plan, String> {
        let Home::Own(region) = &reads.home else {
            return Err("plan_nodes: its producer owns no bytes: it reads another plan's".into());
        };
        region.made_by(self.id, format_args!("plan_nodes"))?;
        #[cfg(any(test, feature = "test-support"))]
        r.held_as(self.stream.is_null()).map_err(|e| format!("layout: {} '{label}': {e}", FIN[6]))?;
        let mut p = Planned::default();
        let fit = r.finish_ordered(nodes, reads.id, &mut p);
        if self.opts.alloc_log { eprintln!("  plan_nodes: {} nodes placed", nodes.len()); }
        census(self.opts.census, nodes.len());
        fit?;
        r.held_roots(nodes).map_err(|e| format!("layout: {} '{label}': {e}", FIN[6]))?;
        // the effect checks, as `ours` holds a made plan, prefixed as its Errs are, the regions' rule too; not
        // `checked`: it owns no byte
        if let Some(e) = &self.effects {
            r.effects(&p, &mut e.borrow_mut()).map_err(|e| format!("layout: {} '{label}': {e}", FIN[6]))?;
            mem::outside(&r).map_err(|e| format!("layout: {} '{label}': {e}", FIN[6]))?;
            EFFECTS[6].fetch_add(1, Ordering::Relaxed);
        }
        r.release_finish();
        let base = reads.base().ok_or("plan_nodes: its producer is placed nowhere")?;
        let home = Home::Of { producer: reads.id, at: Rc::downgrade(region),
                              _counted: Rc::clone(reads.readers.get_or_init(Rc::default)) };
        let id = p.id;
        let plan = Plan { ctx: r, home, bytes: 0, id, planned: RefCell::new(p), owned: RefCell::new(None), label,
                          dumped: Cell::new(false), readers: OnceCell::new() };
        self.taped(plan, Some(base))
    }

    /// Write the inputs, compute, read the outputs back as f32.
    pub fn run(&self, plan: &Plan, feeds: &[(Tn, &[u8])]) -> Result<Vec<Vec<f32>>, String> {
        let mut host: Vec<Vec<f32>> = (0..plan.ctx.outs().len()).map(|i| vec![0.0f32; plan.out_len(i)]).collect();
        let mut outs: Vec<&mut [f32]> = host.iter_mut().map(|v| v.as_mut_slice()).collect();
        self.run_into(plan, feeds, &mut outs)?;
        Ok(host)
    }

    /// The f32s of `t`, a tensor of `plan`'s Rec, read whole at its place: a debug read, as of a rollback's snapshot
    /// view, or of a root it imports from the plan it reads. Its place (`Rec::place`: an import's at the producer's
    /// base its link took, a view's plus its offset) under a read's rule, a contiguous f32's (`Io::Read`), then read
    /// there by `d2h` and a wait, before which no Err returns. Err unless `plan` is the last that ran in the region its
    /// tensors are in: one that never ran, whose run failed, that moved since, or after which another plan, a chunk or
    /// its own reader ran there has no bytes, or not certainly its own.
    pub fn read(&self, plan: &Plan, t: Tn) -> Result<Vec<f32>, String> {
        let region = plan.region(self, "read")?;
        if region.ran().map(|(id, _)| id) != Some(plan.id) {
            return Err(format!("read '{}': not the last plan that ran: its tensors may be overwritten", plan.label));
        }
        unsafe {
            let (at, d) = plan.ctx.place(&plan.planned.borrow(), t)?;
            Io::Read.holds(&d, d.nelements() as usize * 4).map_err(|e| format!("read '{}': {e}", plan.label))?;
            let mut v = vec![0.0f32; d.nelements() as usize];
            let read = self.d2h(at, v.as_mut_ptr().cast(), v.len() * 4);
            read.and(self.synced("hipStreamSynchronize (a read)")).map(|()| v)
        }
    }

    /// `run`, its outputs written into `outs` -- one slice per output, each exactly its length -- instead of fresh
    /// Vecs: how a decode step runs, so that it allocates nothing. The device never knew where the host copy goes, so
    /// the bytes are the same.
    ///
    /// A reader runs only where its producer is the last plan that ran, which the region of its tensors notes with the
    /// base it ran at. The region names no plan during the run (`Region::begin`), and this one after it. Its Planned is
    /// linked again where its bytes are, a reader's at that base (`relink`), before anything reads a place of it. In
    /// shift mode a plan that reads none moves every region one step along first (`toggle`), and is linked there.
    pub fn run_into(&self, plan: &Plan, feeds: &[(Tn, &[u8])], outs: &mut [&mut [f32]]) -> Result<(), String> {
        let n = plan.ctx.outs().len();
        if outs.len() != n || outs.iter().enumerate().any(|(i, o)| o.len() != plan.out_len(i)) {
            return Err(format!("run_into: {} output slices of {:?} for a plan with outputs of {:?}", outs.len(),
                               outs.iter().map(|o| o.len()).collect::<Vec<_>>(),
                               (0..n).map(|i| plan.out_len(i)).collect::<Vec<_>>()));
        }
        // held until the run is over: a reader keeps no region alive, and its producer may go
        let region = plan.region(self, "run_into")?;
        let at = match plan.reads() {
            // never a step along: its producer ran last, and it links where that ran
            Some(producer) => match region.ran() {
                Some((id, base)) if id == producer => (0, Some(base)),
                _ => return Err("a plan that reads another plan's tensors ran after a third graph: they may be overwritten".into()),
            },
            None => (region.base() + self.toggle(), None),
        };
        // no plan from here to `done`: a run that fails part way leaves none to pass the guard by
        let run = region.begin();
        // linked where its bytes are now, before its dumps, its poison and its feeds read its places
        plan.relink(self, at)?;
        unsafe {
            // the dumps, behind one check: a corpus records the plan's tape at its first run since it was made, moved
            // or relinked, and the launch capture puts this run's launches in a unit under its label
            let _unit = if registry::on() { dump_run(plan) } else { None };
            if self.opts.poison { self.poison_plan(plan)?; }
            self.feeds(&plan.planned.borrow(), feeds)?;
            // the recording's tape, resolved where the plan was made and after each move
            self.run_tape(&plan.ctx, &plan.planned.borrow(), &plan.label)?;
            run.done(plan.id, at.1.unwrap_or(at.0));
            // the reads at the plan's slots: an Err of theirs leaves the plan the last, its tensors whole
            self.copy_out(&plan.planned.borrow(), Io::Read, outs)
        }
    }

    /// Move `plans` into one Arena the size of the largest (see `place`): `region:<what>` to a dump's registry. In
    /// shift mode its region is larger by the mode's slack.
    pub fn share(&self, plans: &mut [&mut Plan], what: &str) -> Result<Arena, String> {
        let size = plans.iter().map(|p| p.bytes).max().unwrap_or(0);
        let buf = self.region(size + self.opts.slack(), what, format_args!("share: no buffer of {} MiB", size >> 20))?;
        let arena = Arena { buf: Rc::new(buf), slack: self.opts.slack() };
        unsafe { self.moved(plans, &arena.buf)? };
        Ok(arena)
    }

    /// Move `plans` into an arena `share` made, which must already be large enough: a plan built later (that
    /// of another lane, one of the sequences run side by side, each with its own state) joins the others there, so its
    /// own buffer is held only until it moves.
    pub fn join(&self, arena: &Arena, plans: &mut [&mut Plan]) -> Result<(), String> {
        let need = plans.iter().map(|p| p.bytes).max().unwrap_or(0);
        if need > arena.bytes() {
            return Err(format!("join: a plan of {} MiB in an arena of {} MiB", need >> 20, arena.bytes() >> 20));
        }
        unsafe { self.moved(plans, &arena.buf) }
    }

    /// Move `plans` into a reserved Scratch: the prefill and the decode plans never run together.
    pub fn place_in(&self, s: &Scratch, plans: &mut [&mut Plan]) -> Result<(), String> {
        let need = plans.iter().map(|p| p.bytes).max().unwrap_or(0);
        if need > s.bytes() {
            return Err(format!("place_in: a plan of {} MiB in a scratch of {} MiB", need >> 20, s.bytes() >> 20));
        }
        unsafe { self.moved(plans, &s.buf) }
    }

    /// `place`, for share, join and place_in, of plans and into a region that this Backend made: another's has its own
    /// slack and checks. Where the effect checks are on, each plan's persistent tensors are first
    /// held outside every live plan region (mem.rs's `outside`), `buf` among them: the decode plans, finished before
    /// the arenas and the scratch, are held so against the region they move to. A refusal moves nothing.
    unsafe fn moved(&self, plans: &mut [&mut Plan], buf: &Rc<Region>) -> Result<(), String> {
        buf.made_by(self.id, format_args!("place"))?;
        for p in plans.iter() { p.region(self, "place")?; }
        if self.effects.is_some() {
            for p in plans.iter() { mem::outside(&p.ctx).map_err(|e| format!("place '{}': {e}", p.label))?; }
        }
        place(plans, buf, self.opts)
    }

    /// A Scratch for this recording — the worst one it will be given: planned and allocated now, not computed, so a
    /// configuration whose worst chunk does not fit fails here, at startup. The plan is the recording's (`ours` into
    /// the Backend's `held`). In shift mode the region is larger than the need by the mode's slack.
    pub fn reserve(&self, ctx: &Rec) -> Result<Scratch, String> {
        let label = corpus::take_label();
        // the recording's need for this graph, the worst, and a region of it; chunks are placed in it later
        let mut held = self.held.borrow_mut();
        let _ = self.ours(ctx, None, Fin::Reserve, &label, &mut held)?;
        let need = held.need();
        let buf = self.region(need.max(1) + self.opts.slack(), "scratch",
                              format_args!("reserve: no buffer of {} MiB", need >> 20))?;
        Ok(Scratch { buf: Rc::new(buf), slack: self.opts.slack() })
    }

    /// What `reserve` would allocate for this graph: the recording's need (`ours` into the Backend's `held`, its one
    /// record a measure, no layout). An Err for a layout finish could not check and for lives it refuses (`ours`).
    pub fn measure(&self, ctx: &Rec) -> Result<usize, String> {
        let label = corpus::take_label();
        let mut held = self.held.borrow_mut();
        let _ = self.ours(ctx, None, Fin::Measure, &label, &mut held)?;
        let need = held.need();
        corpus::measure(&label, need);
        Ok(need)
    }

    /// `compute_full_with` in a reserved Scratch. A chunk that needs more than the reservation is refused: that refusal
    /// is compute_in_into's Short, its Err here the Short's text, for a caller that splits no chunk.
    pub fn compute_in(&self, s: &Scratch, ctx: &Rec, inputs: &[(Tn, &[u8])]) -> Result<Vec<Vec<f32>>, String> {
        let mut host: Vec<Vec<f32>> = ctx.outs().iter().map(|&o| vec![0.0f32; ctx.d(o).nelements() as usize]).collect();
        let mut dst: Vec<&mut [f32]> = host.iter_mut().map(|v| v.as_mut_slice()).collect();
        self.compute_in_into(s, ctx, inputs, &mut dst)?.map_err(|short| short.to_string())?;
        Ok(host)
    }

    /// `compute_in`, the outputs read into `dst` -- one slice per output, each exactly its length -- instead of fresh
    /// Vecs: how a prefill chunk reads its last row, so that it makes no host block per chunk. The plan is the
    /// recording's (`ours` into the Backend's `held`), placed in the scratch by its Planned alone and run on its tape
    /// resolved there, the allocation log's count the walk's.
    ///
    /// A chunk the scratch is too small for is `Ok(Err(Short))`, its refusal recorded and nothing placed, fed or run:
    /// the prefill computes it in two halves. Every other refusal is the outer Err; `Ok(Ok(()))` once the outputs are
    /// in `dst`. In shift mode a chunk that fits moves every region one step along and is placed there (`toggle`,
    /// `within`); a Short moves none.
    pub fn compute_in_into(&self, s: &Scratch, ctx: &Rec, inputs: &[(Tn, &[u8])], dst: &mut [&mut [f32]])
                           -> Result<Result<(), Short>, String> {
        s.buf.made_by(self.id, format_args!("compute_in_into"))?;
        // the decode plans' tensors are in the scratch too: none is whole after a chunk
        s.buf.overwritten();
        unsafe {
            let mut laps = Laps::start(self.opts.exec_time);
            let label = corpus::take_label();
            let (t_alloc, mut base) = (Instant::now(), s.buf.base());
            let need = {
                // the recording's plan of the chunk, placed in the reserved buffer and its tape resolved at its base
                let (have, mut held) = (s.bytes(), self.held.borrow_mut());
                let _ = self.ours(ctx, Some(have), Fin::ComputeIn, &label, &mut held)?;
                let need = held.need();
                if need > have {
                    corpus::refusal(&label, need, have);
                    return Ok(Err(Short { need, have }));
                }
                laps.lap(Stage::Plan);
                // shift mode: linked one step along, which the scratch's slack holds
                let shift = self.toggle();
                within(need, shift, s.buf.size(), format_args!("compute_in_into '{label}'"))?;
                base += shift;
                held.resolve(base, None)?;
                laps.lap(Stage::Place);
                need
            };
            if self.opts.alloc_log {
                eprintln!("  scratch: {} of {} MiB for {} nodes, placed in {:.1} ms", need >> 20, s.bytes() >> 20,
                          self.held.borrow().order().len(), t_alloc.elapsed().as_secs_f64() * 1e3);
            }
            // this chunk's plan, shared across the poison's ranges, the feed, the run (exec's executor borrows it too)
            // and the read
            let held = self.held.borrow();
            let p = &*held;
            if self.opts.poison { poison(&ranges(ctx, p)?)?; }
            self.feeds(p, inputs)?;
            laps.lap(Stage::Feed);
            self.exec(ctx, &label, Some(&mut laps))?;
            self.copy_out(p, Io::Read, dst).map(Ok)
        }
    }
}

/// Move `plans` to `buf` and leave the regions they had, each freed with its last holder. Every tensor keeps its
/// offset, from `buf`'s base instead of its old region's, and every view is re-derived from its moved source, so no
/// plan's arithmetic changes. Each plan's tape follows it, resolved again at the new base.
///
/// A view made into these plans' tensors *before* this would still point into the old buffer, so each plan's readers
/// (plan_nodes' ordered plans over it: a rollback, a restore) are in `plans` too, each linked again at the new base,
/// where its producer's imports now lie, so that no relink is due at its next run.
///
/// An Err before anything moves: a producer whose readers are not all in `plans`; a reader whose producer is not; a
/// plan with nothing to move, by its own facts -- one of no bytes, or with no output; and a plan whose Planned's need
/// and shift mode's slack do not fit in `buf` (`within`). The slack and the allocation log's line are `opts`', the
/// moving Backend's switches. A resolve's Err comes after the move: every plan is in `buf` then, and one that is not
/// linked is linked at its next run, or that run has the Err.
unsafe fn place(plans: &mut [&mut Plan], buf: &Rc<Region>, opts: ExecOpts) -> Result<(), String> {
    for plan in plans.iter() {
        if let Some(r) = plan.reads() {
            if !plans.iter().any(|p| p.id == r && p.reads().is_none()) {
                return Err(format!("place: plan {:?} ('{}'), an ordered plan, moves only with the plan it reads",
                                   plan.id, plan.label));
            }
            continue;
        }
        let (k, n) = (plans.iter().filter(|p| p.reads() == Some(plan.id)).count(), plan.readers());
        if k != n {
            return Err(format!("place: plan {:?} ('{}') moves with {k} of the {n} ordered plans that read it",
                               plan.id, plan.label));
        }
        let need = plan.planned.borrow().need();
        if need == 0 || plan.ctx.outs().is_empty() {
            return Err("place: a hand-placed plan has nothing to move".into());
        }
        // its need and shift mode's slack within `buf`, where relink may link it one step along: held before anything
        // moves, so that a refusal leaves every plan where it was
        within(need, opts.slack(), buf.size(), format_args!("place '{}'", plan.label))?;
    }
    let base = buf.base();
    // no plan ran where these are now: no reader may follow, and none is read, before it did
    buf.overwritten();
    // all of them, after one's Err too: each is at home here from now on, and linked here or, after its own Err,
    // nowhere. One left linked in the region it had would have shift mode's fill written there at its next run
    let mut linked = Ok(());
    for plan in plans.iter_mut() {
        let at = match &mut plan.home {
            Home::Own(region) => { *region = Rc::clone(buf); (base, None) }
            // every producer here lands at `base`
            Home::Of { at, .. } => { *at = Rc::downgrade(buf); (0, Some(base)) }
        };
        linked = linked.and(plan.planned.get_mut().resolve(at.0, at.1));
        *plan.owned.get_mut() = None;
        *plan.dumped.get_mut() = false;
    }
    linked?;
    // the producers alone: a reader owns no bytes
    let producers = || plans.iter().filter(|p| p.reads().is_none());
    if corpus::on() {
        let moved: Vec<_> = producers().map(|p| (p.label.as_str(), p.bytes)).collect();
        corpus::moved(base, buf.size(), &moved);
    }
    if opts.alloc_log {
        eprintln!("  place: {} plans in one buffer of {} MiB (their own buffers: {} MiB)", producers().count(),
                  buf.size() >> 20, producers().map(|p| p.bytes).sum::<usize>() >> 20);
    }
    Ok(())
}

impl Plan {
    /// The plan whose tensors this one reads; None for one that owns its bytes
    fn reads(&self) -> Option<PlanId> {
        match self.home { Home::Own(_) => None, Home::Of { producer, .. } => Some(producer) }
    }

    /// How many ordered plans that read it live now, each moving with it (`place`)
    fn readers(&self) -> usize { self.readers.get().map_or(0, |r| Rc::strong_count(r) - 1) }

    /// The region its tensors are in, alive while the caller holds it. Err, for `what`, for a reader whose producer's
    /// region is gone and for a region that `be` did not make.
    fn region(&self, be: &Backend, what: &str) -> Result<Rc<Region>, String> {
        let region = match &self.home { Home::Own(r) => Some(Rc::clone(r)), Home::Of { at, .. } => at.upgrade() };
        let gone = || format!("{what} '{}': the plan it reads is gone, and its memory", self.label);
        let region = region.ok_or_else(gone)?;
        region.made_by(be.id, format_args!("{what} '{}'", self.label))?;
        Ok(region)
    }

    /// The number of f32 in output `i`.
    pub fn out_len(&self, i: usize) -> usize { self.ctx.d(self.ctx.outs()[i]).nelements() as usize }

    /// Where `t`, a tensor of this plan's Rec, lies as its node holds it: its root (itself unless it is a view), its
    /// offset in the root's bytes (ggml's view_offs) and its own Desc. With these a debug read gathers a strided view
    /// from its root read whole: the root is the Tn that Backend::read takes, which places a root of an ordered plan,
    /// an import, at its producer's base.
    pub fn root_of(&self, t: Tn) -> (Tn, usize, Desc) {
        match self.ctx.mem(t) {
            Mem::View { root, offs } => (root, offs, self.ctx.d(t)),
            _ => (t, 0, self.ctx.d(t)),
        }
    }

    /// `t`, a root this plan owns, as an ordered plan's Rec imports it (`Rec::import`), for a rollback's or a restore's
    /// read of its producer: this plan's id, ExtKey::import's key, its node's Desc, its name (`graph_name`: an unnamed
    /// root's is the one ggml's walk gives, leaf_N or node_N, by the Planned's leaf and node lists) and where it lies
    /// in this plan's bytes -- the offset its Planned placed it at. The offset holds across a move (`place` keeps every
    /// offset), its reader moving with it. Err, in order, for a node not a root it owns (a view, a persistent
    /// tensor's), which a reader would link at this plan's base, then for a root its Planned does not own and for one
    /// not live to its plan's last step (`exported`).
    pub fn export(&self, t: Tn) -> Result<Import, String> {
        let (name, p) = (self.ctx.recorded(t).name, self.planned.borrow());
        let name = graph_name(name, &p, t);
        if self.ctx.mem(t) != Mem::Owned { return Err(format!("export: {name} is not a root this plan owns")); }
        let offs = p.offsets()[exported(&p, t, name)?];
        Ok(Import { from: self.id, key: ExtKey::import(self.id, t), d: self.ctx.d(t), offs, name })
    }

    /// Where this plan's bytes begin: where its Planned was last linked (`Planned::base`), the base an ordered plan
    /// that reads it links its imports at (plan_nodes, then `taped`). None for a plan not linked and an ordered one, at
    /// which no plan links.
    fn base(&self) -> Option<usize> { self.planned.borrow().base() }

    /// Its Planned linked again at `at`, where its run needs it, before the run reads a place of it: the base of its
    /// own bytes, or 0 and the base its producer ran at for a reader's imports, where `resolve` last linked it
    /// elsewhere. Its corpus record is renewed as after a move. Each run is counted by its kind, and each relink
    /// (`RELINKS`).
    ///
    /// Linking is eager where a plan is made, moved or ordered, a reader with its producer's move, so that nothing
    /// differs unless a base moves with no move, as in shift mode. The bases are compared under a shared borrow, so
    /// that a run borrows its Planned mutably only to relink it.
    ///
    /// In shift mode a plan is linked one step along from its home where the mode moved `be`'s regions, held within its
    /// region's slack (`shifted`). The place it leaves is poisoned before resolve (`vacate`, whose Err too links
    /// nothing again). Its poison's ranges move with it and are not made again, so that a due relink allocates nothing,
    /// under the planted fault too. That fault (`Shift::On`'s `fault`) leaves a due reader relink undone, counted.
    ///
    /// Err, nothing linked again: its Planned borrowed elsewhere (a Ref held across its run), and resolve's.
    fn relink(&self, be: &Backend, at: (usize, Option<usize>)) -> Result<(), String> {
        let ((base, producer), step) = (at, be.shift.get());
        let reader = producer.is_some();
        RELINKS[reader as usize][1].fetch_add(1, Ordering::Relaxed);
        if self.planned.borrow().at() == Some(at) { return Ok(()); }
        let unit = || format!("run_into '{}': relink", self.label);
        // the planted fault: the reader left where its producer ran before
        if reader && be.opts.shift == (Shift::On { fault: true }) {
            SHIFTS[1].fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        // its text formatted on an Err alone: a due relink allocates nothing
        if !reader { shifted(step, be.opts.slack(), format_args!("run_into '{}': relink", self.label))?; }
        let mut p = self.planned.try_borrow_mut().map_err(|_| format!("{}: its Planned is borrowed", unit()))?;
        let left = p.base();
        // shift mode: where it was, poisoned before resolve, so that the fill's Err too links nothing again; a reader
        // owns nothing (no base of its own) and leaves nothing
        if let Some(left) = left.filter(|_| be.opts.shift != Shift::Off) {
            unsafe { be.vacate(left, base, p.need()) }?;
        }
        p.resolve(base, producer).map_err(|e| format!("{}: {e}", unit()))?;
        // its poison's ranges moved with it, in place: each its Planned's base plus an offset (`ranges`); none kept
        // where it was linked nowhere (a reader, or after resolve's Err)
        let mut owned = self.owned.borrow_mut();
        match (owned.as_mut(), left) {
            (Some(ranges), Some(left)) => ranges.iter_mut().for_each(|r| r.0 = base + (r.0 - left)),
            _ => *owned = None,
        }
        self.dumped.set(false);
        RELINKS[reader as usize][0].fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// The bytes of this plan's layout, its need: a region's slack is not in it. 0 for an ordered plan, which owns
    /// none.
    pub fn bytes(&self) -> usize { self.bytes }
}

/// Where `t`, a root `p` places that an ordered plan imports (`Plan::export`), lies in `p`'s owned roots: Err, naming
/// it `name`, for a root `p` does not own and for one whose life ends before `p`'s last step, after which its reader
/// runs -- a later launch of the plan may reuse its bytes, as for a root no role keeps.
fn exported(p: &Planned, t: Tn, name: impl Display) -> Result<usize, String> {
    let k = p.owned().iter().position(|&o| o == t).ok_or_else(|| format!("export: {name}: not its Planned's"))?;
    if p.lives()[k].to != (p.order().len().max(1) - 1) as u32 {
        return Err(format!("export: {name}: not live to its plan's last step, after which its reader runs"));
    }
    Ok(k)
}

/// The dumps' part of `plan`'s run: a corpus's record of its tape at its first run since it was made, moved or
/// relinked (the one the executor runs), and the launch capture's unit, open until it drops.
fn dump_run(plan: &Plan) -> Option<capture::Unit> {
    if corpus::on() && !plan.dumped.replace(true) { corpus::tape(&plan.label, plan.planned.borrow().tape()); }
    capture::unit(&plan.label)
}

/// rec.rs's `Rec` on the host, on no device: its walk, lives, layout, tape and slots over recordings made as a model's
/// builders make them (views, launches with their Lk's launch and params, in-place outputs, outputs within a source as
/// exl3_moe_down's and at a persistent tensor's address as the restore's kda_put), held to frozen digests
/// (goldens/dags.tsv) and to what is written here by hand. And this file's finalizers and backend.rs's `Backend` on a
/// CPU backend, through their seam: with no stream, a plan's memory is host memory.
#[cfg(test)]
mod tests {
    use std::array;
    use std::cell::{Cell, OnceCell, RefCell};
    use std::collections::{BTreeMap, HashSet};
    use std::ffi::{c_void, CStr};
    use std::fs::{read_link, read_to_string, remove_dir_all};
    use std::iter::once;
    use std::mem::{replace, take};
    use std::num::NonZeroU64;
    use std::os::unix::process::parent_id;
    use std::process::{self, Command};
    use std::ptr::null_mut;
    use std::rc::{Rc, Weak};
    use std::slice;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread::{sleep, Builder};
    use std::time::{Duration, Instant};


    use super::{effects, place, ranges, relinks, shifts, Arena, Fin, Home, Laps, Plan, Scratch, Short, Stage,
                Unreleased, FIN, SHIFT};
    use crate::backend::{audits, fold, Audit, Backend, BackendId, Checks, ExecOpts, Shift, HELD, STAGE};
    use crate::corpus::tests::corpus_dir;
    use crate::{corpus, registry};
    use crate::exec::{Tape, NONE};
    use crate::hip::{MEMCPY_DEVICE_TO_HOST, MEMCPY_HOST_TO_DEVICE};
    use crate::layout::{check_with, pack_into, Bufs, Layout, Life};
    use crate::ops::copy::{cast, concat_rows, cont, copy, to_f16};
    use crate::ops::LidParams;
    use crate::lk::{DstEff, Eff, Lk};
    use crate::mem::{in_table, owners, regions, Packed, Region};
    use crate::rec::{digests, golden, Desc, DevPtr, Ext, ExtKey, Fit, Id, Import, Io, Leaf, Mem, Name, Op, Out,
                              PlanId, Planned, Rec, Tn, ALIGN};
    use crate::tests::{crate_sources, engine_thread, mid_tally, non_test, tally};
    use crate::tensor::{Ty, MAX_SRC, T};

    /// xorshift64
    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }

        fn pick<T: Copy>(&mut self, from: &[T]) -> T { from[self.below(from.len())] }
    }

    /// A view op, for the Rec
    #[derive(Clone, Copy, Debug)]
    enum View {
        /// ne0, offs
        V1(i64, usize),
        /// ne, nb1, offs
        V2([i64; 2], usize, usize),
        /// ne, nb1 and nb2, offs
        V3([i64; 3], [usize; 2], usize),
        /// ne, nb1 to nb3, offs
        V4([i64; 4], [usize; 3], usize),
        /// ne and how many of its dims are named
        Reshape([i64; 4], usize),
        Permute([u8; 4]),
    }

    /// One recording in `r` with its roles, each maker one node, `ids` in their order; a persistent tensor at a made-up
    /// address, its key that address
    #[derive(Default)]
    struct Both {
        r: Rec,
        ids: Vec<Id>,
        exts: Vec<Ext>,
        inputs: Vec<Id>,
        pins: Vec<Id>,
        outs: Vec<Id>,
        outs_i32: Vec<Id>,
        sinks: Vec<Id>,
    }

    impl Both {
        /// `id` is the next node: each maker makes one
        fn add(&mut self, id: Id) -> Id {
            assert_eq!(id.index(), self.ids.len(), "a maker made no node, or two");
            self.ids.push(id);
            id
        }

        fn input(&mut self, ty: Ty, ne: &[i64], name: &str) -> Id {
            let id = self.r.input(ty, ne).and_then(|id| self.r.name(id, name)).expect("an input");
            self.inputs.push(id);
            self.add(id)
        }

        fn leaf(&mut self, ty: Ty, ne: &[i64]) -> Id {
            let id = self.r.leaf(ty, ne).expect("a leaf");
            self.add(id)
        }

        /// A persistent tensor at a made-up address, never read
        fn external(&mut self, ty: Ty, ne: &[i64], name: &str) -> Id {
            let at = 0x10_0000 * (1 + self.exts.len() as u64);
            let place = DevPtr(NonZeroU64::new(at).expect("at"));
            let e = Ext::fixture(ExtKey(at as usize), Desc::new(ty, ne), place, Name::new(name));
            let id = self.r.external(&e);
            self.exts.push(e);
            self.add(id)
        }

        /// The k-th external again: its first node, and no new one
        fn external_again(&self, k: usize) -> Id { self.r.external(&self.exts[k]) }

        /// `v` of `t`, or None where the Rec says Err: ggml would abort there
        fn view(&mut self, t: Id, v: View) -> Option<Id> {
            let r = &self.r;
            let id = match v {
                View::V1(ne0, offs) => r.view_1d(t, ne0, offs),
                View::V2([a, b], nb1, offs) => r.view_2d(t, a, b, nb1, offs),
                View::V3(ne, [nb1, nb2], offs) => r.view_3d(t, ne, nb1, nb2, offs),
                View::V4(ne, nb, offs) => r.view_4d(t, ne, nb, offs),
                View::Reshape(ne, dims) => r.reshape(t, &ne[..dims]),
                View::Permute(axes) => r.permute(t, axes),
            }.ok()?;
            Some(self.add(id))
        }

        /// A launch with `lk`'s launch and params, its memory by `out`: in place, within a source as exl3_moe_down's,
        /// at a persistent tensor's address as the restore's
        #[allow(clippy::too_many_arguments)]
        fn launch(&mut self, lk: Lk, ty: Ty, ne: &[i64], src: &[(Id, Eff)], out: Out, dst: DstEff, name: &str) -> Id {
            let id = self.r.made(lk, ty, ne, src, out, dst, name).expect("a launch");
            self.add(id)
        }

        fn pin(&mut self, t: Id) {
            self.r.pin(t);
            self.pins.push(t);
        }

        fn out(&mut self, t: Id) {
            self.r.out(t);
            self.outs.push(t);
        }

        fn out_i32(&mut self, t: Id) {
            self.r.out_i32(t);
            self.outs_i32.push(t);
        }

        fn sink(&mut self, t: Id) {
            self.r.sink(t);
            self.sinks.push(t);
        }
    }

    /// The types a DAG's tensors take
    const TYS: [Ty; 5] = [Ty::F32, Ty::F32, Ty::F16, Ty::I32, Ty::Q8_0];

    /// A shape of 1 to 4 dims, mostly small, now and then a 0 (an empty tensor); Q8_0's ne0 whole blocks or not, a
    /// multiple of 512 or not (the HIP buffer type pads those)
    fn shape(r: &mut Rng, ty: Ty) -> Vec<i64> {
        let dims = 1 + r.below(4);
        let mut ne: Vec<i64> =
            (0..dims).map(|_| if r.below(16) == 0 { 0 } else { r.pick(&[1, 1, 2, 3, 4, 8]) }).collect();
        if ty == Ty::Q8_0 {
            ne[0] = r.pick(&[32, 64, 96, 512, 1024, 33, 544, 0]);
        }
        ne
    }

    /// Up to `n` and down to 0
    fn part(r: &mut Rng, n: i64) -> i64 { r.below(n.max(0) as usize + 1) as i64 }

    /// A view of `d` that mostly fits: a part of its dims at its strides, now and then at an offset; a reshape to its
    /// count over 1 to 4 dims; a permutation
    fn random_view(r: &mut Rng, d: &Desc) -> View {
        let size = d.ty.block().0;
        match r.below(6) {
            0 => View::V1(part(r, d.ne[0]), size * r.below(3)),
            1 => View::V2([d.ne[0], part(r, d.ne[1])], d.nb[1], d.nb[1] * r.below(2)),
            2 => View::V3([d.ne[0], d.ne[1], part(r, d.ne[2])], [d.nb[1], d.nb[2]], 0),
            3 => View::V4([d.ne[0], d.ne[1], d.ne[2], part(r, d.ne[3])], [d.nb[1], d.nb[2], d.nb[3]], 0),
            4 => {
                let dims = 1 + r.below(4);
                let mut ne = [1; 4];
                ne[dims - 1] = d.ne.iter().product();
                View::Reshape(ne, dims)
            }
            _ => {
                let mut axes = [0u8, 1, 2, 3];
                for i in (1..4).rev() {
                    axes.swap(i, r.below(i + 1));
                }
                View::Permute(axes)
            }
        }
    }

    /// One of the `have` nodes so far, half the time one of the last four (so that chains grow deep)
    fn any(r: &mut Rng, have: usize) -> usize {
        if r.below(2) == 0 { have - 1 - r.below(have.min(4)) } else { r.below(have) }
    }

    /// The launch kinds the DAGs' launches take, with their params
    const LKS: [Lk; 5] = [
        Lk::Copy, Lk::RmsNorm { eps: 1e-6 }, Lk::KdaScan { entries: 3, layer: 7, variant: 0 },
        Lk::DenseGemmRb { nn: true, f32acc: false },
        Lk::Lid(LidParams { k: 16, splits: 2, layer: 9, decode: false, p_slot: 4096 }),
    ];

    /// What a launch may do to a source, and to one its output is in or on
    const EFFS: [Eff; 7] = [Eff::In, Eff::Out, Eff::OutPart, Eff::InOut, Eff::Scratch, Eff::Restoring, Eff::Order];
    const WRITTEN: [Eff; 3] = [Eff::Out, Eff::OutPart, Eff::InOut];

    /// Up to three of the `have` nodes as a launch's sources, each with an effect
    fn sources(r: &mut Rng, tw: &Both, have: usize) -> Vec<(Id, Eff)> {
        (0..1 + r.below(3)).map(|_| (tw.ids[any(r, have)], r.pick(&EFFS))).collect()
    }

    /// What the random DAGs reached, read off the Rec
    #[derive(Default)]
    struct Seen {
        tensors: usize,
        nodes: usize,
        leaves: usize,
        owned: usize,
        views: usize,
        /// views the Rec refused
        refused: usize,
        views_of_ext: usize,
        views_of_views: usize,
        views_of_leaves: usize,
        /// scratch leaves whose life begins after the first node
        late_leaves: usize,
        aliases: usize,
        aliases_on_ext: usize,
        /// launches within a source walked, within an external's
        withins: usize,
        withins_on_ext: usize,
        /// launches into an external walked, of them sharing the external with another walked
        intos: usize,
        intos_shared: usize,
        again: usize,
        empty: usize,
        padded: usize,
        shared_leaves: usize,
        repeated: usize,
        unreached: usize,
        leaves_flagged: usize,
        outs_pinned: usize,
        fits: usize,
        unread: usize,
        /// Errs for an unnamed input the walk reached, which it names
        renamed: usize,
        short: usize,
        /// DAGs finish refuses for a launch past its root's life: one on a view past its root's bytes
        lives: usize,
    }

    /// One random DAG, recorded in a Rec and planned, then planned again under a limit around its need: what it
    /// reached, read off the Rec, into `seen`, and its golden line, returned: its recording's and its plan's digests
    /// (`digests`), the plan's with both outcomes, finish's and under the limit -- the Short where it needs more, and
    /// the lives check's Err where a launch lies past its root's life (a view past its root's bytes, which ggml's bound
    /// lets pass), before the unread input's Err and the Short, the plan whole as there. In-place and within outputs
    /// are drawn within their bytes: an output lies past its root's life only over a source, a view, past its own. The
    /// golden lines hold the order of the generator's draws too: another draw makes other DAGs
    fn random_dag(r: &mut Rng, seen: &mut Seen, dag: usize) -> String {
        let ops = 1 + r.below(40);
        let mut tw = Both::default();
        let (mut withins, mut intos) = (Vec::new(), Vec::new());
        for _ in 0..ops {
            let have = tw.ids.len();
            let ty = r.pick(&TYS);
            match r.below(24) {
                0..=1 => {
                    let name = if r.below(3) == 0 { String::new() } else { format!("in{have}") };
                    tw.input(ty, &shape(r, ty), &name);
                }
                2..=3 => {
                    tw.leaf(ty, &shape(r, ty));
                }
                4 => {
                    tw.external(ty, &shape(r, ty), &format!("w{have}"));
                }
                5 if !tw.exts.is_empty() => {
                    tw.external_again(r.below(tw.exts.len()));
                    seen.again += 1;
                }
                6..=9 if have > 0 => {
                    let t = tw.ids[any(r, have)];
                    let v = random_view(r, &tw.r.d(t));
                    match tw.view(t, v) {
                        Some(_) => seen.views += 1,
                        None => seen.refused += 1,
                    }
                }
                10..=11 if have > 0 => {
                    // in place on src k: copy's and set_rows' type and shape, now and then another shape within src k's
                    // bytes at its strides (finish's lives check holds an output to its root's life)
                    let mut src = sources(r, &tw, have);
                    let k = r.below(src.len());
                    src[k].1 = r.pick(&WRITTEN);
                    let d = tw.r.d(src[k].0);
                    let ne = if r.below(4) == 0 { shape(r, d.ty) } else { d.ne.to_vec() };
                    let fits = (Desc { nb: d.nb, ..Desc::new(d.ty, &ne) }).nbytes() <= d.nbytes();
                    let ne = if fits { ne } else { d.ne.to_vec() };
                    tw.launch(r.pick(&LKS), d.ty, &ne, &src, Out::Alias(k as u8), r.pick(&[DstEff::Full, DstEff::Part]),
                              &format!("alias{have}"));
                }
                12..=13 if have > 0 => {
                    // within src k, a root (an owned one or a persistent tensor's): exl3_moe_down's, in gu, within its
                    // bytes as there (finish's lives check holds that), else in the root's own type and shape
                    let roots: Vec<Id> =
                        tw.ids.iter().copied().filter(|&t| !matches!(tw.r.mem(t), Mem::View { .. })).collect();
                    let mut src = sources(r, &tw, have);
                    let k = r.below(src.len());
                    let root = r.pick(&roots);
                    src[k] = (root, r.pick(&WRITTEN));
                    let (lk, ne, d) = (r.pick(&LKS), shape(r, ty), tw.r.d(root));
                    let fits = Desc::new(ty, &ne).nbytes() <= d.nbytes();
                    let (ty, ne) = if fits { (ty, ne) } else { (d.ty, d.ne.to_vec()) };
                    let id = tw.launch(lk, ty, &ne, &src, Out::Within(k as u8), DstEff::Full, &format!("within{have}"));
                    withins.push(id);
                }
                14..=15 if !tw.exts.is_empty() => {
                    // into a persistent tensor, as the restore's kda_put: a node of its own each time
                    let e = tw.exts[r.below(tw.exts.len())].clone();
                    let src = if have == 0 { Vec::new() } else { sources(r, &tw, have) };
                    let id = tw.launch(r.pick(&LKS), ty, &shape(r, ty), &src, Out::Into(&e), DstEff::Unwritten,
                                       &format!("into{have}"));
                    intos.push((id, e.key));
                }
                _ => {
                    let n = if have == 0 { 0 } else { r.pick(&[0, 1, 1, 2, 2, 3, 4, MAX_SRC]) };
                    let src: Vec<(Id, Eff)> = (0..n).map(|_| (tw.ids[any(r, have)], r.pick(&EFFS))).collect();
                    // every fourth unnamed, which ggml's walk names node_N
                    let name = if have % 4 == 3 { String::new() } else { format!("n{have}") };
                    tw.launch(r.pick(&LKS), ty, &shape(r, ty), &src, Out::New, r.pick(&[DstEff::Full, DstEff::Part]),
                              &name);
                }
            }
        }
        let have = tw.ids.len();
        for _ in 0..r.below(3) {
            tw.pin(tw.ids[r.below(have)]);
        }
        for _ in 0..1 + r.below(3) {
            tw.out(tw.ids[any(r, have)]);
        }
        for _ in 0..r.below(2) {
            tw.out_i32(tw.ids[any(r, have)]);
        }
        for _ in 0..r.below(3) {
            tw.sink(tw.ids[r.below(have)]);
        }

        let mut p = Planned::default();
        let fit = tw.r.finish(None, &mut p);
        let what = format!("dag {dag}");
        let need = p.need();
        let limit = r.pick(&[need, need.saturating_sub(1), 0, need + ALIGN, usize::MAX]);
        let mut q = Planned::default();
        let again = tw.r.finish(Some(limit), &mut q);
        assert_ne!(q.id, p.id, "{what}: a new plan");
        assert_eq!((q.order(), q.leaves(), q.owned(), q.lives(), q.offsets()),
                   (p.order(), p.leaves(), p.owned(), p.lives(), p.offsets()), "{what}: planned again");
        assert_eq!((p.outs(), p.outs_i32(), p.inputs(), p.reads()),
                   (&tw.outs[..], &tw.outs_i32[..], &tw.inputs[..], None), "{what}: the roles");

        // what this DAG reached, read off the Rec
        let (list, leaves) = (p.order(), p.leaves());
        let node = |t: Id| tw.r.recorded(t);
        let root = |t: Id| match tw.r.mem(t) { Mem::View { root, .. } => root, _ => t };
        // a life begins at the first node that touches its root, and an input's before the run
        for (&t, life) in p.owned().iter().zip(p.lives()) {
            let touches = |&n: &Id| once(n).chain(node(n).src.into_iter().flatten()).any(|s| root(s) == t);
            let first = list.iter().position(touches).expect("a node that touches it") as u32;
            let input = node(t).op == Op::Leaf(Leaf::Input);
            assert_eq!(life.from, if input { 0 } else { first }, "{what}: node {} lives from there", t.index());
            seen.late_leaves += (leaves.contains(&t) && life.from > 0) as usize;
        }
        let made = |t: Id| matches!(tw.r.mem(root(t)), Mem::External(_));
        let (viewing, leaf) = (|t: Id| matches!(node(t).op, Op::View(_)), |t: Id| matches!(node(t).op, Op::Leaf(_)));
        seen.tensors += tw.ids.len();
        seen.nodes += list.len();
        seen.leaves += leaves.len();
        seen.owned += p.owned().len();
        seen.unreached += (have - list.len() - leaves.len() > 0) as usize;
        seen.views_of_ext += list.iter().filter(|&&t| viewing(t) && made(t)).count();
        seen.views_of_views += list.iter().filter(|&&t| viewing(t) && node(t).src[0].is_some_and(viewing)).count();
        seen.views_of_leaves += list.iter().filter(|&&t| viewing(t) && node(t).src[0].is_some_and(leaf)).count();
        let in_place = |t: &&Id| matches!(node(**t).op, Op::Launch(_)) && root(**t) != **t;
        let aliases = list.iter().filter(in_place).filter(|t| !withins.contains(t));
        seen.aliases += aliases.clone().count();
        seen.aliases_on_ext += aliases.filter(|&&t| made(t)).count();
        let withins = list.iter().filter(in_place).filter(|t| withins.contains(t));
        seen.withins += withins.clone().count();
        seen.withins_on_ext += withins.filter(|&&t| made(t)).count();
        // an Into is a node of its own, walked once, never owned: two into one persistent tensor are two
        let walked = |t: Id| p.order().iter().filter(|&&n| n == t).count();
        for &(t, _) in &intos {
            assert!(walked(t) <= 1 && !p.owned().contains(&t), "{what}: into node {}", t.index());
        }
        seen.intos += intos.iter().filter(|&&(t, _)| walked(t) == 1).count();
        seen.intos_shared += intos.iter()
            .filter(|&&(t, key)| walked(t) == 1 && intos.iter().any(|&(u, k)| u != t && k == key && walked(u) == 1))
            .count();
        seen.empty += list.iter().filter(|&&t| tw.r.d(t).ne.contains(&0)).count();
        seen.padded += p.owned().iter().filter(|&&t| tw.r.d(t).ty == Ty::Q8_0 && tw.r.d(t).ne[0] % 512 != 0).count();
        let shared = |f: Id| list.iter().filter(|&&t| node(t).src.contains(&Some(f))).count() > 1;
        seen.shared_leaves += leaves.iter().filter(|&&f| shared(f)).count();
        seen.repeated += list.iter().filter(|&&t| {
            let src: Vec<_> = node(t).src.into_iter().flatten().collect();
            src.iter().collect::<HashSet<_>>().len() < src.len()
        }).count();
        seen.leaves_flagged += [&tw.outs[..], &tw.outs_i32, &tw.sinks].concat().iter().filter(|&&t| leaf(t)).count();
        let mut reach = HashSet::new();
        let mut todo = tw.pins.clone();
        while let Some(t) = todo.pop() {
            if reach.insert(t) {
                todo.extend((0..MAX_SRC).filter_map(|k| tw.r.src(t, k)));
            }
        }
        seen.outs_pinned += tw.outs.iter().filter(|t| reach.contains(t)).count();
        seen.fits += (fit == Ok(Fit::Fits)) as usize;
        seen.short += matches!(again, Ok(Fit::Short { .. })) as usize;
        // finish's refusals: its lives check's, and an input no launch reads (leaf_N if unnamed)
        let refused = |at: &str| fit.as_ref().err().and_then(|e| e.strip_prefix(at));
        seen.lives += refused("lives: ").is_some() as usize;
        seen.unread += refused("plan: input ").is_some() as usize;
        seen.renamed += refused("plan: input ").is_some_and(|e| e.starts_with("leaf_")) as usize;
        // the DAG's golden line: its recording's digest and its plan's, a plan of its own, with both outcomes
        let mut b = Planned::default();
        let _ = tw.r.finish(None, &mut b);
        let line = digests(&tw.r, &format!("{fit:?} {again:?}"), &mut b, 0x7000_0000, None);
        format!("{what}\t{}", line.unwrap_or_else(|e| panic!("{what}: {e}")))
    }

    /// Thousands of random DAGs (`random_dag`): inputs, scratch leaves shared by launches, externals (also interned
    /// again), views, reshapes and permutes of nodes, of leaves, of externals and of views, launches over 0 to 10
    /// sources (some repeated) with their kinds' params and declared effects, in-place launches on nodes, views and
    /// externals, launches within a root (owned or external) and into an external (two into one among them), empty
    /// tensors, Q8_0 the HIP buffer type pads, pins, outputs reached from pins, i32 outputs, sinks, leaves among the
    /// outputs and sinks, nodes no role reaches, and unnamed inputs, those finish's lives check refuses among them (a
    /// launch on a view past its root, counted apart from the views the Rec refuses). Each DAG's line is held to its
    /// line in goldens/dags.tsv (`golden`), a file whose lines were proved against ggml's own plans of the same DAGs
    /// when it was made. Since then a scratch leaf lives from the first node that touches it and not from the first of
    /// all: in 1,530 of the plans some lives begin later, in 1,016 of these tensors have other places, and nothing else
    /// changed. The test has a floor on each thing reached, finish's refusals (lives and unread inputs) among them
    #[test]
    fn rec_walks_and_lives_as_frozen() {
        const DAGS: usize = 4000;
        let mut r = Rng(0x2545_f491_4f6c_dd1d);
        let mut seen = Seen::default();
        let t0 = Instant::now();
        let lines: Vec<String> = (0..DAGS).map(|dag| random_dag(&mut r, &mut seen, dag)).collect();
        let s = &seen;
        eprintln!("rec dags: {DAGS} in {:.0} ms, {} tensors, {} nodes, {} leaves, {} owned roots; {} views made ({} \
                   refused; walked: {} of leaves, {} of externals, {} of views), {} in place ({} on externals), {} \
                   within a source ({} within externals), {} into externals ({} sharing one), {} externals again, {} \
                   empty nodes, {} padded Q8_0 roots, {} shared leaves, {} nodes with a source repeated, {} DAGs with \
                   nodes unreached, {} leaves among the outputs and sinks, {} outputs reached from a pin; {} fit, {} \
                   with an input unread (Err; {} named by the walk), {} short, {} refused by the lives check (a launch \
                   on a view past its root)",
                  t0.elapsed().as_secs_f64() * 1e3, s.tensors, s.nodes, s.leaves, s.owned, s.views, s.refused,
                  s.views_of_leaves, s.views_of_ext, s.views_of_views, s.aliases, s.aliases_on_ext, s.withins,
                  s.withins_on_ext, s.intos, s.intos_shared, s.again, s.empty, s.padded, s.shared_leaves, s.repeated,
                  s.unreached, s.leaves_flagged, s.outs_pinned, s.fits, s.unread, s.renamed, s.short, s.lives);
        for (what, n) in [("views", s.views), ("refused views", s.refused), ("views of leaves", s.views_of_leaves),
                          ("scratch that begins later", s.late_leaves),
                          ("views of externals", s.views_of_ext), ("views of views", s.views_of_views),
                          ("in-place launches", s.aliases), ("in place on externals", s.aliases_on_ext),
                          ("launches within a source", s.withins), ("within externals", s.withins_on_ext),
                          ("launches into externals", s.intos), ("intos sharing an external", s.intos_shared),
                          ("externals again", s.again), ("empty nodes", s.empty), ("padded Q8_0 roots", s.padded),
                          ("shared leaves", s.shared_leaves), ("repeated sources", s.repeated),
                          ("DAGs with nodes unreached", s.unreached), ("flagged leaves", s.leaves_flagged),
                          ("outputs reached from pins", s.outs_pinned), ("fits", s.fits), ("unread inputs", s.unread),
                          ("inputs named by the walk", s.renamed), ("shorts", s.short), ("lives refusals", s.lives)] {
            assert!(n >= 50, "{what}: {n}");
        }
        let frozen = include_str!("../goldens/dags.tsv");
        let new = concat!(env!("CARGO_MANIFEST_DIR"), "/target/goldens-new");
        golden(new, "dags.tsv", frozen, &lines).unwrap_or_else(|e| panic!("{e}"));
    }

    /// The depth of `rec_walks_a_deep_chain`'s chain, in launches
    const DEPTH: usize = 12_000;

    /// Length of the decode-sized chain used to test layout and buffer reuse
    const ENGINE: usize = 3_400;

    /// The persistent tensors a chain's launches read, about as many as a decode plan's weights and caches
    const WEIGHTS: usize = 3_000;

    /// A chain `depth` launches long, recorded: launch k reads launch k - 1 (after every fifth, through a reshape of
    /// it), a shared leaf and weight k % WEIGHTS, a persistent tensor interned again from launch WEIGHTS on; the last
    /// of them is the output, and a copy of it in place into another persistent tensor the sink
    fn rec_chain(r: &Rec, depth: usize) {
        let ext = |key: usize, ty: Ty, ne: &[i64], name: &str| {
            let at = DevPtr(NonZeroU64::new(0x1000 * key as u64).expect("an address"));
            Ext::fixture(ExtKey(key), Desc::new(ty, ne), at, Name::new(name))
        };
        let x = r.input(Ty::F32, &[64]).and_then(|x| r.name(x, "x")).expect("x");
        let w = r.leaf(Ty::F32, &[64]).expect("w");
        let kv = r.external(&ext(1, Ty::F32, &[64], "kv"));
        let mut prev = x;
        for k in 0..depth {
            let weight = r.external(&ext(2 + k % WEIGHTS, Ty::F16, &[64, 64], "weight"));
            let t = r.made(Lk::Copy, Ty::F32, &[64], &[(prev, Eff::In), (w, Eff::Scratch), (weight, Eff::In)], Out::New,
                           DstEff::Full, "link").expect("a link");
            prev = if k % 5 == 4 { r.reshape(t, &[8, 8]).expect("a reshape") } else { t };
        }
        let put = r.made(Lk::Copy, Ty::F32, &[64], &[(prev, Eff::In), (kv, Eff::Out)], Out::Alias(1), DstEff::Full,
                         "put").expect("the put");
        r.out(prev);
        r.sink(put);
    }

    /// A tape refilled in place, as a prefill chunk's is in the Backend's `held`: a chain finished into a Planned that
    /// held a longer one, then a shorter, then a longer again, holds its own steps and relocations and no other --
    /// those a fresh Planned's finish makes, a step and two relocations a copy -- resolved and patched alike; and once
    /// warm, finish with its lowering allocates what the layout's own calls do, and resolve with its patch nothing
    #[test]
    fn a_refilled_tape_holds_its_own_steps() {
        Builder::new().spawn(|| {
            engine_thread();
            let (r, mut held) = (Rec::new(), Planned::default());
            let lines = |p: &Planned| (0..p.tape().ops.len()).map(|i| p.tape().step_lines(i)).collect::<Vec<_>>();
            for depth in [ENGINE, 40, ENGINE / 2, ENGINE] {
                r.clear();
                rec_chain(&r, depth);
                let mut fresh = Planned::default();
                for p in [&mut held, &mut fresh] {
                    assert_eq!(r.finish(None, p), Ok(Fit::Fits));
                    assert_eq!(p.tape().lowered(), (depth + 1, 2 * (depth + 1)), "a step and two relocations a copy");
                    p.resolve(0x7000_0000, None).expect("resolved");
                }
                assert!(lines(&held) == lines(&fresh), "{depth} links: the refilled tape's steps, not a fresh one's");
            }
            r.clear();
            rec_chain(&r, ENGINE);
            let from = (tally(), mid_tally());
            let fit = r.finish(None, &mut held);
            let finish = since(from);
            let from = (tally(), mid_tally());
            let resolved = held.resolve(0x7100_0000, None);
            let warm = (fit, finish, resolved, since(from));
            assert_eq!(warm, (Ok(Fit::Fits), layout_calls(held.lives()), Ok(()), (0, 0)),
                       "a warm finish allocated besides the layout's own calls, or its resolve allocated");
        }).expect("a thread").join().expect("the refills");
    }

    /// A plan's lists as indices: the node list, the leaf list, the roots owned, and their lives
    type Lists = (Vec<usize>, Vec<usize>, Vec<usize>, Vec<Life>);

    /// The engine thread's allocations, and those of 64 KiB or more, since `from`
    fn since(from: (u64, u64)) -> (u64, u64) { (tally() - from.0, mid_tally() - from.1) }

    /// The allocations of the layout's own calls on `lives`, pack_into then check_with, the second time in their memory
    fn layout_calls(lives: &[Life]) -> (u64, u64) {
        let (mut lay, mut bufs) = (Layout::default(), Bufs::default());
        let mut lay_out = || {
            let from = (tally(), mid_tally());
            pack_into(lives, &mut lay, &mut bufs);
            check_with(lives, &lay, &mut bufs).expect("the layout");
            since(from)
        };
        lay_out();
        lay_out()
    }

    /// `rec_chain`'s lists in closed form: launch k at step k + k / 5 (a reshape after every fifth), its node 3 + k +
    /// min(k + 1, WEIGHTS) + k / 5 (x, w and kv first, a weight before each of the first WEIGHTS launches, a reshape
    /// after its launch); the node list every launch and reshape in their order, then the put; the leaves x, w, the
    /// weights, kv; the roots owned launch 0, x, w, then launches 1 on, a row each, launch k live from its step to
    /// launch k + 1's, the last to the put's (the output), x at step 0 alone, w to the last launch's
    fn chain_lists(depth: usize) -> Lists {
        let (step, node) = (|k: usize| k + k / 5, |k: usize| 3 + k + (k + 1).min(WEIGHTS) + k / 5);
        let mut order = Vec::new();
        for k in 0..depth {
            order.extend([node(k)].into_iter().chain((k % 5 == 4).then_some(node(k) + 1)));
        }
        order.push(order[order.len() - 1] + 1);
        let leaves = [0, 1].into_iter().chain((0..WEIGHTS.min(depth)).map(|k| 3 + 2 * k + k / 5)).chain([2]).collect();
        let (size, put) = (Desc::new(Ty::F32, &[64]).nbytes().next_multiple_of(ALIGN), order.len() - 1);
        let life = |from: usize, to: usize| Life { size, from: from as u32, to: to as u32 };
        let mut lives = vec![life(0, step(1)), life(0, 0), life(0, step(depth - 1))];
        lives.extend((1..depth).map(|k| life(step(k), if k + 1 < depth { step(k + 1) } else { put })));
        let owned = [node(0), 0, 1].into_iter().chain((1..depth).map(node)).collect();
        (order, leaves, owned, lives)
    }

    /// A chain deeper than a recursive walk would take on a thread's stack -- 12,000 launches and 2,400 reshapes, one
    /// after another, over 3,000 persistent tensors -- through finish on a thread of 256 KiB of stack. Its node list,
    /// leaf list, roots and lives are their closed form (`chain_lists`). finish's time, cold, is printed.
    ///
    /// Then the rule that a warm finish makes no host block of its own, by lib.rs's counting allocator: in the
    /// warmed-up Rec and Planned, a chain of a decode plan's length over as many persistent tensors, recorded into the
    /// cleared Rec, allocates nothing, and finished, its tape with every launch and every tensor once, allocates only
    /// what layout.rs's own calls on its lives do (the check's tree), none of it 64 KiB or more, where the first finish
    /// made several. The deep chain finished warm again is held to the same: no block of 64 KiB, its sorts being
    /// unstable.
    #[test]
    fn rec_walks_a_deep_chain() {
        let ours = Builder::new().stack_size(256 << 10).spawn(|| {
            engine_thread();
            let (r, mut p) = (Rec::new(), Planned::default());
            rec_chain(&r, DEPTH);
            let from = (tally(), mid_tally());
            let t0 = Instant::now();
            let fit = r.finish(None, &mut p);
            let (cold_ms, cold) = (t0.elapsed(), since(from));
            assert_eq!(fit, Ok(Fit::Fits));
            let idx = |ids: &[Id]| ids.iter().map(|t| t.index()).collect::<Vec<_>>();
            let lists: Lists = (idx(p.order()), idx(p.leaves()), idx(p.owned()), p.lives().to_vec());
            let from = (tally(), mid_tally());
            r.clear();
            rec_chain(&r, ENGINE);
            let record = since(from);
            let from = (tally(), mid_tally());
            let t0 = Instant::now();
            let fit = r.finish(None, &mut p);
            let (engine_ms, engine) = (t0.elapsed(), since(from));
            // the tape: each link and the put, over every tensor once -- the links, their reshapes, the weights, x, w,
            // kv and the put
            let tape = (p.tape().ops.len(), p.tape().tensors.len());
            assert_eq!((fit, p.order().len(), tape),
                       (Ok(Fit::Fits), ENGINE + ENGINE / 5 + 1, (ENGINE + 1, ENGINE + ENGINE / 5 + WEIGHTS + 4)));
            let layout = layout_calls(p.lives());
            let from = (tally(), mid_tally());
            r.clear();
            rec_chain(&r, DEPTH);
            let t0 = Instant::now();
            let fit = r.finish(None, &mut p);
            let (deep_ms, deep) = (t0.elapsed(), since(from));
            assert_eq!((fit, p.tape().ops.len()), (Ok(Fit::Fits), DEPTH + 1));
            (lists, [cold_ms, engine_ms, deep_ms], [cold, record, engine, layout, deep])
        }).expect("a thread").join().expect("the Rec's side");
        let (lists, [cold_ms, engine_ms, deep_ms], [cold, record, engine, layout, deep]) = ours;
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        eprintln!("rec chain: {} nodes, {} leaves, {} roots; cold, finish {:.2} ms ({} allocations, {} of 64 KiB or \
                   more); warm, {ENGINE} launches over {WEIGHTS} persistent tensors recorded ({} allocations, {} of 64 \
                   KiB or more) and finished {:.2} ms ({} allocations, {} of 64 KiB or more; the layout's own calls \
                   {}, {}), {DEPTH} launches recorded and finished {:.2} ms ({} allocations, {} of 64 KiB or more)",
                  lists.0.len(), lists.1.len(), lists.2.len(), ms(cold_ms), cold.0, cold.1, record.0, record.1,
                  ms(engine_ms), engine.0, engine.1, layout.0, layout.1, ms(deep_ms), deep.0, deep.1);
        assert_eq!((lists.0.len(), lists.1.len()), (DEPTH + DEPTH / 5 + 1, WEIGHTS + 3), "the lists' lengths");
        assert!(lists == chain_lists(DEPTH), "the chain's plan differs from its closed form");
        assert!(cold.1 > 0, "the first finish made no block of 64 KiB: the count sees nothing");
        assert_eq!(record, (0, 0), "a warmed-up Rec allocated recording a decode plan's chain again");
        assert_eq!(engine, layout, "a warmed-up finish allocated besides the layout's own calls");
        assert_eq!(engine.1, 0, "a warmed-up finish of a decode plan's size made a block of 64 KiB or more");
        assert_eq!(deep.1, 0, "a warmed-up Rec and Planned made a block of 64 KiB or more for the deep chain");
    }

    /// `rec_chain` through the Rec's public makers, unnamed: its input, a scratch leaf and `kv`'s node (`persistent`),
    /// launch k reading launch k - 1 (after every fifth, through a reshape of it), the leaf and `ws[k % ws.len()]`'s
    /// node, persistent's again from the second round on; the first launch pinned, a copy of the last in place into a
    /// view of kv, a sink. Each node's Id into `made`, a persistent tensor's again each time it is asked for.
    fn persistent_chain(r: &Rec, kv: &Ext, ws: &[Ext], depth: usize, made: &mut Vec<Tn>) {
        let x = r.input(Ty::F32, &[64]).expect("x");
        let w = r.leaf(Ty::F32, &[64]).expect("w");
        let kv = persistent(r, kv).expect("kv");
        made.extend([x, w, kv]);
        let mut prev = x;
        for k in 0..depth {
            let weight = persistent(r, &ws[k % ws.len()]).expect("a weight");
            let src = [(prev, Eff::In), (w, Eff::Scratch), (weight, Eff::In)];
            let t = r.made(Lk::Copy, Ty::F32, &[64], &src, Out::New, DstEff::Full, "").expect("a link");
            if k == 0 {
                r.pin(t);
            }
            made.extend([weight, t]);
            prev = t;
            if k % 5 == 4 {
                prev = r.reshape(t, &[8, 8]).expect("a reshape");
                made.push(prev);
            }
        }
        let row = r.view_1d(kv, 64, 0).expect("kv's row");
        // of the row's type: a copy the kernel takes, so that the chain lowers whole, no launch refused
        let put = r.made(Lk::Copy, r.d(row).ty, &[64], &[(prev, Eff::In), (row, Eff::Out)], Out::Alias(1), DstEff::Full,
                         "").expect("the put");
        r.sink(put);
        made.extend([row, put]);
    }

    /// The rule that a warm Rec records without allocating, by lib.rs's counting allocator: a Rec warmed up on
    /// `persistent_chain`'s unnamed chain of a decode plan's length over as many persistent tensors -- ENGINE launches
    /// and ENGINE / 5 reshapes over WEIGHTS + 1 externals -- then cleared and recorded again, makes no allocation at
    /// all, of any size; and its readers, d with its count and src at every slot, over every node it returned, allocate
    /// nothing either, summed to the chain's closed form. Finished into a Planned that a finish before the clear warmed
    /// up, its tape made too, it allocates only what the layout's own calls do, none of 64 KiB or more; the tape's
    /// launches are unnamed, and named as ggml's walk names an unnamed node, node_<place in the node list>, the
    /// reshapes and kv's row counted. Once release_finish has freed finish's working memory, a finish allocates what a
    /// fresh Rec's first finish into the warm Planned does, and plans the same.
    #[test]
    fn rec_records_warm_without_allocating() {
        Builder::new().spawn(|| {
            engine_thread();
            let new = |ne: &[i64], at: usize| ext(Ty::F16, ne, 0x1000 * at);
            let kv = new(&[64], 1);
            let ws: Vec<Ext> = (0..WEIGHTS).map(|k| new(&[64, 64], 2 + k)).collect();
            let r = Rec::new();
            let mut made = Vec::new();
            let from = (tally(), mid_tally());
            persistent_chain(&r, &kv, &ws, ENGINE, &mut made);
            assert!(since(from).0 > 0, "the first recording allocated nothing: the count sees nothing");
            let mut p = Planned::default();
            assert_eq!(r.finish(None, &mut p), Ok(Fit::Fits));
            made.clear();
            let from = (tally(), mid_tally());
            r.clear();
            persistent_chain(&r, &kv, &ws, ENGINE, &mut made);
            assert_eq!(since(from), (0, 0), "a warm Rec allocated recording the chain again");
            let (mut elements, mut sources) = (0, 0);
            let from = (tally(), mid_tally());
            for &t in &made {
                elements += r.d(t).nelements();
                sources += (0..MAX_SRC).filter_map(|k| r.src(t, k)).count();
            }
            assert_eq!(since(from), (0, 0), "d and src over {} nodes allocated", made.len());
            // x, the leaf, kv, then per link its weight, the link and each fifth's reshape; kv's row and the put
            let links = ENGINE as i64;
            let closed = (64 * 3 + links * (64 * 64 + 64) + links / 5 * 64 + 64 * 2, 3 * ENGINE + ENGINE / 5 + 1 + 2);
            assert_eq!((elements, sources), closed, "the readers' sums against the chain's closed form");
            let from = (tally(), mid_tally());
            let fit = r.finish(None, &mut p);
            let finish = since(from);
            assert_eq!((fit, finish), (Ok(Fit::Fits), layout_calls(p.lives())),
                       "a warm finish allocated besides the layout's own calls");
            assert_eq!(finish.1, 0, "a warm finish made a block of 64 KiB or more");
            assert_eq!((p.tape().ops.len(), p.tape().names.len()), (ENGINE + 1, ENGINE + 1), "each link and the put");
            let name = |n: &[u8; 32]| CStr::from_bytes_until_nul(n).expect("a name").to_bytes().to_vec();
            let walk = (0..ENGINE).map(|k| k + k / 5).chain([ENGINE + ENGINE / 5 + 1]);
            assert_eq!(p.tape().names.iter().map(name).collect::<Vec<_>>(),
                       walk.map(|i| format!("node_{i}").into_bytes()).collect::<Vec<_>>(), "an unnamed launch's name");
            let order = p.order().to_vec();
            r.release_finish();
            let from = (tally(), mid_tally());
            assert_eq!(r.finish(None, &mut p), Ok(Fit::Fits));
            let released = since(from);
            let fresh = Rec::new();
            persistent_chain(&fresh, &kv, &ws, ENGINE, &mut Vec::new());
            let from = (tally(), mid_tally());
            assert_eq!(fresh.finish(None, &mut p), Ok(Fit::Fits));
            assert_eq!((released, p.order()), (since(from), &order[..]), "a released Rec's finish, a fresh one's");
            assert!(released.0 > finish.0, "release_finish freed nothing");
        }).expect("a thread").join().expect("the warm recording");
    }

    /// A warm finish lowers a launch of several dispatches as it does one of one, allocating the layout's own alone:
    /// lid's two in two splits, the first with its node's note, and the experts' GEMM's three; and a BLAS library's
    /// product. In the tests a noted launch is held to its tensors where it is linked, as any other: a wrong relocation
    /// of lid's is named
    #[test]
    fn a_warm_finish_lowers_several_dispatches_without_allocating() {
        Builder::new().spawn(|| {
            engine_thread();
            let r = Rec::new();
            let made = |lk, ty, ne: &[i64], srcs: &[(Ty, &[i64])]| {
                let srcs: Vec<_> = srcs.iter().map(|&(ty, ne)| (r.leaf(ty, ne).expect("a tensor"), Eff::In)).collect();
                r.sink(r.made(lk, ty, ne, &srcs, Out::New, DstEff::Full, "").expect("a launch"));
            };
            let two = LidParams { k: 24, splits: 2, layer: 3, decode: false, p_slot: 4096 };
            made(Lk::Lid(two), Ty::I32, &[24, 16],
                 &[(Ty::F32, &[4096, 16]), (Ty::F16, &[128, 4096]), (Ty::F32, &[32, 16]), (Ty::F32, &[16]),
                   (Ty::I32, &[1536]), (Ty::I32, &[16])]);
            made(Lk::Exl3MoeGemm { x_div: 4, v2: true }, Ty::F32, &[256, 4, 2],
                 &[(Ty::F32, &[256, 1, 2]), (Ty::I16, &[32, 16, 16, 5]), (Ty::I32, &[4, 2]), (Ty::I32, &[64]),
                   (Ty::F16, &[2048]), (Ty::F32, &[256, 5]), (Ty::F32, &[256, 5])]);
            made(Lk::DenseGemmRb { nn: true, f32acc: true }, Ty::F16, &[32, 9], &[(Ty::F16, &[32, 8]),
                                                                                  (Ty::F16, &[8, 9])]);
            let mut p = Planned::default();
            assert_eq!((r.finish(None, &mut p), p.tape().lowered()), (Ok(Fit::Fits), (6, 23)), "two, three, a product");
            let from = (tally(), mid_tally());
            let fit = r.finish(None, &mut p);
            assert_eq!((fit, since(from)), (Ok(Fit::Fits), layout_calls(p.lives())),
                       "a warm finish allocated besides the layout's own calls");
            p.tape_mut().skew();
            let e = p.resolve(1 << 40, None).expect_err("a skewed relocation of lid's");
            assert!(e.contains("('lid'): step 0 of 2 is not what its tensors lower to now"), "{e}");
        }).expect("a thread").join().expect("the warm finish");
    }

    /// The tape by hand. A plan: a launch in place on a row of a persistent tensor, two launches into that tensor --
    /// each a tensor and a root of its own, and neither the persistent one -- an empty launch, which is no op, and an
    /// unnamed one, node_2 as ggml's walk names it; no tensor with data before it is resolved; then resolved again at
    /// another base, a move. Then a rollback's shape on the same Rec, an unnamed copy from one row of the persistent
    /// tensor into another and a put into it, finish_ordered's plan of the same nodes in that order.
    #[test]
    fn rec_tapes_by_hand() {
        let mut tw = Both::default();
        let x = tw.input(Ty::F32, &[64], "x");
        let kv = tw.external(Ty::F32, &[64, 4], "kv");
        let e = tw.exts[0].clone();
        let row = tw.view(kv, View::V1(64, 256)).expect("row 1");
        let copy = tw.launch(Lk::Copy, Ty::F32, &[64], &[(x, Eff::In), (row, Eff::Out)], Out::Alias(1), DstEff::Full,
                             "copy");
        let (put, norm) = (Lk::KdaPut { entries: 1, state_len: 64, restore: true }, Lk::RmsNorm { eps: 1e-6 });
        for name in ["put0", "put1"] {
            let t = tw.launch(put, Ty::F32, &[64], &[(x, Eff::In)], Out::Into(&e), DstEff::Unwritten, name);
            tw.sink(t);
        }
        let empty = tw.launch(norm, Ty::F32, &[0], &[(x, Eff::In)], Out::New, DstEff::Full, "empty");
        tw.sink(empty);
        let y = tw.launch(norm, Ty::F32, &[64], &[(copy, Eff::In), (x, Eff::In)], Out::New, DstEff::Full, "");
        tw.out(y);
        let mut p = Planned::default();
        assert_eq!(tw.r.finish(None, &mut p), Ok(Fit::Fits));
        assert!(p.tape().tensors.iter().all(|x| x.t.data.is_null()), "a tensor with data before resolution");
        p.resolve(0x7000_0000, None).expect("resolved");
        // each op's output and sources, each tensor's root and offset
        let tape = |t: &Tape| {
            (t.ops.iter().map(|o| (o.dst, o.srcs.iter().copied().take_while(|&s| s != NONE).collect::<Vec<_>>()))
                 .collect::<Vec<_>>(), t.tensors.iter().map(|t| (t.root, t.offs)).collect::<Vec<_>>())
        };
        // the walk: row, copy, y, put0, put1, empty; kv (0) before the copy (1) and the row (3), both at 256, x
        // (2), y (4), the puts (5, 6); no op for the empty launch, and y named node_2 as ggml's walk named it
        assert_eq!(tape(p.tape()), (vec![(1, vec![2, 3]), (4, vec![1, 2]), (5, vec![2]), (6, vec![2])],
                                    vec![(0, 0), (0, 256), (2, 0), (0, 256), (4, 0), (5, 0), (6, 0)]));
        assert_eq!(&p.tape().names[1][..7], b"node_2\0");
        // moved: x and y, and no other
        let data = |t: &Tape| t.tensors.iter().map(|x| x.t.data as usize).collect::<Vec<_>>();
        let before = data(p.tape());
        p.resolve(0x5000_0000, None).expect("resolved at another base");
        let ours = data(p.tape());
        let changed: Vec<usize> = (0..7).filter(|&k| ours[k] != before[k]).collect();
        assert_eq!(changed, vec![2, 4], "x (2) and y (4) moved");
        // a rollback's shape: row 3 copied back into row 1, and a put into kv that reads row 3
        let from = tw.view(kv, View::V1(64, 768)).expect("row 3");
        let back = tw.launch(Lk::Copy, Ty::F32, &[64], &[(from, Eff::In), (row, Eff::Out)], Out::Alias(1), DstEff::Full,
                             "");
        let restore = tw.launch(put, Ty::F32, &[64], &[(kv, Eff::OutPart), (from, Eff::In)], Out::Into(&e),
                                DstEff::Unwritten, "restore");
        let order = [back, row, from, restore];
        let mut q = Planned::default();
        tw.r.finish_ordered(&order, p.id, &mut q).expect("an ordered plan");
        // kv before the copy back (1), row 3 (2) and row 1 (3); the restore a root of its own (4); the views no ops
        assert_eq!(tape(q.tape()), (vec![(1, vec![2, 3]), (4, vec![0, 2])],
                                    vec![(0, 0), (0, 256), (0, 768), (0, 256), (4, 0)]));
        assert_eq!(q.tape().names[0], [0; 32], "an ordered plan names no launch, as ggml_graph_add_node named none");
    }

    /// A hand-made Plan over `r`: an empty Planned, a new id, at home in `home`
    fn plan_at(r: Rec, home: Home) -> Plan {
        Plan { ctx: r, home, bytes: 0, id: PlanId::next(), planned: RefCell::default(), owned: RefCell::default(),
               label: String::new(), dumped: Cell::default(), readers: OnceCell::new() }
    }

    /// ... in a host region of its own, by `no_device`'s id
    fn bare(r: Rec) -> Plan { plan_at(r, Home::Own(cpu(ALIGN))) }

    /// ... which reads `producer`, by its home alone: not counted on it
    fn reading(producer: &Plan) -> Home {
        Home::Of { producer: producer.id, at: Rc::downgrade(region_of(producer)), _counted: Rc::default() }
    }

    /// `plan` noted in its region as the last that ran there, at `base`: on the host no run of a plan with a launch
    /// ends
    fn noted(plan: &Plan, base: usize) { region_of(plan).begin().done(plan.id, base) }

    /// A Backend with no device and so no stream, whose plan_nodes and run_into are tested where they refuse before
    /// reaching one; its copies are the seam's, in host memory
    fn no_device() -> Backend {
        Backend { name: String::new(), id: BackendId::HAND, stream: null_mut(), queue: None, held: RefCell::default(),
                  opts: ExecOpts::default(), shift: Cell::new(0), effects: None, audit: None }
    }

    /// What a tape with a launch ends in on a CPU backend, after its plan's relink and feed (run_tape's seam); a tape
    /// with no launch runs
    const LOOPED: &str = "a launch with no stream: a CPU backend";

    /// A plan's export (Plan::export, a rollback's or a restore's read) is the plan's id, ExtKey::import's key, the
    /// root's Desc and name, and its offset in the plan's bytes (its Planned's); a root its Planned does not own and a
    /// persistent tensor's node export nothing. The import a consumer takes is an import's node, as `external`'s is,
    /// with a view of it. A plan with nothing to move by its own facts has no bytes, its Planned's need 0, and place
    /// says so before it reads its buffer. A reader moves with its producer and with nothing else -- an ordered plan
    /// alone is refused, as is a producer without the readers it counts (`readers`, plan_nodes') -- each linked again
    /// at the base its producer moved to
    #[test]
    fn a_reader_moves_with_its_producer() {
        let r = Rec::new();
        let w = persistent(&r, &weight()).and_then(|w| r.name(w, "w")).expect("w");
        let x = r.input(Ty::F32, &[4]).and_then(|x| r.name(x, "x")).expect("x");
        let t = r.made(Lk::Copy, Ty::F32, &[4], &[(x, Eff::In)], Out::New, DstEff::Full, "t").expect("t");
        r.out(t);
        let mut planned = Planned::default();
        assert_eq!(r.finish(None, &mut planned), Ok(Fit::Fits));
        let (mut p, nowhere) = (bare(r), cpu(ALIGN));
        let moved = |p: &mut Plan| unsafe { place(&mut [p], &nowhere, ExecOpts::default()) };
        let nothing = Err("place: a hand-placed plan has nothing to move".to_string());
        assert_eq!(moved(&mut p), nothing, "unexported, its Planned's need 0");
        assert_eq!(p.export(t), Err("export: t: not its Planned's".to_string()), "a root its Planned does not own");
        assert_eq!(p.export(w), Err("export: w is not a root this plan owns".to_string()), "a persistent tensor's");
        assert_eq!(moved(&mut p), nothing, "after exports that failed");
        let offs = planned.offsets()[planned.owned().iter().position(|&o| o == t).expect("t")];
        let own = reading(&p);
        let own = replace(&mut p.home, own);
        p.planned = planned.into();
        // these refusals name the plan by its PlanId, the process's: held by their prefix and the rest
        let refused = |r: Result<(), String>, rest: &str, what: &str| {
            let e = r.expect_err(what);
            assert!(e.starts_with("place: plan PlanId(") && e.ends_with(rest), "{what}: {e}");
        };
        let alone = ") (''), an ordered plan, moves only with the plan it reads";
        refused(moved(&mut p), alone, "an ordered plan's, alone");
        p.home = own;
        let i = p.export(t).expect("the root's Import");
        let key = ExtKey::import(p.id, t);
        assert_eq!(i, Import { from: p.id, key, d: Desc::new(Ty::F32, &[4]), offs, name: Name::new("t") });
        let c = Rec::new();
        let it = c.import(&i);
        let row = c.view_1d(it, 2, 8).expect("a row");
        assert_eq!((c.mem(it), c.mem(row)), (Mem::Import(0), Mem::View { root: it, offs: 8 }));
        // a producer in host memory and its reader, joining an arena together or not at all
        let (be, (mut b, planes)) = (no_device(), planned_producer());
        let (lane, arena) = (weight(), Arena { buf: cpu(b.bytes()), slack: 0 });
        let (r, nodes) = consumer(&b, planes, &lane, |i| i).expect("the consumer");
        let mut c = be.plan_nodes(r, &nodes, &b).expect("a reader");
        assert_eq!(b.readers(), 1, "counted on its producer");
        let short = ") ('') moves with 0 of the 1 ordered plans that read it";
        refused(be.join(&arena, &mut [&mut b]), short, "a producer without its reader");
        refused(be.join(&arena, &mut [&mut c]), alone, "a reader without its producer");
        be.join(&arena, &mut [&mut b, &mut c]).expect("moved together");
        let base = arena.buf.base();
        let at = (b.planned.borrow().base(), c.planned.borrow().at());
        assert_eq!(at, (Some(base), Some((0, Some(base)))), "the reader linked where its producer moved");
    }

    /// The effect checks' two hooks, on a Backend with no device and the checks' working memory (`Backend::effects`,
    /// here "the switch"). In the test's order:
    /// - measure (`ours`) refuses a plan whose launch reads a scratch leaf no launch wrote, the checks' Err behind
    ///   finish's prefix; it holds `held_dag`'s, counted and `checked`, so that its plan resolved with its bytes over
    ///   the persistent `w` is refused. After the first refusal the audit's memory is there too, and `ours` and
    ///   `ordered` hold what follows as without it
    /// - plan_nodes (`ordered`) holds a rollback's shape, counted, and refuses the same with a copy into the lane its
    ///   nodes leave out, behind its prefix
    /// - the region table: a scratch reserved under the switch is in it, its second reserve refused (its region kept),
    ///   a second region tabled after it; `w` over the scratch's last byte alone is refused at a measure, the table
    ///   holding the region's whole size
    /// - `w` moved inside the first region: a chunk (`ours`) and a rollback's shape (`ordered`) that read it are
    ///   refused by the regions' rule behind their prefixes, not counted; a plan made with the switch off (its region
    ///   in no table, its finish unchecked) is refused at its move into the scratch (`moved`), behind place's prefix,
    ///   second of two plans, both left where they were
    /// - `w` outside again: the first plan, made under the switch, moves there alone, its own region freed and leaving
    ///   the table, the scratch's leaving it once dropped (`in_table`); then measure holds the chunk's plan with `w` in
    ///   the scratch's old bytes again
    /// - the table's counts: the three regions made under the switch, as many live at once, and the five checks that
    ///   held with one live region or more (the second region's finish, the first plan's finish and its check at each
    ///   of the two moves, measure)
    /// - the owners' containment rule (`Rec::held_in`), the second region still live: an owner made under the switch
    ///   (Packed's host arm), held_dag's plan over its entry held inside it, counted, and over an entry past its end
    ///   refused behind measure's prefix; once both drop, no region is live
    #[test]
    fn the_switch_checks_what_ours_and_ordered_finish() {
        let mut be = no_device();
        be.effects = Some(RefCell::default());
        let (counts, mut w) = (|| effects().map(|(_, n)| n), weight());
        let before = counts();
        let r = Rec::new();
        let (x, l) = (r.input(Ty::F32, &[64]).expect("x"), r.leaf(Ty::F32, &[64]).expect("l"));
        r.out(r.made(Lk::Copy, Ty::F32, &[64], &[(x, Eff::In), (l, Eff::In)], Out::New, DstEff::Full, "a").expect("a"));
        let e = be.measure(&r).expect_err("a scratch leaf read before any launch wrote it");
        let measured = e.starts_with("layout: measure '': effects: plan PlanId(");
        assert!(measured && e.ends_with("before any launch wrote it"), "{e}");
        be.audit = Some(RefCell::new(Audit::new(false, 64, HELD)));
        assert!(be.measure(&held_dag(&w).0).is_ok(), "held_dag's plan");
        let inside = be.held.borrow_mut().resolve(0x1000, None).expect_err("w at the plan's first byte");
        let own = "a persistent tensor's 256 B at 0x1000, inside the plan's own bytes 0x1000..";
        assert!(inside.contains(own), "{inside}");
        assert_eq!(be.held.borrow_mut().resolve(0x1100, None), Ok(()), "w just before the plan's bytes");
        let (b, planes) = planned_producer();
        let (r, nodes) = consumer(&b, planes, &w, |i| i).expect("a rollback's shape");
        be.plan_nodes(r, &nodes, &b).expect("a rollback's shape, held");
        let (r, nodes) = consumer(&b, planes, &w, |i| i).expect("a rollback's shape");
        let lane = persistent(&r, &w).and_then(|l| r.view_1d(l, 16, 0)).expect("the lane's first row");
        let src = [(nodes[0], Eff::In), (lane, Eff::Out)];
        r.made(Lk::Copy, Ty::F32, &[16], &src, Out::Alias(1), DstEff::Full, "lost").expect("a copy left out");
        let e = be.plan_nodes(r, &nodes, &b).err().expect("the copy left out");
        assert!(e.starts_with("layout: plan_nodes '': effects: plan PlanId(") && e.contains("launch 'lost'"), "{e}");
        let tabled = regions();
        let s = be.reserve(&held_dag(&w).0).expect("a scratch reserved under the switch");
        let second = be.reserve(&copies(64, 1).0).expect("a second region, tabled after it");
        let (at, size) = (s.buf.base(), s.buf.size());
        w = w.with(|e| e.at = addr(at + size - 1));
        let last = format!("layout: measure '': regions: a persistent tensor's 256 B at {:#x} (''), inside a live plan \
                            region {at:#x}..{:#x}", at + size - 1, at + size);
        assert_eq!(be.measure(&held_dag(&w).0).err(), Some(last), "w over the scratch's last byte alone");
        w = w.with(|e| e.at = addr(at + 256));
        let inside = format!("regions: a persistent tensor's 256 B at {:#x} (''), inside a live plan region {at:#x}..\
                              {:#x}", at + 256, at + size);
        let (r, [x, y, _]) = held_dag(&w);
        let chunk = be.compute_in_into(&s, &r, &[(x, &[0; 512]), (y, &[0; 256])], &mut [&mut [0.0f32; 64]]);
        assert_eq!(chunk, Err(format!("layout: compute_in_into '': {inside}")), "a chunk over the scratch's bytes");
        let (r, nodes) = consumer(&b, planes, &w, |i| i).expect("a rollback's shape");
        let e = be.plan_nodes(r, &nodes, &b).err();
        assert_eq!(e, Some(format!("layout: plan_nodes '': {inside}")), "a rollback's over the scratch's bytes");
        let checks = be.effects.take();
        let mut early = be.plan_with(held_dag(&w).0).expect("a plan made with the switch off");
        assert_eq!(regions()[0], tabled[0] + 2, "its region in no table");
        be.effects = checks;
        w = w.with(|e| e.at = addr(0x1000));
        let mut late = be.plan_with(held_dag(&w).0).expect("a plan made under the switch");
        let e = be.place_in(&s, &mut [&mut late, &mut early]).err();
        assert_eq!(e, Some(format!("place '': {inside}")), "the second plan's move into the scratch");
        assert!([&late, &early].iter().all(|p| !Rc::ptr_eq(region_of(p), &s.buf)), "both left where they were");
        let n = in_table();
        be.place_in(&s, &mut [&mut late]).expect("held outside the regions and moved");
        assert_eq!(in_table(), n - 1, "its own region freed, out of the table");
        drop(s);
        assert_eq!(in_table(), n - 1, "the scratch's region in it while a plan lives there");
        drop(late);
        assert_eq!(in_table(), n - 2, "out of it with the plan");
        w = w.with(|e| e.at = addr(at + 256));
        assert!(be.measure(&held_dag(&w).0).is_ok(), "the chunk's plan once the scratch is gone");
        let moved: Vec<u64> = counts().iter().zip(before).map(|(n, b)| n - b).collect();
        assert_eq!(moved, [1, 0, 0, 0, 2, 2, 1], "a check counted by its finalizer, an Err's not");
        let [made, live, held] = regions();
        assert_eq!((made - tabled[0], live >= 3, held - tabled[2]), (3, true, 5), "the table's counts");
        let d = Desc::new(Ty::F32, &[64]);
        let owner = be.packed([d], "an owner", true).expect("an owner, made under the switch");
        let ([entry], counted) = (owner.exts([d]), owners()[2]);
        assert_eq!(in_table(), 1, "the second region live");
        let read = (be.measure(&held_dag(&entry).0).map(drop), owners()[2]);
        assert_eq!(read, (Ok(()), counted + 1), "its entry inside it, counted, a region live");
        let at = entry.at.0.get() as usize + 256;
        let past = format!("layout: measure '': owners: an arena entry's 256 B at {at:#x} ('') lies whole inside 0 \
                            live persistent owners, not one");
        let beyond = entry.clone().with(|e| e.at = addr(at));
        assert_eq!(be.measure(&held_dag(&beyond).0).err(), Some(past), "an entry past its end");
        drop(owner);
        assert!(second.release().is_ok());
        assert_eq!(in_table(), 0, "no plan region live from here, the second's freed too");
    }

    /// The effects audit's launches in its tests: `flip` inverts every byte of its output and of each source, whatever
    /// they declare; `last` the last byte of its last source alone; `quiet` touches none
    unsafe fn flip(d: &T, s: &[T]) {
        for t in s.iter().chain(once(d)).filter(|t| !t.data.is_null()) {
            let n = Desc { ty: t.ty, ne: t.ne, nb: t.nb }.checked_nbytes().unwrap_or(0);
            slice::from_raw_parts_mut(t.data.cast::<u8>(), n).iter_mut().for_each(|b| *b = !*b);
        }
    }

    unsafe fn last(_: &T, s: &[T]) {
        let t = s.iter().rfind(|t| !t.data.is_null()).expect("a source");
        *t.data.cast::<u8>().add(Desc { ty: t.ty, ne: t.ne, nb: t.nb }.nbytes() - 1) ^= 0xff;
    }

    unsafe fn quiet(_: &T, _: &[T]) {}

    /// What runs in the place of one of the audit's launches, over its output and sources
    type Own = unsafe fn(d: &T, s: &[T]);

    /// One of the audit's launches: what it records, its sources (`audit_plan`'s numbers) with their effects, its
    /// output's place and DstEff, and what runs in its place
    type Audited<'a> = (Lk, &'a [(usize, Eff)], Out<'a>, DstEff, Own);

    /// `p`, `r`'s plan, run by `be`'s audit as 'a', each launch `own`'s in the device's place
    fn audited(be: &Backend, r: &Rec, p: &Planned, own: &[Own]) -> Result<(), String> {
        let tape = p.tape();
        let at = |j: u32| if j == NONE { T::NONE } else { tape.tensors[j as usize].t };
        let issue = |i: usize| {
            unsafe { own[i](&at(tape.ops[i].dst), &tape.ops[i].srcs.map(at)) };
            Ok(())
        };
        let mut a = be.audit.as_ref().expect("the audit").borrow_mut();
        unsafe { be.audited(r, p, "a", &mut a, issue) }
    }

    /// `launches` recorded over sources 0 to 5 -- the input x (100 f32, fed), the persistent w (64 f32) and v (8 x 8
    /// f32), and the views xv (x's first 4), xr (x as 10 x 10) and wh (w's first half) -- and each launch's output, 6
    /// on, named l0, l1, .., the last sunk; finished, resolved at `own`, the plan's bytes
    fn audit_plan(wv: &[Ext; 2], own: usize, launches: &[Audited]) -> (Rec, Planned) {
        let r = Rec::new();
        let x = r.input(Ty::F32, &[100]).and_then(|x| r.name(x, "x")).expect("x");
        let named = |t: &Ext, n: &str| persistent(&r, t).and_then(|t| r.name(t, n)).expect(n);
        let (w, v) = (named(&wv[0], "w"), named(&wv[1], "v"));
        let views = [r.view_1d(x, 4, 0), r.reshape(x, &[10, 10]), r.view_1d(w, 32, 0)].map(|t| t.expect("a view"));
        let mut ts = [[x, w, v], views].concat();
        for (k, &(lk, src, out, dst, _)) in launches.iter().enumerate() {
            let src: Vec<(Tn, Eff)> = src.iter().map(|&(j, e)| (ts[j], e)).collect();
            let ne = if matches!(out, Out::Alias(_)) { 64 } else { 16 };
            ts.push(r.made(lk, Ty::F32, &[ne], &src, out, dst, &format!("l{k}")).expect("a launch"));
        }
        r.sink(ts[ts.len() - 1]);
        let mut p = Planned::default();
        assert_eq!(r.finish(None, &mut p), Ok(Fit::Fits));
        p.resolve(own, None).expect("resolved at own's bytes");
        (r, p)
    }

    /// The effects audit on a Backend with no device, each launch a test's own over the op's tensors (`audited`), its
    /// copies the seam's on host bytes and its staging 64 B (each source in pieces); run_tape hands a plan to it, each
    /// launch the tape's. What it holds:
    /// - a launch that changes a source it declares In, Order or Restoring, or its output declared Unwritten (the
    ///   plan's own or into a persistent tensor), is the run's Err, naming the plan, the launch, the root, its bytes
    ///   and the source and effect; one that changes a source Out, OutPart, InOut or Scratch is held
    /// - a persistent tensor no launch writes is hashed across the run, not the launch (a weight: the Err names no
    ///   launch), each such to its last byte, two from one first byte each to its own, one read through a view named by
    ///   its root; one a later or an earlier launch writes, whole or in part, Out, OutPart or InOut, across each
    ///   launch, as is one read Restoring
    /// - each held source of a launch is held to its last row, read at the op's node in the plan's order, views between
    ///   its launches
    /// - the plant takes kda_scan's InOut source as In, and nothing else's, nor its OutPart
    /// - an ordered plan's run is counted as one, the import it reads held across its launch
    /// - more persistent sources than the lists were made with are the run's Err, the lists not grown
    /// - a clean run counts its run, launch, the source and output hashed across it and the weight, and allocates
    ///   nothing
    /// - a piece-wise hash is the whole one, any byte changed changes it, the staging as made
    #[test]
    fn the_audit_holds_each_launch_to_what_it_leaves() {
        let (mut mem, mut own) = (vec![1f32; 128], vec![0f32; 4096]);
        // the plans' own bytes, which their launches write
        let base = own.as_mut_ptr() as usize;
        // w and v in one buffer, v after w: the second weight by address
        let at = mem.as_mut_ptr() as usize;
        let wv = [ext(Ty::F32, &[64], at), ext(Ty::F32, &[8, 8], at + 64 * 4)];
        let audit = |plant: bool, held: usize| {
            let mut be = no_device();
            be.audit = Some(RefCell::new(Audit::new(plant, 64, held)));
            be
        };
        // the bytes of op's source k, or of its output at MAX_SRC, as the audit's Err prints them
        let bytes = |p: &Planned, op: usize, k: usize| {
            let j = if k == MAX_SRC { p.tape().ops[op].dst } else { p.tape().ops[op].srcs[k] };
            let t = p.tape().tensors[j as usize].t;
            format!("{:#x}..{:#x}", t.data as usize, t.data as usize + Desc { ty: t.ty, ne: t.ne, nb: t.nb }.nbytes())
        };
        // the run's Err, or "", the text its Err would begin with (the plan and its label), and the plan
        let run = |plant: bool, launches: &[Audited]| {
            let (r, p) = audit_plan(&wv, base, launches);
            let own: Vec<Own> = launches.iter().map(|l| l.4).collect();
            let e = audited(&audit(plant, HELD), &r, &p, &own).err().unwrap_or_default();
            (e, format!("audit: plan {:?} 'a': ", p.id), p)
        };
        let new = |src: &'static [(usize, Eff)], dst, f| -> Audited<'static> { (Lk::Copy, src, Out::New, dst, f) };
        for f in [Eff::In, Eff::Order, Eff::Restoring, Eff::Out, Eff::OutPart, Eff::InOut, Eff::Scratch] {
            let src: &[(usize, Eff)] = &[(0, f)];
            let (e, plan, p) = run(false, &[(Lk::Copy, src, Out::New, DstEff::Full, flip)]);
            let held = matches!(f, Eff::In | Eff::Order | Eff::Restoring);
            let want = format!("{plan}launch 0 'l0' changed 'x' (node 0) {} (source 0, {f:?})", bytes(&p, 0, 0));
            assert_eq!(e, if held { want } else { String::new() }, "a source {f:?}");
        }
        for out in [Out::New, Out::Into(&wv[1])] {
            let (e, plan, p) = run(false, &[(Lk::Copy, &[(0, Eff::Out)], out, DstEff::Unwritten, flip)]);
            let out_bytes = bytes(&p, 0, MAX_SRC);
            assert_eq!(e, format!("{plan}launch 0 'l0' changed 'l0' (node 6) {out_bytes} (its output, Unwritten)"));
        }
        // w read and written by no launch: a weight, held across the run, its Err naming no launch; w and v read, v
        // changed in its last byte alone (its last row; the second weight by address)
        let unwritten = |p: &Planned, op: usize, k: usize| {
            format!("{}, which no launch of the plan writes, changed in the run", bytes(p, op, k))
        };
        let (e, plan, p) = run(false, &[new(&[(0, Eff::Out), (1, Eff::In)], DstEff::Full, flip)]);
        assert_eq!(e, format!("{plan}'w' (node 1) {}", unwritten(&p, 0, 1)));
        let (e, plan, p) = run(false, &[new(&[(0, Eff::Out), (1, Eff::In), (2, Eff::In)], DstEff::Full, last)]);
        assert_eq!(e, format!("{plan}'v' (node 2) {}", unwritten(&p, 0, 2)), "the second weight's last row");
        // w read through wh and whole, two weights from its first byte: its last byte, past wh's, changed; then wh
        // read alone and its last byte changed, named by its root
        let (e, plan, p) = run(false, &[new(&[(0, Eff::Out), (5, Eff::In)], DstEff::Full, quiet),
                                        new(&[(6, Eff::In), (1, Eff::In)], DstEff::Full, last)]);
        assert_eq!(e, format!("{plan}'w' (node 1) {}", unwritten(&p, 1, 1)), "w past wh");
        let (e, plan, p) = run(false, &[new(&[(0, Eff::Out), (5, Eff::In)], DstEff::Full, last)]);
        assert_eq!(e, format!("{plan}'w' (node 1) {}", unwritten(&p, 0, 1)), "wh, named by its root");
        // w read Restoring and written by no launch: held across the launch all the same (exl3.counters, left zero)
        let (e, plan, p) = run(false, &[new(&[(0, Eff::Out), (1, Eff::Restoring)], DstEff::Full, flip)]);
        assert_eq!(e, format!("{plan}launch 0 'l0' changed 'w' (node 1) {} (source 1, Restoring)", bytes(&p, 0, 1)));
        // w written by a later launch, whole (Out, OutPart or InOut) or its first half (wh): held across each launch
        for (j, f) in [(1, Eff::Out), (1, Eff::OutPart), (1, Eff::InOut), (5, Eff::Out)] {
            let later = [(6, Eff::In), (j, f)];
            let (e, plan, p) = run(false, &[new(&[(0, Eff::Out), (1, Eff::In)], DstEff::Full, flip),
                                            (Lk::Copy, &later, Out::New, DstEff::Full, quiet)]);
            let w_bytes = bytes(&p, 0, 1);
            assert_eq!(e, format!("{plan}launch 0 'l0' changed 'w' (node 1) {w_bytes} (source 1, In)"), "{j} {f:?}");
        }
        // w written by an earlier launch: held across the later one that reads it, which changes its last byte
        let (e, plan, p) = run(false, &[new(&[(0, Eff::Out), (1, Eff::Out)], DstEff::Full, quiet),
                                        new(&[(6, Eff::In), (1, Eff::In)], DstEff::Full, last)]);
        let w_bytes = bytes(&p, 1, 1);
        assert_eq!(e, format!("{plan}launch 1 'l1' changed 'w' (node 1) {w_bytes} (source 1, In)"), "written before");
        // x's views read by a second launch, in the plan's order between the two: l0, xv, xr, l1; l1 changes the last
        // byte of xr alone (x's last row, the third source it holds)
        let viewed = [new(&[(0, Eff::In)], DstEff::Full, quiet),
                      new(&[(6, Eff::In), (3, Eff::In), (4, Eff::In)], DstEff::Full, last)];
        let (e, plan, p) = run(false, &viewed);
        assert_eq!(p.steps(), [0, 3], "l0, xv, xr, l1");
        assert_eq!(e, format!("{plan}launch 1 'l1' changed 'x' (node 0) {} (source 2, In)", bytes(&p, 1, 2)));
        let scan = Lk::KdaScan { entries: 1, layer: 0, variant: 0 };
        let scans = |lk, src: &'static [(usize, Eff)]| [(lk, src, Out::New, DstEff::Part, flip as Own)];
        let inout: &[(usize, Eff)] = &[(0, Eff::InOut)];
        assert_eq!(run(false, &scans(scan, inout)).0, "", "kda_scan's InOut source, unplanted");
        assert_eq!(run(true, &scans(Lk::Copy, inout)).0, "", "another launch's InOut source, planted");
        assert_eq!(run(true, &scans(scan, &[(0, Eff::OutPart)])).0, "", "kda_scan's OutPart source, planted");
        let (e, plan, p) = run(true, &scans(scan, inout));
        assert_eq!(e, format!("{plan}launch 0 'l0' changed 'x' (node 0) {} (source 0, In by the audit's plant, \
                               declared InOut)", bytes(&p, 0, 0)));
        // an ordered plan, a rollback's shape (its producer's planes copied into v as into a lane): counted as one,
        // the import it reads In, no persistent tensor's, held across its launch
        let (b, planes) = planned_producer();
        let (r, nodes) = consumer(&b, planes, &wv[1], |i| i).expect("a rollback's shape");
        let mut p = Planned::default();
        r.finish_ordered(&nodes, b.id, &mut p).expect("its ordered plan");
        p.resolve(0, Some(region_of(&b).base())).expect("at its producer");
        let ordered = audits()[1];
        let e = audited(&audit(false, HELD), &r, &p, &[flip]).err().unwrap_or_default();
        assert_eq!(audits()[1] - ordered, 1, "an ordered run counted");
        let held = format!("launch 0 'keep' changed 'planes' (node 1) {} (source 0, In)", bytes(&p, 0, 0));
        assert_eq!(e, format!("audit: plan {:?} 'a': {held}", p.id), "the import");
        // lists of one entry: two persistent sources written, or two weights, the run's Err, no list grown
        for f in [Eff::Out, Eff::In] {
            let src = [(0, Eff::Out), (1, f), (2, f)];
            let (r, p) = audit_plan(&wv, base, &[(Lk::Copy, &src, Out::New, DstEff::Full, quiet)]);
            let be = audit(false, 1);
            let full = format!("audit: plan {:?} 'a': more than 1 persistent sources, the entries the audit's lists \
                                were made with", p.id);
            assert_eq!(audited(&be, &r, &p, &[quiet]), Err(full));
            let a = be.audit.as_ref().expect("the audit").borrow();
            assert_eq!((a.written.capacity(), a.weights.capacity()), (1, 1), "a list grew");
        }
        // run_tape's audit issues the tape's own launches, which no host has the kernels for
        let (r, p) = audit_plan(&wv, base, &[new(&[(0, Eff::In)], DstEff::Full, quiet)]);
        let e = unsafe { audit(false, HELD).run_tape(&r, &p, "a") }.expect_err("no kernels on a host");
        assert!(e.starts_with("the kernels are not loaded: "), "{e}");
        // a clean run, on an engine thread for lib.rs's tallies: x In and its output Unwritten hashed across the
        // launch, w once across the run. An Ext stays on its thread, so the thread makes its own of what they are
        let seen = wv.each_ref().map(|e| **e);
        Builder::new().spawn(move || {
            let wv = seen.map(|e| Ext::fixture(e.key, e.d, e.at, e.name));
            let clean = [new(&[(0, Eff::In), (1, Eff::In)], DstEff::Unwritten, quiet)];
            let ((r, p), be) = (audit_plan(&wv, base, &clean), audit(false, HELD));
            engine_thread();
            let (before, from) = (audits(), (tally(), mid_tally()));
            audited(&be, &r, &p, &[quiet]).expect("a clean run");
            assert_eq!((tally() - from.0, mid_tally() - from.1), (0, 0), "an audited run allocated");
            let moved: Vec<u64> = audits().iter().zip(before).map(|(n, b)| n - b).collect();
            assert_eq!(moved, [1, 0, 1, 2, 1, 0], "runs, ordered, launches, sources, weights, changed");
            let bytes: Vec<u8> = (0..400).map(|i| (i * 7 + 3) as u8).collect();
            let mut piece = vec![0u8; 64];
            let whole = unsafe { be.hashed(&mut piece, bytes.as_ptr() as usize, 400) };
            assert_eq!(whole, Ok(fold(0xcbf2_9ce4_8422_2325, &bytes)), "in pieces of 64 B, the whole's hash");
            // any one byte changed changes the hash, a word's or the tail's
            let flipped = |j: usize| { let mut b = bytes[..27].to_vec(); b[j] ^= 0x80; fold(1, &b) };
            assert!((0..27).all(|j| flipped(j) != fold(1, &bytes[..27])), "a byte the hash does not see");
            let a = be.audit.as_ref().expect("the audit").borrow();
            assert_eq!((a.stage.len(), a.stage.capacity()), (64, 64), "the staging as made");
        }).expect("a thread").join().expect("the clean run");
    }

    /// Backend::new, on the CPU backend, makes the checks' memory where its ExecOpts has them on and the audit whole
    /// where it has the audit, with its plant where it says so, neither where neither is; and it keeps each switch as
    /// given, set one by one. The crate's code makes no Backend (`Backend::new(` with its blanks squeezed out but
    /// between two words)
    #[test]
    fn each_backend_takes_the_audit_and_the_checks_it_implies() {
        let made = |plant| format!("checks true audit Some(({plant}, {STAGE}, {HELD}, {HELD}, {HELD}))");
        let cases = [(Checks::Off, "checks false audit None".to_string()),
                     (Checks::Effects, "checks true audit None".into()),
                     (Checks::Audit { plant: false }, made(false)),
                     (Checks::Audit { plant: true }, made(true))];
        assert_eq!(ExecOpts::default().checks, Checks::Off, "off unless asked for");
        for (checks, want) in cases {
            let opts = ExecOpts { checks, ..ExecOpts::default() };
            let be = Backend::new(false, opts).expect("a CPU backend");
            let audit = be.audit.as_ref().map(|a| {
                let a = a.borrow();
                (a.plant, a.stage.len(), a.written.capacity(), a.weights.capacity(), a.before.capacity())
            });
            assert_eq!(format!("checks {} audit {audit:?}", be.effects.is_some()), want, "{opts:?}");
        }
        let steps: [fn(&mut ExecOpts); 9] = [
            |o| o.poison = true, |o| o.shift = Shift::On { fault: false }, |o| o.shift = Shift::On { fault: true },
            |o| o.exec_time = true, |o| o.alloc_log = true, |o| o.census = true, |o| o.checks = Checks::Effects,
            |o| o.checks = Checks::Audit { plant: false }, |o| o.checks = Checks::Audit { plant: true }];
        let mut want = ExecOpts::default();
        for step in steps {
            step(&mut want);
            let be = Backend::new(false, want).expect("a CPU backend");
            let made = (be.opts, be.effects.is_some(), be.audit.as_ref().map(|a| a.borrow().plant));
            let (checks, plant) = match want.checks {
                Checks::Off => (false, None),
                Checks::Effects => (true, None),
                Checks::Audit { plant } => (true, Some(plant)),
            };
            assert_eq!(made, (want, checks, plant), "{want:?}: the Backend's");
        }
        let word = |ch: char| ch.is_alphanumeric() || ch == '_';
        let squeezed = |c: &str| c.split_whitespace().fold(String::new(), |mut s, w| {
            if s.ends_with(word) && w.starts_with(word) { s.push(' '); }
            s + w
        });
        let makers: Vec<String> = crate_sources().into_iter().filter(|(f, text)| {
            let code = squeezed(&non_test(text).unwrap_or_else(|e| panic!("{f}: {e}")));
            code.match_indices("Backend::new(").any(|(at, _)| !code[..at].ends_with(word))
        }).map(|(f, _)| f).collect();
        assert!(makers.is_empty(), "the crate's code making a Backend: {makers:?}");
    }

    /// Who holds a persistent owner's memory beside its Packed, by `release`, which counts them and gives the Packed
    /// back: an Ext, a recording that took one until it is cleared, and a plan until it is dropped; not the Backend's
    /// own plan of a graph computed once, after a measure
    #[test]
    fn a_recording_and_its_plan_hold_their_weights() {
        let be = Backend::new(false, ExecOpts::default()).expect("a CPU backend");
        let d = Desc::new(Ty::F32, &[64]);
        let p = be.packed([d], "w", true).expect("an owner");
        let held = |p: Packed, by: usize, who: &str| match p.release() {
            Err(Unreleased::Held { owner, why }) => {
                assert_eq!(why, format!("release 'w': its 0 KiB are held by others too, {by} of them"), "{who}");
                owner
            }
            other => panic!("{who}: {other:?}"),
        };
        let e = p.ext(0, d);
        let p = held(p, 1, "an Ext");
        let (r, _) = held_dag(&e);
        let p = held(p, 2, "an Ext and a recording");
        drop(e);
        be.measure(&r).expect("a measure");
        let p = held(p, 1, "a recording that was measured");
        r.clear();
        // a restore's sink, which the recording takes with the launch
        let (r, sink) = (Rec::new(), p.ext(0, d));
        let x = r.input(Ty::F32, &[64]).expect("x");
        let put = Lk::KdaPut { entries: 1, state_len: 64, restore: true };
        r.made(put, Ty::F32, &[1], &[(x, Eff::In)], Out::Into(&sink), DstEff::Unwritten, "put").expect("a restore");
        drop(sink);
        let p = held(p, 1, "a recording's sink");
        drop(r);
        let e = p.ext(0, d);
        let (again, _) = held_dag(&e);
        let e = e.named("w");
        let plan = be.plan_with(again).expect("a plan");
        let p = held(p, 2, "a plan, and the Ext under another name");
        drop(e);
        let p = held(p, 1, "a plan");
        drop(plan);
        p.release().expect("no one else, the cleared recording and the measured plan among them");
    }

    /// No plan that could run reaches past a tensor it does not own: a launch's source in a persistent one and in an
    /// import, its output in place on one, and an output at a sink's address, each a byte past the end, by the stride
    /// or by the offset, are refused by every finalizer, by its name; up to the end, and an empty one past it, are
    /// planned
    #[test]
    fn no_plan_reaches_past_a_root_it_does_not_own() {
        let be = Backend::new(false, ExecOpts::default()).expect("a CPU backend");
        let d = Desc::new(Ty::F32, &[64]);
        let owner = be.packed([d, d], "w", true).expect("an owner");
        let [w, sink] = owner.exts([d, d]);
        let (w, sink) = (w.named("w"), sink.named("sink"));
        // `rows` values of w, `step` bytes from one to the next, from `offs`: copied to a fresh output, or written
        let of = |t: &dyn Fn(&Rec) -> Tn, (rows, step, offs): (i64, usize, usize), written: bool| {
            let r = Rec::new();
            let x = r.view_4d(t(&r), [1, rows, 1, 1], [step, 4, 4], offs).expect("a view");
            let (src, out) = if written { ([(x, Eff::Out)], Out::Alias(0)) } else { ([(x, Eff::In)], Out::New) };
            let y = r.made(Lk::Copy, Ty::F32, &[1, rows], &src, out, DstEff::Full, "y").expect("y");
            (r, x, y)
        };
        let weight = |r: &Rec| r.external(&w);
        let refused = |n: usize, (bytes, offs, name): (&str, usize, &str)| {
            let fin = FIN[n];
            format!("layout: {fin} '': roots: launch 'y' at step 1 touches {bytes} at {offs} of '{name}', its 256 B")
        };
        let wide = [((2, 256, 0), "260 B"), ((32, 8, 8), "252 B"), ((64, 1 << 30, 0), "67645734916 B"),
                    ((5, 1 << 62, 0), "an extent ggml_nbytes wraps")];
        for written in [false, true] {
            for good in [(64, 4, 0), (1, 1 << 40, 252), (32, 8, 4)] {
                let (r, _, y) = of(&weight, good, written);
                if written { r.sink(y) } else { r.out(y) }
                assert!(be.measure(&r).is_ok(), "{good:?} within w");
            }
            for (view, bytes) in wide {
                let made = || {
                    let (r, _, y) = of(&weight, view, written);
                    if written { r.sink(y) } else { r.out(y) }
                    r
                };
                let past = |n: usize| Err(refused(n, (bytes, view.2, "w")));
                assert_eq!(be.plan_with(made()).map(drop), past(0));
                assert_eq!(be.plan_within(made(), None).map(drop), past(1));
                assert_eq!(be.compute_full_with(&made(), &[]).map(drop), past(2));
                assert_eq!(be.reserve(&made()).map(drop), past(4));
                assert_eq!(be.measure(&made()).map(drop), past(5));
                let s = be.reserve(&of(&weight, (64, 4, 0), false).0).expect("a scratch");
                assert_eq!(be.compute_in(&s, &made(), &[]).map(drop), past(3));
            }
        }
        // a reader's import, and its output at a sink's address
        let r = Rec::new();
        let x = r.input(Ty::F32, &[64]).expect("x");
        let planes = r.made(Lk::Copy, Ty::F32, &[64], &[(x, Eff::In)], Out::New, DstEff::Full, "planes");
        let planes = planes.expect("planes");
        r.out(planes);
        let producer = be.plan_with(r).expect("a producer");
        let import = |r: &Rec| r.import(&producer.export(planes).expect("an export"));
        let reader = |view, into: &[i64]| {
            let (r, x, _) = of(&import, view, false);
            let src = [(x, Eff::In)];
            let put = Lk::KdaPut { entries: 1, state_len: 64, restore: true };
            let y = r.made(put, Ty::F32, into, &src, Out::Into(&sink), DstEff::Unwritten, "y").expect("y");
            be.plan_nodes(r, &[x, y], &producer).map(drop)
        };
        assert_eq!(reader((64, 4, 0), &[64]), Ok(()), "to the end of both");
        for (view, bytes) in wide { assert_eq!(reader(view, &[1]), Err(refused(6, (bytes, view.2, "planes")))); }
        assert_eq!(reader((64, 4, 0), &[65]), Err(refused(6, ("260 B", 0, "y"))), "past the sink");
        // the safe builders' launches too, each under its own name, whose checks leave this to the plan: two values,
        // the second at the last one of a tensor of 8 or past it, whose own 32 B count, not ALIGN's padding of them
        let few = be.packed([Desc::new(Ty::F32, &[8])], "few", true).expect("an owner");
        let few = few.ext(0, Desc::new(Ty::F32, &[8])).named("few");
        type Call = fn(&Rec, Tn, Tn) -> Result<Tn, String>;
        let calls: [(&str, Call); 8] = [
            ("cast", |r, x, _| cast(r, x, Ty::F32)), ("cast", |r, x, _| r.cast_f16(x)), ("cont", |r, x, _| cont(r, x)),
            ("to_f16", |r, x, _| to_f16(r, x)), ("copy", |r, x, other| copy(r, x, other)),
            ("copy", |r, x, other| copy(r, other, x)), ("concat_rows", |r, x, other| concat_rows(r, x, other)),
            ("concat_rows", |r, x, other| concat_rows(r, other, x)),
        ];
        for (k, (name, call)) in calls.into_iter().enumerate() {
            for (step, ok) in [(28, true), (32, false)] {
                let r = Rec::new();
                let x = r.view_2d(r.external(&few), 1, 2, step, 0).expect("a view");
                let y = call(&r, x, r.input(Ty::F32, &[1, 2]).expect("another")).expect("a node");
                r.sink(y);
                let made = be.measure(&r).map(drop);
                let past = made.as_ref().is_err_and(|e| {
                    e.starts_with(&format!("layout: measure '': roots: launch '{name}' at step "))
                        && e.ends_with(" touches 36 B at 0 of 'few', its 32 B")
                });
                assert!(if ok { made.is_ok() } else { past }, "{k}, {name} at {step} B: {made:?}");
            }
        }
        // an empty source at w's end, and past it: no byte of it is read
        let r = Rec::new();
        let (w, x) = (r.external(&w), r.input(Ty::F32, &[64]).expect("x"));
        let none = r.view_1d(w, 0, 300).expect("an empty view");
        let src = [(x, Eff::In), (none, Eff::In)];
        r.out(r.made(Lk::RmsNorm { eps: 1e-6 }, Ty::F32, &[64], &src, Out::New, DstEff::Full, "y").expect("y"));
        assert!(be.measure(&r).is_ok(), "an empty source");
        // and an empty launch, which runs none, over a view far past it
        let r = Rec::new();
        let far = r.view_4d(r.external(&owner.ext(0, d)), [1, 64, 1, 1], [1 << 30, 4, 4], 0).expect("a view");
        r.out(r.made(Lk::Copy, Ty::F32, &[0], &[(far, Eff::In)], Out::New, DstEff::Full, "none").expect("none"));
        assert_eq!(be.measure(&r).map(drop), Ok(()), "an empty launch");
    }

    /// A plan with one of each kind of node, made by the Rec's public makers -- inputs x and y, a scratch leaf, the
    /// persistent `w`, x's second row, a copy of the row in place on the leaf, a norm of the copy, y and w, the output
    /// a copy of the norm and a store of it pinned and sunk. The Rec, x, y and the output.
    fn held_dag(w: &Ext) -> (Rec, [Tn; 3]) {
        let r = Rec::new();
        let input = |ne: &[i64], name: &str| r.input(Ty::F32, ne).and_then(|t| r.name(t, name)).expect(name);
        let (x, y) = (input(&[64, 2], "x"), input(&[64], "y"));
        let (s, w) = (r.leaf(Ty::F32, &[64]).expect("a scratch leaf"), persistent(&r, w).expect("w"));
        let row = r.view_2d(x, 64, 1, 256, 256).expect("x's second row");
        let launch = |lk: Lk, src: &[(Tn, Eff)], out: Out, name: &str| {
            r.made(lk, Ty::F32, &[64], src, out, DstEff::Full, name).expect(name)
        };
        let copy = launch(Lk::Copy, &[(row, Eff::In), (s, Eff::Out)], Out::Alias(1), "copy");
        let norm = launch(Lk::RmsNorm { eps: 1e-6 }, &[(copy, Eff::In), (y, Eff::In), (w, Eff::In)], Out::New, "norm");
        let (out, store) = (launch(Lk::Copy, &[(norm, Eff::In)], Out::New, "out"),
                            launch(Lk::Copy, &[(norm, Eff::In)], Out::New, "store"));
        r.pin(store);
        r.out(out);
        r.sink(store);
        (r, [x, y, out])
    }

    /// A persistent tensor of 64 f32 at a made-up address
    fn weight() -> Ext { ext(Ty::F32, &[64], 0x1000) }

    /// A persistent tensor as the tests make one: a fresh tensor of `ty` and `ne` at the made-up address `at`, unnamed,
    /// a key of its own, a count from 1: no arena entry's (`ExtKey::fresh`'s bit 62, which the owners' rule holds to a
    /// live owner) and no import's
    fn ext(ty: Ty, ne: &[i64], at: usize) -> Ext {
        static NEXT: AtomicUsize = AtomicUsize::new(1);
        let key = ExtKey(NEXT.fetch_add(1, Ordering::Relaxed));
        Ext::fixture(key, Desc::new(ty, ne), addr(at), Name::default())
    }

    /// The made-up address `at`
    fn addr(at: usize) -> DevPtr { DevPtr(NonZeroU64::new(at as u64).expect("an address")) }

    /// `e`'s node in `r`
    fn persistent(r: &Rec, e: &Ext) -> Result<Tn, String> { Ok(r.external(e)) }

    /// plan_within's refusal and a plan's records, in a child of this test binary that writes a corpus of its own (a
    /// corpus is the process's): plan_within on a Backend with no device refuses a plan a byte short of its need before
    /// any buffer, its layout recorded and then its refusal; plan_with on the CPU backend refuses an output within a
    /// leaf past the leaf's life, by finish's lives check through ours, its Err the finalizer's and the label's,
    /// nothing recorded; and `held_dag`'s plan is resolved where it is made and where it moves, its layout, plan and
    /// move recorded
    #[test]
    fn plan_within_records_its_refusal() {
        let tests = module_path!().split_once("::").map_or("", |(_, path)| path);
        let dir = corpus_dir("ours", process::id());
        let out = Command::new(read_link("/proc/self/exe").expect("the test binary"))
            .args(["--exact", &format!("{tests}::child_ours"), "--ignored", "--nocapture"]).output()
            .expect("a child");
        let index = read_to_string(dir.join("index.tsv"));
        let _ = remove_dir_all(&dir);
        let (said, err) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success() && said.contains(OURS), "the child ended {}: {said}{err}", out.status);
        let index = index.expect("the child's corpus");
        let units: Vec<_> = index.lines().skip(1).map(|l| l.split('\t').nth(1).unwrap_or("")).collect();
        assert_eq!(units, ["layout", "refuse", "layout", "plan", "move"], "{index}");
    }

    /// What `child_ours` prints once its plans held
    const OURS: &str = "ours held";

    /// plan_within_records_its_refusal's child; in a test run that is not its child, it
    /// returns at once
    #[test]
    #[ignore]
    fn child_ours() {
        let parent = read_link(format!("/proc/{}/exe", parent_id()));
        if !matches!((read_link("/proc/self/exe"), parent), (Ok(me), Ok(parent)) if me == parent) {
            return;
        }
        corpus::open(corpus_dir("ours", parent_id()), false).expect("the child's corpus");
        registry::set_on(true);
        let (be, mut p) = (no_device(), Planned::default());
        let (dag, _) = held_dag(&weight());
        let r = Rec::new();
        let x = r.input(Ty::F32, &[60]).expect("x");
        r.out(r.made(Lk::Copy, Ty::F32, &[60], &[(x, Eff::In)], Out::New, DstEff::Full, "y").expect("y"));
        let need = r.finish(None, &mut p).map(|_| p.need()).expect("its plan");
        assert_eq!(be.plan_within(r, Some(need - 1)).map(|p| p.err()), Ok(Some(need)), "a byte short");
        let cpu = Backend::new(false, ExecOpts::default()).expect("a CPU backend");
        let r = Rec::new();
        let g = r.leaf(Ty::F32, &[16]).expect("g");
        r.out(r.made(Lk::Copy, Ty::F32, &[64], &[(g, Eff::Out)], Out::Within(0), DstEff::Full, "w").expect("w"));
        corpus::label!("within");
        let e = cpu.plan_with(r).err().expect("a Within past its root's life refused");
        let cut = "): launch 0 'w' at step 0 touches 256 B at 0: owned root 0 (node 0) Life { size: 128, from: 0, \
                   to: 0 }";
        assert!(e.starts_with("layout: plan_with 'within': lives: plan PlanId(") && e.ends_with(cut), "{e}");
        unsafe {
            assert_eq!(be.ours(&dag, None, Fin::PlanWith, "dag", &mut p), Ok(Ok(Fit::Fits)), "held_dag's plan");
            let (a, b) = (self::cpu(p.need()), self::cpu(p.need()));
            let mut plan = plan_at(dag, Home::Own(a));
            plan.planned = p.into();
            let mut plan = be.taped(plan, None).expect("made");
            assert_eq!(plan.planned.borrow().at(), Some((region_of(&plan).base(), None)), "resolved where it is made");
            place(&mut [&mut plan], &b, cpu.opts).expect("moved");
            assert_eq!(plan.planned.borrow().at(), Some((b.base(), None)), "resolved where it moved");
        }
        println!("{OURS}");
    }

    /// The rule that a warm chunk's plan makes no host block of its own, by lib.rs's counting allocator, as
    /// rec_records_warm_without_allocating holds a finish to it: `persistent_chain`'s chain of a decode plan's length
    /// over as many persistent tensors (a prefill chunk's graph is of that order), compute_in_into's warm plan of it up
    /// to its run: `ours`, which finishes the recording, then its tape resolved in a scratch (host memory), a first
    /// round warming them up. The second round allocates only what the layout's own calls on its lives do, none of it
    /// 64 KiB or more
    #[test]
    fn a_warm_hold_allocates_as_the_layout() {
        Builder::new().spawn(|| {
            engine_thread();
            let new = |ne: &[i64], at: usize| ext(Ty::F16, ne, 0x1000 * at);
            let kv = new(&[64], 1);
            let ws: Vec<Ext> = (0..WEIGHTS).map(|k| new(&[64, 64], 2 + k)).collect();
            let r = Rec::new();
            let (mut q, mut made, be) = (Planned::default(), Vec::new(), no_device());
            let (mut ours, have) = ((0, 0), 1 << 20);
            let scratch = cpu(have);
            for round in 0..2 {
                if round == 1 {
                    r.clear();
                    made.clear();
                }
                persistent_chain(&r, &kv, &ws, ENGINE, &mut made);
                let from = (tally(), mid_tally());
                let fit = be.ours(&r, Some(have), Fin::ComputeIn, "chunk", &mut q);
                q.resolve(scratch.base(), None).expect("resolved");
                ours = since(from);
                assert_eq!((fit, q.tape().ops.len()), (Ok(Ok(Fit::Fits)), ENGINE + 1), "each link and the put");
            }
            assert_eq!(ours, layout_calls(q.lives()), "a warm chunk's plan allocated besides the layout's calls");
            assert_eq!(ours.1, 0, "a warm chunk's plan made a block of 64 KiB or more");
        }).expect("a thread").join().expect("the warm hold");
    }

    /// A Rec of `n` copies of an input `x` of `ne` f32, each of the one before, the last its output; `x` and the first
    /// copy
    fn copies(ne: i64, n: usize) -> (Rec, [Tn; 2]) {
        let r = Rec::new();
        let x = r.input(Ty::F32, &[ne]).expect("x");
        let copy = |t: Tn| r.made(Lk::Copy, Ty::F32, &[ne], &[(t, Eff::In)], Out::New, DstEff::Full, "y").expect("y");
        let first = copy(x);
        r.out((1..n).fold(first, |t, _| copy(t)));
        (r, [x, first])
    }

    /// measure, as a startup sweep calls it, on a Backend with no device: the recording's need, after a wider graph's
    /// measure; and the need at which a chunk's plan of the same graph, as compute_in_into makes it, fits, and a byte
    /// short of which it is Short, the need and the scratch its refusal names
    #[test]
    fn a_measure_is_the_need_a_chunk_fits() {
        let (be, mut p) = (no_device(), Planned::default());
        let ((wide, _), (r, _)) = (copies(600, 1), copies(60, 1));
        let wider = be.measure(&wide).expect("the wider graph measured");
        let need = be.measure(&r).expect("measured");
        assert!(need < wider, "{need}, {wider}");
        for (have, fit) in [(need, Fit::Fits), (need - 1, Fit::Short { need, have: need - 1 })] {
            let got = be.ours(&r, Some(have), Fin::ComputeIn, "chunk", &mut p);
            assert_eq!(got, Ok(Ok(fit)), "within {have}");
        }
    }

    /// measure and a chunk in a child of this test binary (the corpus is the process's): with a corpus, one record per
    /// measure, a measure, never a layout, each the same need; and a chunk a byte short refused, by compute_in_into and
    /// by compute_in, each refusal's layout and refusal recorded (`child_measures`)
    #[test]
    fn measures_record_a_need_and_a_short_chunk_is_refused() {
        let tests = module_path!().split_once("::").map_or("", |(_, path)| path);
        let dir = corpus_dir("measure", process::id());
        let out = Command::new(read_link("/proc/self/exe").expect("the test binary"))
            .args(["--exact", &format!("{tests}::child_measures"), "--ignored", "--nocapture"]).output()
            .expect("a child");
        let index = read_to_string(dir.join("index.tsv"));
        let _ = remove_dir_all(&dir);
        let (said, err) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success() && said.contains(MEASURED), "the child ended {}: {said}{err}", out.status);
        let index = index.expect("the child's corpus");
        let units: Vec<_> = index.lines().skip(1).map(|l| l.split('\t').nth(1).unwrap_or("")).collect();
        assert_eq!(units, [vec!["measure"; 2], ["layout", "refuse"].repeat(2)].concat(), "{index}");
    }

    /// What `child_measures` prints once its measures and its chunk held
    const MEASURED: &str = "measured, and a short chunk refused";

    /// measures_record_a_need_and_a_short_chunk_is_refused' child; in a test run that is not its child, it returns
    /// at once. Last, a chunk a byte short of a scratch of its own (host memory) refused before anything is placed: by
    /// compute_in_into as the Short the prefill splits it on, its need and the scratch's bytes and its text; by
    /// compute_in as that text
    #[test]
    #[ignore]
    fn child_measures() {
        let parent = read_link(format!("/proc/{}/exe", parent_id()));
        if !matches!((read_link("/proc/self/exe"), parent), (Ok(me), Ok(parent)) if me == parent) {
            return;
        }
        let be = no_device();
        corpus::open(corpus_dir("measure", parent_id()), false).expect("the child's corpus");
        registry::set_on(true);
        let needs: Vec<usize> = (0..2).map(|_| {
            let (r, _) = copies(600, 1);
            be.measure(&r).expect("a measure")
        }).collect();
        assert!(needs[0] > 0 && needs.iter().all(|&n| n == needs[0]), "{needs:?}");
        let (r, [x, _]) = copies(4096, 1);
        let s = Scratch { buf: cpu((32 << 10) - 1), slack: 0 };
        let short = "this chunk needs 32 KiB of scratch, 31 KiB are reserved (the worst chunk was not the worst)";
        let got = be.compute_in_into(&s, &r, &[(x, &[][..])], &mut []);
        assert_eq!(got, Ok(Err(Short { need: 32 << 10, have: (32 << 10) - 1 })), "short");
        assert_eq!(got.ok().and_then(Result::err).map(|e| e.to_string()).as_deref(), Some(short), "text");
        assert_eq!(be.compute_in(&s, &r, &[(x, &[][..])]), Err(short.into()), "compute_in's");
        println!("{MEASURED}");
    }

    /// The finalizers' steps and their order, read off the code of backend.rs, this file and exec.rs's Tape (their
    /// tests left out), since no host test reaches a device: each text listed for a fn is in its body, in the order
    /// listed, and in backend.rs and this file none of them is in a trailing comment. What the texts hold:
    /// - one hook each: a finalizer finishes a recording under its own Fin and no other, and FIN names them in Fin's
    ///   order. plan_with and plan_within go through `alone`, and `alone`, compute_full_with, compute_in_into, reserve
    ///   and measure through `ours`, the last four into the Backend's `held`; plan_nodes, which has no Fin, through
    ///   `ordered`. `ours` is finish's one caller and `ordered` finish_ordered's; finish's memory is released for the
    ///   plan Recs alone, `alone`'s and `ordered`'s, never for a chunk's
    /// - ours prefixes finish's hard Errs with the finalizer and the label, and records every layout but a measure's,
    ///   the one Fin it names, then census's line. `alone` refuses a plan past its limit, then an unread input, before
    ///   it makes a buffer
    /// - a one-off and a chunk plan into `held`, check the region (`within`) and resolve at their buffer's base plus
    ///   the toggle's offset. Then one shared borrow of `held` is kept across the poison, the feed, the run and the
    ///   reads (`borrow()`, not `borrow_mut()`: exec's executor borrows it too, a conflict only a device would reach).
    ///   A chunk past the scratch is `Ok(Err(Short))`, a whole line of its own, and a read's Err is the outer one
    ///   (`.map(Ok)`, the fn's tail)
    /// - exec has its dumps behind one check, and the chunk host line's count is the walk's, before the run
    /// - a plan's Planned is read through shared borrows; a moved plan's home is set before place resolves it; taped
    ///   and dump_run record a plan's resolved tape
    /// - the copies: `feeds`, `copy_out` (`copies` for a one-off's f32s and i32s) and Backend::read's `d2h`, each by
    ///   hipMemcpyAsync on the executor's stream at its slot or place, then a wait before any Err; a run with nothing
    ///   to feed or to read waits for nothing. The seam is the tests' alone, before hip. poison and vacate wait for
    ///   their fills and run_tape for its launches, after an Err too
    /// - run_into: a reader's guard, or the toggle for a plan that reads none; the run's begin; one call of `relink`,
    ///   before anything reads a place; the region's note, the plan's id and the base it ran at, after the run and
    ///   before the reads
    /// - relink compares under a shared borrow that ends before the Planned's one mutable borrow (`try_borrow_mut`, so
    ///   that a Ref held across a run is an Err, not a panic). The planted fault and the step bound (`shifted`, its
    ///   text formatted on an Err alone) come before that borrow; the vacated bytes' fill (`vacate`, by hipMemsetAsync
    ///   on the executor's stream) before resolve, in shift mode alone; then the poison's ranges moved, the corpus
    ///   record renewed and the relink counted. RELINKS is relink's and relinks()' alone
    /// - shift mode: the toggle is called by run_into, a one-off and a chunk alone. The region check (`within`) is a
    ///   one-off's and a chunk's before they resolve, taped's before it does, and place's before
    ///   anything moves. The slack is added where alloc, share and reserve make a region and left out of Arena's and
    ///   Scratch's bytes, the only sizes the fits read off a buffer
    /// - plan_nodes checks its imports before it plans. `ordered` gives finish_ordered's Err after its log lines, links
    ///   at the producer's base, and counts its plan on its producer (`readers`) while it lives
    /// - export takes the offset its Planned placed; a root it does not own and one not live to the end are refused
    ///   first
    /// - place's preconditions are a reader's producer, then a producer's readers, then the plan's own facts, then the
    ///   region check; every plan moves, after another's Err too; the move record and the allocation log's line are the
    ///   producers'
    /// - `ranges` has three callers: a one-off's and a chunk's poison, after the shared borrow, and poison_plan, which
    ///   skips a reader, since it owns nothing
    /// - run_tape hands the run to the audit first, where it is on. The audit issues each launch as Tape::run's are,
    ///   each op through `Tape::launch`, waits for each, after its Err too, and counts the launches as run counts them
    ///   (not their control flow: `?` in issue's loop, `ran.and` here); it waits for each of its copies before their
    ///   hash
    /// - Backend::new makes the checks' and the audit's memory, by its caller's ExecOpts, before any device work; then
    ///   HIP (`hip::open`), the kernels, the device (hip.rs's `device`) and the executor's stream, in that order. The
    ///   allocation log's switch is read off `opts` in five fns and census's in two, each where its line is due
    #[test]
    fn every_finalizer_holds() {
        let code = non_test(concat!(include_str!("backend.rs"), include_str!("plan.rs"))).expect("their code");
        // the body of the fn `sig` begins, to its closing brace at the start of `end`
        let body = |sig: &str, end: &str| {
            let from = code.find(sig).unwrap_or_else(|| panic!("{sig}"));
            &code[from..from + code[from..].find(end).unwrap_or_else(|| panic!("{sig}'s end"))]
        };
        let fins = [(Fin::PlanWith, "PlanWith"), (Fin::PlanWithin, "PlanWithin"), (Fin::ComputeFull, "ComputeFull"),
                    (Fin::ComputeIn, "ComputeIn"), (Fin::Reserve, "Reserve"), (Fin::Measure, "Measure")];
        // `Fin::{f}` in `text`, not part of a longer name
        let names = |text: &str, f: &str| {
            text.match_indices(&format!("Fin::{f}")).filter(|(at, m)| {
                !text[at + m.len()..].starts_with(|c: char| c.is_alphanumeric() || c == '_')
            }).count()
        };
        for (k, &(fin, f)) in fins.iter().enumerate() {
            assert_eq!(fin as usize, k, "{f}'s place");
            let b = body(&format!("pub fn {}(", FIN[k]), "\n    }\n");
            let used: Vec<&str> = fins.iter().map(|&(_, g)| g).filter(|g| names(b, g) > 0).collect();
            assert_eq!(used, [f], "{}: the Fins it holds with", FIN[k]);
            let own = matches!(fin, Fin::PlanWith | Fin::PlanWithin);
            assert_eq!(b.matches(if own { "self.alone(" } else { "self.ours(" }).count(), 1, "{}: its hook", FIN[k]);
            assert_eq!(b.contains("self.held.borrow_mut()"), !own, "{}: its plan", FIN[k]);
        }
        assert_eq!(FIN[fins.len()..], ["plan_nodes"], "plan_nodes' name, last, with no Fin");
        let rules: Vec<usize> = fins.iter().map(|&(_, f)| names(body("fn ours(", "\n    }\n"), f)).collect();
        assert_eq!(rules, [0, 0, 0, 0, 0, 1], "ours' Fins: one rule, a measure's (no layout record)");
        let calls = |f: &str| code.match_indices(f).filter(|&(at, _)| {
            !code[..at].ends_with(|c: char| c.is_alphanumeric() || c == '_') && !code[..at].ends_with("fn ")
        }).map(|(at, _)| at).collect::<Vec<_>>();
        let within = |at: usize, sig: &str, end: &str| {
            let b = body(sig, end);
            let from = b.as_ptr() as usize - code.as_ptr() as usize;
            (from..from + b.len()).contains(&at)
        };
        let m = "\n    }\n";
        assert!(matches!(calls("finish(")[..], [at] if within(at, "fn ours(", m)), "finish's one caller, ours");
        let (ordered_at, ours_at) = (calls("finish_ordered("), calls("self.ours("));
        assert!(matches!(ordered_at[..], [at] if within(at, "unsafe fn ordered(", m)), "finish_ordered's one caller");
        assert!(matches!(calls("self.ordered(")[..], [at] if within(at, "pub fn plan_nodes(", m)), "ordered's");
        let hooked = ["unsafe fn alone(", "pub fn compute_full_with(", "pub fn reserve(", "pub fn measure(",
                      "pub fn compute_in_into("];
        assert!(ours_at.len() == 5 && hooked.iter().all(|f| ours_at.iter().any(|&at| within(at, f, m))), "ours' five");
        assert_eq!(calls("release_finish(").len(), 2, "release_finish's calls: the plan Recs', alone's and ordered's");
        // a chunk's and a one-off's poison's ranges taken after the shared borrow
        let poisoned = "if self.opts.poison { poison(&ranges(ctx, p)?)?; }";
        let counted = "self.held.borrow().order().len()";
        // the one-off's region is a Region, which the Errs after it drop
        let full = ["Fin::ComputeFull, &label, &mut held)?;", "let own = self.alloc(held.need(), \"oneoff\")?;",
                    "let shift = self.toggle();",
                    "within(held.need(), shift, own.size(), format_args!(\"compute_full_with '{label}'\"))?;",
                    "held.resolve(own.base() + shift, None)?;", "(own, held.need())", counted,
                    "let held = self.held.borrow();", "let p = &*held;", poisoned, "self.feeds(p, inputs)?;",
                    "self.exec(ctx, &label, None)?;", "self.copies(ctx, p, Io::Read)?;",
                    "self.copies(ctx, p, Io::ReadI32)?;", "drop(own);"];
        // whose scratch it is, then no plan's bytes there, before anything is planned; a chunk past the scratch a
        // Short, a whole line
        let chunk = ["s.buf.made_by(self.id, format_args!(\"compute_in_into\"))?;", "s.buf.overwritten();",
                     "let mut laps = Laps::start(self.opts.exec_time);", "(Instant::now(), s.buf.base())",
                     "self.ours(", "Some(have)",
                     "\n                    return Ok(Err(Short { need, have }));\n", "laps.lap(Stage::Plan);",
                     "let shift = self.toggle();",
                     "within(need, shift, s.buf.size(), format_args!(\"compute_in_into '{label}'\"))?;",
                     "base += shift;",
                     "held.resolve(base, None)?;", "laps.lap(Stage::Place);", counted, "let held = self.held.borrow();",
                     "let p = &*held;", poisoned, "self.feeds(p, inputs)?;", "laps.lap(Stage::Feed);",
                     "self.exec(ctx, &label, Some(&mut laps))?;"];
        // exec's borrow of held shared, as a one-off's and a chunk's; the dumps behind one check; the chunk host's
        // count the walk's, before the run
        let exec = ["let held = self.held.borrow();", "let run = held.tape();", "registry::on()",
                    "corpus::tape(label, run);", "capture::unit(label)", "l.print(held.order().len() as c_int);",
                    "self.run_tape(r, &held, label)"];
        let measure = ["self.held.borrow_mut()", "self.ours(", "Fin::Measure", "let need = held.need();",
                       "corpus::measure(&label, need);"];
        let nodes = ["let label = corpus::take_label();", "imports_from(reads.id)?;",
                     "self.ordered(ctx, nodes, reads, label)"];
        // a made plan's region check before it is linked at the region's base, a reader at 0
        let taped = ["Home::Own(region) => {",
                     "within(p.need(), self.opts.slack(), region.size(), format_args!(\"plan '{}'\", plan.label))?;",
                     "region.base()", "Home::Of { .. } => 0,", "p.resolve(base, producer)?;",
                     "if corpus::on() { corpus::plan(&plan.label, p.tape()); }"];
        // the relink after the run's begin and before anything reads a place, the note the base it ran at; the relink
        // compared under a shared borrow that ends before its one mutable borrow, the poison's ranges and the corpus
        // record renewed after it, then counted
        let begun = "let run = region.begin();";
        let relinked = "plan.relink(self, at)?;";
        let stamped = "run.done(plan.id, at.1.unwrap_or(at.0));";
        // a plan's home one step along, the planted fault a due reader relink left undone, the bound held before the
        // borrow, its text formatted on an Err alone, the place it leaves poisoned before resolve, under shift mode
        // alone, so that the fill's Err links nothing again, then the poison's ranges moved with it in place
        let faulted = "if reader && be.opts.shift == (Shift::On { fault: true }) {\n            \
                       SHIFTS[1].fetch_add(1, Ordering::Relaxed);\n            return Ok(());\n        }";
        let vacated = "if let Some(left) = left.filter(|_| be.opts.shift != Shift::Off) {\n            \
                       unsafe { be.vacate(left, base, p.need()) }?;\n        }";
        let relink = ["let ((base, producer), step) = (at, be.shift.get());", "RELINKS[reader as usize][1].fetch_add(",
                      "if self.planned.borrow().at() == Some(at) { return Ok(()); }", faulted,
                      "if !reader { shifted(step, be.opts.slack(), format_args!(\"run_into '{}': relink\", \
                       self.label))?; }",
                      "self.planned.try_borrow_mut()",
                      "let left = p.base();", vacated, "p.resolve(base, producer)",
                      "let mut owned = self.owned.borrow_mut();", "match (owned.as_mut(), left) {",
                      "(Some(ranges), Some(left)) => ranges.iter_mut().for_each(|r| r.0 = base + (r.0 - left)),",
                      "_ => *owned = None,", "self.dumped.set(false);", "RELINKS[reader as usize][0].fetch_add("];
        // the copies' hip calls, their argument order (hipMemcpyAsync's dst, src, bytes, kind, stream) and kinds; a
        // copy's slot as its address and its slice its bytes; the seam first, the tests' alone
        let h2d = "(hip.memcpy_async)(at as *mut c_void, data.as_ptr().cast(), data.len(), \
                   hip::MEMCPY_HOST_TO_DEVICE,\n                                       self.stream);";
        let d2h = "(hip.memcpy_async)(dst, at as *const c_void, bytes, hip::MEMCPY_DEVICE_TO_HOST, self.stream);";
        let seam = "#[cfg(any(test, feature = \"test-support\"))]\n";
        // the audit's run is run_tape's first statement, the default path's after it
        let audited = "if let Some(a) = &self.audit {\n            return self.audited(r, p, label, \
                       &mut a.borrow_mut(), |i| p.tape().launch(i, self.stream));\n        }";
        // the audit's launch issue Tape::run's (exec.rs): each op by `Tape::launch`, its steps as run's are issued
        // (`Tape::issue`: from a bound tape alone, the kernels and the stream asked for once before the first, each
        // step to its own, a refusal the Err at its step, the Err naming the op), then the launch's wait, after its
        // Err too, and the launches counted as run counts them
        let counted_by = |tape: &str| format!("LAUNCHES.fetch_add({tape}.ops.len() as u64, Ordering::Relaxed);");
        let exec_rs = non_test(include_str!("exec.rs")).expect("exec.rs's code");
        let tape_fn = |sig: &str| {
            let from = exec_rs.find(sig).unwrap_or_else(|| panic!("exec.rs: {sig}"));
            &exec_rs[from..from + exec_rs[from..].find("\n    }\n").expect("its end")]
        };
        let run = ["unsafe { self.issue(0..self.steps.len(), stream) }?;", &counted_by("self")];
        let issue = ["if at.is_empty() { return Ok(()); }",
                     "if !self.bound { return Err(\"a lowered launch of a tape that is not bound\".to_string()); }",
                     "let to = Issuer::new(stream, \"a run\")?;", "for k in at {", "match &self.steps[k] {",
                     "Step::Kernel(d) => unsafe { to.kernel(d) },", "Step::Blas(b) => unsafe { to.blas(b) },",
                     "Step::Refused(r) => Err(self.refused[*r as usize].clone()),",
                     "self.ends.partition_point(|&end| end as usize <= k);", "let n = &self.names[i];",
                     "String::from_utf8_lossy(&n[..n.iter().position(|&b| b == 0).unwrap_or(n.len())])",
                     "format!(\"launch {i} ('{name}'): {e}\")"];
        let operands = ["if placed { T { data: placeholder(n), ..t } } else { t }",
                        "let mut s = [T::NONE; MAX_SRC];", "for (k, &j) in srcs.iter().enumerate() {",
                        "if j != NONE { s[k] = at(k + 2, j); }", "(at(1, dst), s)"];
        for (sig, parts) in [("pub unsafe fn run(", &run[..]), ("unsafe fn issue(", &issue[..]),
                             ("pub(super) unsafe fn launch(", &["unsafe { self.issue(self.places(i), stream) }"][..]),
                             ("fn operands(", &operands[..])] {
            let body = tape_fn(sig);
            let at: Vec<usize> = parts.iter().map(|t| body.find(t).unwrap_or_else(|| panic!("exec.rs: {sig}: {t}")))
                .collect();
            assert!(at.is_sorted(), "exec.rs: {sig}: {parts:?} in this order");
        }
        let counted = counted_by("tape");
        let issued = ["let ran = issue(i);", "ran.and(self.synced(\"hipStreamSynchronize (an audited launch)\"))?;",
                      &counted];
        // Backend::new's first statement: the memory of the checks and of the audit where its ExecOpts has them on,
        // before HIP is opened and the kernels load; then the device, the HIP runtime's, then the executor's stream
        let switched = ["let (effects, audit) = match opts.checks {",
                        "Checks::Effects => (Some(RefCell::default()), None),",
                        "(Some(RefCell::default()), Some(RefCell::new(Audit::new(plant, STAGE, HELD))))",
                        "if !prefer_gpu && !cfg!(any(test, feature = \"test-support\")) { \
                         return Err(\"backend init failed\".into()); }",
                        "hip::open(None)?;", "kernels::load()?;", "hip::device()?;",
                        "queue = Some(Rc::new(OwnedStream::new(hip::get()?)?));",
                        "let stream = queue.as_ref().map_or(null_mut(), |q| q.as_ptr());"];
        // the toggle shift mode's alone, a reader's never; the vacated bytes' fill on the executor's stream
        let toggle = ["if self.opts.shift != Shift::Off {", "self.shift.set(self.shift.get() ^ SHIFT);",
                      "SHIFTS[0].fetch_add(", "}\n        self.shift.get()"];
        let memset = "(hip.memset_async)(at as *mut c_void, 0xFF, gap, self.stream)";
        let vacate = ["let gap = old.abs_diff(new).min(n);", "let at = if new > old { old } else { old + n - gap };",
                      "if gap == 0 { return Ok(()); }", seam, "(at as *mut u8).write_bytes(0xFF, gap);", "hip::get()?",
                      memset, "filled.and(self.synced("];
        // finish's hard Errs prefixed with the finalizer and the label; the layout's record, then census's line, its
        // count the walk's
        let unit = "let unit = || format!(\"layout: {} '{label}'\", FIN[fin as usize]);";
        let hard = ["let hard = fit.as_ref().err().filter(|e| !e.starts_with(\"plan: input\"));",
                    "if let Some(e) = hard { return Err(format!(\"{}: {e}\", unit())); }"];
        // export's offset its Planned's, under ExtKey::import's key; both refusals before the Import
        let export = ["let (name, p) = (self.ctx.recorded(t).name, self.planned.borrow());",
                      "let name = graph_name(name, &p, t);",
                      "if self.ctx.mem(t) != Mem::Owned { return Err(format!(\"export: {name} is not",
                      "let offs = p.offsets()[exported(&p, t, name)?];",
                      "Ok(Import { from: self.id, key: ExtKey::import("];
        let exported = ["position(|&o| o == t).ok_or_else(|| format!(\"export: {name}: not its Planned's\"))?;",
                        "if p.lives()[k].to != (p.order().len().max(1) - 1) as u32 {", "Ok(k)"];
        // plan_with's and plan_within's plan; plan_nodes' likewise, finish_ordered's Err after its log lines
        let alone = ["Planned::default();", "self.ours(&r, limit, fin, &label, &mut p)?",
                     "if let Ok(Fit::Short { need, have }) = fit {", "corpus::refusal(&label, need, have);", "fit?;",
                     "let buf = self.alloc(p.need(), \"own\")?;",
                     "if matches!(fin, Fin::PlanWith) && self.opts.alloc_log {",
                     "p.need() >> 20, p.order().len());", "r.release_finish();", "planned: RefCell::new(p)",
                     "self.taped(plan, None).map(Ok)"];
        let ordered = ["let Home::Own(region) = &reads.home else {", "region.made_by(self.id, ",
                       "Planned::default();", "let fit = r.finish_ordered(nodes, reads.id, &mut p);",
                       "nodes placed\", nodes.len()", "census(self.opts.census, nodes.len());", "fit?;",
                       "r.release_finish();",
                       "reads.base().ok_or(\"plan_nodes: its producer is placed nowhere\")?;",
                       "_counted: Rc::clone(reads.readers.get_or_init(Rc::default)) };", "planned: RefCell::new(p)",
                       "self.taped(plan, Some(base))"];
        // the ranges a plan's poison fills, by its Planned alone, an Err for one not linked
        let ranged = ["p.base().ok_or(\"poison: the plan is not linked\")?;", "(base + o, r.d(t).nbytes())",
                      "Ok(ours)"];
        let poisons = "*owned = Some(ranges(&plan.ctx, &plan.planned.borrow())?);";
        // place's preconditions, a reader's producer and a producer's readers first, then the plan's own facts, then
        // the region check, before anything moves; then the producers' homes and their Planneds' link at the new base,
        // then their readers' there; the move record the producers'
        let moves = ["if !plans.iter().any(|p| p.id == r && p.reads().is_none()) {", "an ordered plan, moves only with",
                     "plans.iter().filter(|p| p.reads() == Some(plan.id)).count(), plan.readers());",
                     "moves with {k} of the {n} ordered plans that read it", "let need = plan.planned.borrow().need();",
                     "if need == 0 || plan.ctx.outs().is_empty() {",
                     "within(need, opts.slack(), buf.size(), format_args!(\"place '{}'\", plan.label))?;",
                     "buf.overwritten();", "for plan in plans.iter_mut() {",
                     "*region = Rc::clone(buf);", "*at = Rc::downgrade(buf);",
                     "linked = linked.and(plan.planned.get_mut().resolve(at.0, at.1));",
                     "*plan.owned.get_mut() = None;", "*plan.dumped.get_mut() = false;", "linked?;",
                     "if corpus::on() {",
                     "producers().map(|p| (p.label.as_str(), p.bytes))", "if opts.alloc_log {"];
        // reserve's region, named the scratch to a dump's registry (a corpus's region); a plan's own region and a
        // one-off's of the need, ALIGN's at least, and the slack
        for (sig, end, texts) in [("pub fn compute_full_with(", m, &full[..]),
                                  ("pub fn reserve(", m, &["self.ours(", "Fin::Reserve",
                                                           "self.region(need.max(1) + self.opts.slack(), \"scratch\",",
                                                           "slack: self.opts.slack() })"]),
                                  ("pub fn measure(", m, &measure),
                                  ("fn alloc(&self", m, &["let size = need.max(ALIGN) + self.opts.slack();",
                                                          "format_args!(\"plan: no buffer of {} MiB\", size >> 20)"]),
                                  ("pub fn compute_in_into(", m, &chunk),
                                  ("pub fn plan_nodes(", m, &nodes),
                                  ("unsafe fn exec(", m, &exec),
                                  ("fn ours(", m, &[unit, "finish(", hard[0], hard[1],
                                                    "if !matches!(fin, Fin::Measure) { corpus::layout(",
                                                    "census(self.opts.census, out.order().len());", "Ok(fit)"]),
                                  ("pub fn plan_with(", m, &["let label = corpus::take_label();",
                                                             "self.alone(ctx, None, Fin::PlanWith, label)?",
                                                             "Err(_) => unreachable!(\"no limit\"),"]),
                                  ("pub fn plan_within(", m, &["let label = corpus::take_label();",
                                                               "self.alone(ctx, limit, Fin::PlanWithin, label)"]),
                                  ("unsafe fn alone(", m, &alone),
                                  ("unsafe fn ordered(", m, &ordered),
                                  ("fn exported(", "\n}\n", &exported),
                                  ("unsafe fn taped(", m, &taped),
                                  ("pub fn export(", m, &export),
                                  ("fn relink(&self", m, &relink),
                                  ("fn toggle(&self", m, &toggle),
                                  ("unsafe fn vacate(", m, &vacate),
                                  ("unsafe fn place(", "\n}\n", &moves),
                                  ("unsafe fn moved(", m, &["buf.made_by(self.id, ", "p.region(self, \"place\")?;",
                                                            "if self.effects.is_some() {",
                                                            "place(plans, buf, self.opts)"]),
                                  ("unsafe fn poison_plan(", m, &["if plan.reads().is_some() { return Ok(()); }",
                                                                  poisons,
                                                                  "poison(owned.as_ref().unwrap())"]),
                                  ("fn ranges(", "\n}\n", &ranged),
                                  ("pub fn run(&self", m, &["(0..plan.ctx.outs().len())", "self.run_into("]),
                                  ("fn dump_run(", "\n}\n",
                                   &["corpus::tape(&plan.label, plan.planned.borrow().tape());",
                                     "capture::unit(&plan.label)"]),
                                  ("pub fn read(&self", m, &["let region = plan.region(self, \"read\")?;",
                                                             "if region.ran().map(|(id, _)| id) != Some(plan.id) {",
                                                             "plan.ctx.place(&plan.planned.borrow(), t)?",
                                                             "Io::Read.holds(", "self.d2h(at, v.as_mut_ptr().cast(),",
                                                             "read.and(self.synced("]),
                                  ("unsafe fn feeds(", m, &["if inputs.is_empty() { return Ok(()); }",
                                                            "p.slot(Io::Feed, t, data.len())?;",
                                                            seam, "hip::get()?", h2d, "\"hipMemcpyAsync (a feed)\"",
                                                            "fed.and(self.synced("]),
                                  ("unsafe fn copy_out<", m, &["if io == Io::ReadI32 { p.outs_i32() }",
                                                               "if outs.is_empty() { return Ok(()); }",
                                                               "let bytes = size_of_val(*d);",
                                                               "self.d2h(p.slot(io, t, bytes)?, d.as_mut_ptr().cast(), \
                                                                bytes)",
                                                               "read.and(self.synced("]),
                                  ("unsafe fn d2h(", m, &[seam, "hip::get()?", d2h, "\"hipMemcpyAsync (a read)\""]),
                                  ("unsafe fn synced(", m, &[seam, "hip::get()?",
                                                             "(hip.stream_synchronize)(self.stream)"]),
                                  ("unsafe fn poison(", "\n}\n", &["(hip.memset)",
                                                             "filled.and(hip.check((hip.device_synchronize)()"]),
                                  ("unsafe fn run_tape(", m, &[audited, "let tape = p.tape();", seam,
                                                              "a launch with no stream", "hip::get()?",
                                                              "let ran = tape.run(self.stream);",
                                                              "(hip.stream_synchronize)(self.stream)",
                                                              "ran.and(synced)?;", "if self.opts.exec_time {"]),
                                  ("pub fn new(prefer_gpu", m, &switched),
                                  ("unsafe fn audited(", m, &issued[..]),
                                  ("unsafe fn hashed(", m, &["self.d2h(at + o, stage.as_mut_ptr().cast(), n);",
                                                            "read.and(self.synced(", "h = fold(h, &stage[..n]);"]),
                                  ("pub fn run_into(", m, &["let n = plan.ctx.outs().len();",
                                                            "if outs.len() != n ||",
                                                            "(0..n).map(|i| plan.out_len(i))",
                                                            "let region = plan.region(self, \"run_into\")?;",
                                                            "Some((id, base)) if id == producer => (0, Some(base)),",
                                                            "None => (region.base() + self.toggle(), None),", begun,
                                                            relinked,
                                                            "if self.opts.poison { self.poison_plan(plan)?; }",
                                                            "self.feeds(&plan.planned.borrow(), feeds)?;",
                                                            "self.run_tape(&plan.ctx, &plan.planned.borrow(), \
                                                             &plan.label)?;", stamped,
                                                            "self.copy_out(&plan.planned.borrow(), Io::Read, outs)"])] {
            let at: Vec<usize> = texts.iter().map(|t| body(sig, end).find(t).unwrap_or_else(|| panic!("{sig} {t}")))
                .collect();
            assert!(at.is_sorted(), "{sig}: {texts:?} in this order");
            assert!(at.iter().all(|&a| !body(sig, end)[..a].lines().last().is_some_and(|l| l.contains("//"))), "{sig}");
        }
        assert!(matches!(calls("exported(")[..], [at] if within(at, "pub fn export(", m)), "exported's call");
        // the relink run_into's alone, the Planned's one mutable borrow relink's, RELINKS its and relinks()'
        assert!(matches!(calls("relink(")[..], [at] if within(at, "pub fn run_into(", m)), "relink's call");
        let borrows = (code.matches("planned.borrow_mut()").count(), calls("self.planned.try_borrow_mut()"));
        assert!(borrows.0 == 0 && matches!(borrows.1[..], [at] if within(at, "fn relink(&self", m)), "{borrows:?}");
        assert_eq!(code.matches("RELINKS[").count(), 3, "RELINKS: relink's two counts and relinks()");
        // the toggle a run's that reads no plan's bytes, the region check at each link and the step bound relink's, the
        // fill relink's; the slack added where the three compute regions are made and left out of the two sizes the
        // fits read
        let at3 = |f: &str, sites: [&str; 3]| matches!(calls(f)[..], [a, b, c] if within(a, sites[0], m)
                                                       && within(b, sites[1], m) && within(c, sites[2], m));
        assert!(at3("self.toggle()", ["pub fn compute_full_with(", "pub fn run_into(", "pub fn compute_in_into("]));
        assert!(matches!(calls("shifted(")[..], [at] if within(at, "fn relink(&self", m)), "the step bound relink's");
        let held = calls("within(");
        assert!(matches!(held[..], [a, b, c, d] if within(a, "pub fn compute_full_with(", m)
                         && within(b, "unsafe fn taped(", m) && within(c, "pub fn compute_in_into(", m)
                         && within(d, "unsafe fn place(", "\n}\n")), "the region check's four: {held:?}");
        assert!(matches!(calls("be.vacate(")[..], [at] if within(at, "fn relink(&self", m)), "vacate's call");
        assert_eq!(code.matches("SHIFTS[").count(), 2, "SHIFTS: the toggle's count and the fault's");
        let slacked: Vec<usize> = code.match_indices(" + self.opts.slack()").map(|(at, _)| at).collect();
        assert!(matches!(slacked[..], [a, b, c] if within(a, "fn alloc(&self", m)
                         && within(b, "pub fn share(", m) && within(c, "pub fn reserve(", m)), "the slack's three");
        // the allocation log's five reads and census' two, each its Backend's switch (place's the moving Backend's) in
        // the fn that prints its line
        let read = |f: &str| code.match_indices(f).map(|(at, _)| at).collect::<Vec<_>>();
        assert!(matches!(read("opts.alloc_log")[..], [a, b, c, d, e] if within(a, "pub fn compute_full_with(", m)
                         && within(b, "unsafe fn alone(", m) && within(c, "unsafe fn ordered(", m)
                         && within(d, "pub fn compute_in_into(", m) && within(e, "unsafe fn place(", "\n}\n")),
                "alloc_log's five reads");
        assert!(matches!(read("opts.census")[..], [a, b] if within(a, "fn ours(", m)
                         && within(b, "unsafe fn ordered(", m)), "census' two reads");
        let sized = ".size().saturating_sub(self.slack)";
        assert_eq!((code.matches(sized).count(), code.matches("self.buf.").count()), (2, 2), "bytes()");
        assert_eq!(code.matches("Region::release(self.buf)").count(), 2, "release()");
        // a chunk's read's Err the outer one, nothing after it
        let tail = "self.copy_out(p, Io::Read, dst).map(Ok)\n        }";
        assert!(body("pub fn compute_in_into(", m).ends_with(tail), "the chunk's tail");
        // the ranges' three calls, each in its fn
        let ranged_at = calls("ranges(");
        assert!(matches!(ranged_at[..], [a, b, c] if within(a, "pub fn compute_full_with(", m)
                         && within(b, "unsafe fn poison_plan(", m) && within(c, "pub fn compute_in_into(", m)),
                "ranges' calls");
        assert_eq!((MEMCPY_HOST_TO_DEVICE, MEMCPY_DEVICE_TO_HOST), (1, 2), "hipMemcpyKind's, as HIP numbers them");
    }

    /// A producer, as the plan a rollback reads is one, in host memory: a Rec whose outputs `conv` and `planes` copy
    /// its input, so that the planes lie past the start of its bytes, finished, in a `bare` Plan of its need that
    /// holds the buffer and frees it, its Planned linked there, the base an ordered plan links at (`Plan::base`); and
    /// its `planes`
    fn planned_producer() -> (Plan, Tn) {
        let r = Rec::new();
        let x = r.input(Ty::F32, &[64]).and_then(|t| r.name(t, "x")).expect("x");
        let copy = |name| r.made(Lk::Copy, Ty::F32, &[64], &[(x, Eff::In)], Out::New, DstEff::Full, name).expect(name);
        let (conv, planes) = (copy("conv"), copy("planes"));
        r.out(conv);
        r.out(planes);
        let mut p = Planned::default();
        let (fit, buf) = unsafe { in_cpu(&r, &mut p) };
        assert_eq!(fit, Ok(Fit::Fits), "the producer's plan");
        let mut plan = plan_at(r, Home::Own(buf));
        (plan.bytes, plan.planned) = (p.need(), p.into());
        (plan, planes)
    }

    /// Which roots a plan exports: a chain h, g, y of copies of x, y its output and g sunk, placed in host memory, its
    /// Planned linked there: a root live to its plan's last step exports -- g, made at step 1, and the output -- and
    /// one a later launch reads last (h, read by g at step 1 of 2) is refused, before a reader could find its bytes
    /// reused; no export counts a reader (`ordered` does)
    #[test]
    fn an_export_lives_to_its_plans_last_step() {
        unsafe {
            let r = Rec::new();
            let x = r.input(Ty::F32, &[64]).expect("x");
            let copy = |s, name| r.made(Lk::Copy, Ty::F32, &[64], &[(s, Eff::In)], Out::New, DstEff::Full, name)
                .expect(name);
            let (h, mut p) = (copy(x, "h"), Planned::default());
            let g = copy(h, "g");
            let y = copy(g, "y");
            r.out(y);
            r.sink(g);
            let (fit, buf) = in_cpu(&r, &mut p);
            assert_eq!(fit, Ok(Fit::Fits), "the plan");
            let mut plan = plan_at(r, Home::Own(buf));
            (plan.bytes, plan.planned) = (p.need(), p.into());
            let cut = "export: h: not live to its plan's last step, after which its reader runs";
            assert_eq!((plan.export(h).err().as_deref(), plan.readers()), (Some(cut), 0), "h, read by g");
            assert!(plan.export(g).is_ok() && plan.export(y).is_ok() && plan.readers() == 0,
                    "g, sunk, and y, an output");
        }
    }

    /// A host region of `size` bytes that `be` made, Region's host arm, in no table
    fn cpu_of(be: BackendId, size: usize) -> Rc<Region> {
        Rc::new(Region::host(size, "test", false, be).expect("a host region"))
    }

    /// ... that `no_device` made
    fn cpu(size: usize) -> Rc<Region> { cpu_of(BackendId::HAND, size) }

    /// The region `p`'s own bytes are in
    fn region_of(p: &Plan) -> &Rc<Region> {
        match &p.home { Home::Own(r) => r, Home::Of { .. } => panic!("a plan of no bytes") }
    }

    /// An ordered plan's Rec over `producer`'s `planes`, as a rollback's: its export, through `import`, imported after
    /// the producer's first output's, as a rollback imports its conv_in beside them;
    /// a row of the planes, 64 bytes in; and the row copied in place into a row of a persistent
    /// lane, as a rollback writes one -- the Rec and plan_nodes' nodes, the row and the copy
    fn consumer(producer: &Plan, planes: Tn, lane: &Ext, import: impl FnOnce(Import) -> Import)
                -> Result<(Rec, [Tn; 2]), String> {
        let (r, planes) = (Rec::new(), import(producer.export(planes)?));
        r.import(&producer.export(producer.ctx.outs()[0])?);
        let row = r.view_1d(r.import(&planes), 16, 64)?;
        let lane = persistent(&r, lane).and_then(|l| r.view_1d(l, 16, 128))?;
        let keep = r.made(Lk::Copy, Ty::F32, &[16], &[(row, Eff::In), (lane, Eff::Out)], Out::Alias(1), DstEff::Full,
                          "keep")?;
        Ok((r, [row, keep]))
    }

    /// `r`'s plan finished into `p` and placed as a finalizer places its own before it feeds: its tape resolved at the
    /// base of a host region of its need. finish's outcome, which a one-off places past (an input no launch reads),
    /// and the region
    unsafe fn in_cpu(r: &Rec, p: &mut Planned) -> (Result<Fit, String>, Rc<Region>) {
        let (fit, buf) = (r.finish(None, p), cpu(p.need()));
        p.resolve(buf.base(), None).expect("resolved");
        (fit, buf)
    }

    /// The poison's ranges, with no hip: `planned_producer`'s plan, then a one-off's and a chunk's plan of copies of 60
    /// f32 (so that a root's bytes are not its life's, 256 rounded), each finished by `ours` as compute_full_with and
    /// compute_in_into finish theirs and resolved at a made-up base: each root it owns at that base plus its Planned's
    /// offset, its Desc's bytes, by hand: three of 256 B, three of 240 B. Then a plan of two root sizes, each root's
    /// bytes at its own offset. A Planned not linked is an Err. A chunk compute_in_into ran is held in the CPU child
    /// (the_finalizers_copy_on_a_cpu_backend)
    #[test]
    fn poison_takes_the_planneds_ranges() {
        // each of `p`'s offsets, 3 of them, at `base`, of `n` bytes
        let by_hand = |p: &Planned, base: usize, n: usize| {
            assert_eq!(p.offsets().len(), 3, "three roots");
            p.offsets().iter().map(|&o| (base + o, n)).collect::<Vec<_>>()
        };
        let (producer, _) = planned_producer();
        let at = region_of(&producer).base();
        let planned = producer.planned.borrow();
        assert_eq!(ranges(&producer.ctx, &planned), Ok(by_hand(&planned, at, 256)), "the producer's");
        let be = no_device();
        for (fin, have, label) in [(Fin::ComputeFull, None, "oneoff"), (Fin::ComputeIn, Some(4096), "chunk")] {
            let ((r, _), mut p) = (copies(60, 2), Planned::default());
            assert_eq!(be.ours(&r, have, fin, label, &mut p), Ok(Ok(Fit::Fits)));
            assert_eq!(ranges(&r, &p), Err("poison: the plan is not linked".into()), "{label}");
            p.resolve(0x7000_0000, None).expect("linked");
            assert_eq!(ranges(&r, &p), Ok(by_hand(&p, 0x7000_0000, 240)), "{label}");
        }
        // two roots of two sizes, each its own bytes at its own offset: y, 64 B, past x, the larger, at 0
        let (r, mut p) = (Rec::new(), Planned::default());
        let x = r.input(Ty::F32, &[64]).expect("x");
        r.out(r.made(Lk::Copy, Ty::F32, &[16], &[(x, Eff::In)], Out::New, DstEff::Full, "y").expect("y"));
        r.finish(None, &mut p).expect("a plan");
        p.resolve(0x7000_0000, None).expect("linked");
        assert_eq!(ranges(&r, &p), Ok(vec![(0x7000_0100, 64), (0x7000_0000, 256)]), "each root's own");
    }

    /// A Rec whose i32 output is a router's ids over its input x, as lid's selection is an I32 output: x and the ids
    fn routed() -> (Rec, [Tn; 2]) {
        let r = Rec::new();
        let x = r.input(Ty::F32, &[64, 4]).expect("x");
        let router = Lk::MoeRouter { n_used: 2, clamp: 0.0, scale: 1.0 };
        let ids = r.made(router, Ty::I32, &[2, 4], &[(x, Eff::In)], Out::New, DstEff::Full, "ids").expect("ids");
        r.out_i32(ids);
        (r, [x, ids])
    }

    /// The bytes of `v`, as a feed takes them
    fn bytes(v: &[f32]) -> &[u8] { unsafe { slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) } }

    /// `v`'s f32s or i32s set at `at`, a slot in host memory, as a run's launch would leave them
    unsafe fn lay<E: Copy>(at: usize, v: &[E]) { (at as *mut E).copy_from_nonoverlapping(v.as_ptr(), v.len()) }

    /// `plan` as the last that ran in its region, where it is linked, for a test that lays its bytes by hand
    fn ran_last(plan: &Plan) { noted(plan, plan.base().expect("linked")) }

    /// Backend::read after a plan ran gives that run's bytes or an Err, not those of a plan that ran since: each in its
    /// own region, whatever ran in the other's; in an arena the last that ran there, not one moved in and not run yet,
    /// nor one with another plan after it; and so for a plan that reads another's tensors. A one-off changes nothing,
    /// and another Backend moves no plan of this one
    #[test]
    fn a_read_is_never_another_plans() {
        let be = Backend::new(false, ExecOpts::default()).expect("a CPU backend");
        let recorded = || {
            let r = Rec::new();
            let x = r.input(Ty::F32, &[64]).expect("x");
            r.out(r.view_1d(x, 64, 0).expect("x whole"));
            (r, x)
        };
        let plan = || { let (r, x) = recorded(); (be.plan_with(r).expect("a plan"), x) };
        let run = |(p, x): &(Plan, Tn), v: f32| be.run(p, &[(*x, bytes(&[v; 64]))]).map(|_| ()).expect("a run");
        let read = |(p, x): &(Plan, Tn)| be.read(p, *x).map(|v| v[0]);
        let stale = || Err("read '': not the last plan that ran: its tensors may be overwritten".to_string());
        let (mut a, mut b) = (plan(), plan());
        run(&a, 1.0);
        run(&b, 2.0);
        assert_eq!((read(&a), read(&b)), (Ok(1.0), Ok(2.0)), "each in its own region");
        let _arena = be.share(&mut [&mut a.0, &mut b.0], "x").expect("an arena");
        assert_eq!((read(&a), read(&b)), (stale(), stale()), "moved, not run");
        run(&a, 3.0);
        assert_eq!((read(&a), read(&b)), (Ok(3.0), stale()), "a ran");
        run(&b, 4.0);
        assert_eq!((read(&a), read(&b)), (stale(), Ok(4.0)), "b ran over it");
        let r = Rec::new();
        let row = r.view_1d(r.import(&a.0.export(a.1).expect("x's Import")), 16, 64).expect("a row of x");
        let c = (be.plan_nodes(r, &[row], &a.0).expect("a reader"), row);
        run(&a, 5.0);
        assert_eq!(read(&c), stale(), "the reader, not run");
        be.run(&c.0, &[]).expect("the reader's run");
        assert_eq!(read(&c), Ok(5.0), "the reader ran");
        run(&b, 6.0);
        assert_eq!(read(&c), stale(), "its producer's bytes gone");
        let (one, x) = recorded();
        be.compute_full_with(&one, &[(x, bytes(&[7.0; 64]))]).expect("a one-off");
        assert_eq!(read(&b), Ok(6.0), "a one-off since, elsewhere");
        let (mut d, other) = (plan(), Backend::new(false, ExecOpts::default()).expect("another Backend"));
        let _first = be.share(&mut [&mut d.0], "d").expect("d's arena");
        run(&d, 8.0);
        assert_eq!(read(&d), Ok(8.0), "d ran");
        assert!(other.share(&mut [&mut d.0], "d again").is_err(), "not moved by another Backend");
        assert_eq!(read(&d), Ok(8.0), "nor changed");
    }

    /// The copies at their slots, through the seam, in two regions: held_dag's plan placed in one, then moved by
    /// `place` to another: x and y fed and the output read as a run's (`feeds`, `copy_out`), and x and the output by
    /// Backend::read (`d2h`), before and after the move; a one-off's plan in the Backend's `held`, whose input pos no
    /// launch reads, x fed and its output read by `copies`, its f32s; then a chunk's refilled in place; a router's ids
    /// by `copies`, i32s; an ordered plan's import and its row 64 bytes in, linked at the producer's base as plan_nodes
    /// links them, read whole by Backend::read, the producer's planes and a row of them. Refused: an output fed, an
    /// input read and the ids read as f32, not the plan's copies; a strided view of x by Backend::read, under a read's
    /// rule; pos fed and an input a byte short, by `feeds` and by the slot in the same words; copy_out's with no slice
    /// for its output. Then `child_copies`
    #[test]
    fn copies_are_at_their_slots() {
        unsafe {
            let be = no_device();
            let (r, [x, y, out]) = held_dag(&weight());
            let mut p = Planned::default();
            let (fit, a) = in_cpu(&r, &mut p);
            let mut plan = plan_at(r, Home::Own(a));
            (plan.bytes, plan.planned) = (p.need(), p.into());
            let (xs, ys, outs): (Vec<f32>, _, _) = ((0..128).map(|i| i as f32).collect(), [2.0f32; 64], [3.0f32; 64]);
            let (fives, b, mut o) = ([5.0f32; 64], cpu(plan.bytes), [0.0f32; 64]);
            for moved in [false, true] {
                if moved {
                    place(&mut [&mut plan], &b, be.opts).expect("moved");
                }
                let p = plan.planned.borrow();
                be.feeds(&p, &[(x, bytes(&xs)), (y, bytes(&ys))]).expect("fed at their slots");
                ran_last(&plan);
                assert_eq!(be.read(&plan, x), Ok(xs.clone()), "x by Backend::read, before the output may reuse it");
                lay(p.slot(Io::Read, out, 256).expect("the output's slot"), &outs);
                be.copy_out(&p, Io::Read, &mut [&mut o]).expect("read at its slot");
                assert_eq!((o, be.read(&plan, out)), (outs, Ok(outs.to_vec())), "copy_out and Backend::read");
            }
            let p = plan.planned.borrow();
            let not = |e: Result<usize, String>| e.is_err_and(|e| e.ends_with(": not the plan's"));
            let (fed, read) = (p.slot(Io::Feed, out, 256), p.slot(Io::Read, x, 512));
            assert!(fit.is_ok() && not(fed) && not(read), "an output fed, an input read");
            let halves = plan.ctx.view_2d(x, 32, 2, 256, 0).expect("x's first halves");
            let rule = "read '': F32 of ne [32, 2, 1, 1] nb [4, 256, 512, 512], not a contiguous F32";
            assert_eq!(be.read(&plan, halves), Err(rule.into()), "a read's rule");
            drop((p, b));
            let (one, [ox, _]) = copies(64, 1);
            let pos = one.input(Ty::F32, &[4]).and_then(|t| one.name(t, "pos")).expect("pos");
            let mut held = be.held.borrow_mut();
            let (fit, buf) = in_cpu(&one, &mut held);
            assert_eq!(fit, Err("plan: input pos is not reachable from any output".into()), "a one-off past it");
            let words = ["input pos is not reachable from any output", "input wants 256 B, got 255 B"];
            for ((t, n), want) in [(pos, 16), (ox, 255)].into_iter().zip(words) {
                let fed = be.feeds(&held, &[(t, &[0u8; 256][..n])]);
                assert_eq!((held.slot(Io::Feed, t, n), fed), (Err(want.into()), Err(want.into())),
                           "the same words, without the plan's name");
            }
            let (oy, none) = (one.outs()[0], be.copy_out::<f32>(&held, Io::Read, &mut []));
            assert_eq!(none, Err("0 output slices for 1 outputs".into()), "a slice for each output, before a copy");
            be.feeds(&held, &[(ox, bytes(&xs[..64]))]).expect("fed");
            let at = held.slot(Io::Feed, ox, 256).expect("x's slot");
            assert_eq!(slice::from_raw_parts(at as *const f32, 64), &xs[..64], "x fed at its slot");
            lay(held.slot(Io::Read, oy, 256).expect("the output's slot"), &fives);
            assert_eq!(be.copies::<f32>(&one, &held, Io::Read), Ok(vec![fives.to_vec()]), "a one-off's f32s");
            drop(buf);
            let (chunk, [cx, _]) = copies(64, 3);
            let (fit, buf) = in_cpu(&chunk, &mut held);
            be.feeds(&held, &[(cx, bytes(&xs[..64]))]).expect("fed");
            let at = held.slot(Io::Feed, cx, 256).expect("x's slot");
            assert_eq!(slice::from_raw_parts(at as *const f32, 64), &xs[..64], "x fed at its slot");
            lay(held.slot(Io::Read, chunk.outs()[0], 256).expect("the output's slot"), &outs);
            be.copy_out(&held, Io::Read, &mut [&mut o]).expect("read at its slot");
            assert_eq!(o, outs, "a chunk's read");
            drop(buf);
            let ((routed, [_, ids]), ints) = (routed(), [7, 0, 1, 6, 2, 5, 3, 4]);
            let got = in_cpu(&routed, &mut held);
            lay(held.slot(Io::ReadI32, ids, 32).expect("the ids' slot"), &ints);
            assert_eq!((fit, got.0), (Ok(Fit::Fits), Ok(Fit::Fits)), "the chunk's plan, the router's");
            assert_eq!(be.copies::<i32>(&routed, &held, Io::ReadI32), Ok(vec![ints.to_vec()]), "the ids, a one-off's");
            assert!(not(held.slot(Io::Read, ids, 32)), "the ids read as f32");
            drop((got.1, held));
            let (lane, (producer, planes)) = (weight(), planned_producer());
            let at: Vec<f32> = (0..64).map(|i| i as f32).collect();
            lay(producer.ctx.place(&producer.planned.borrow(), planes).expect("the planes' place").0, &at);
            let (r, nodes) = consumer(&producer, planes, &lane, |i| i).expect("the consumer");
            let import = match r.mem(nodes[0]) { Mem::View { root, .. } => root, m => panic!("the row in {m:?}") };
            let mut p = Planned::default();
            r.finish_ordered(&nodes, producer.id, &mut p).expect("its ordered plan");
            p.resolve(0, Some(region_of(&producer).base())).expect("linked");
            let mut plan = plan_at(r, reading(&producer));
            plan.planned = p.into();
            region_of(&producer).begin().done(plan.id, region_of(&producer).base());
            let want = (Ok(at.clone()), Ok(at[16..32].to_vec()));
            assert_eq!((be.read(&plan, import), be.read(&plan, nodes[0])), want, "the import, its row");
        }
        let tests = module_path!().split_once("::").map_or("", |(_, path)| path);
        let off = Command::new(read_link("/proc/self/exe").expect("the test binary"))
            .args(["--exact", &format!("{tests}::child_copies"), "--ignored", "--nocapture"]).output()
            .expect("a child");
        let (said, err) = (String::from_utf8_lossy(&off.stdout), String::from_utf8_lossy(&off.stderr));
        assert!(off.status.success() && said.contains(COPIED), "the child ended {}: {said}{err}", off.status);
    }

    /// What `child_copies` prints once its copies ran
    const COPIED: &str = "copied at their slots, held to nothing";

    /// copies_are_at_their_slots' child; in a test run that is not its child, it returns at once. held_dag's plan
    /// placed in a host region and a router's beside it, x (1s) and y fed and the output read at their slots, x read by
    /// Backend::read and the ids by `copies` from their slots
    #[test]
    #[ignore]
    fn child_copies() {
        let parent = read_link(format!("/proc/{}/exe", parent_id()));
        if !matches!((read_link("/proc/self/exe"), parent), (Ok(me), Ok(parent)) if me == parent) {
            return;
        }
        unsafe {
            let be = no_device();
            let (r, [x, y, _]) = held_dag(&weight());
            let (mut p, mut q, (routed, [_, ids])) = (Planned::default(), Planned::default(), routed());
            let bufs = [in_cpu(&r, &mut p).1, in_cpu(&routed, &mut q).1];
            let (xs, mut o) = ([1.0f32; 128], [0.0f32; 64]);
            be.feeds(&p, &[(x, bytes(&xs)), (y, bytes(&o))]).expect("fed at their slots");
            be.copy_out(&p, Io::Read, &mut [&mut o]).expect("read at its slot");
            lay(q.slot(Io::ReadI32, ids, 32).expect("the ids' slot"), &[1; 8]);
            let mut plan = bare(r);
            plan.planned = p.into();
            ran_last(&plan);
            assert_eq!(be.read(&plan, x), Ok(xs.to_vec()), "Backend::read, at x's slot");
            assert_eq!(be.copies::<i32>(&routed, &q, Io::ReadI32), Ok(vec![vec![1; 8]]), "the ids, at their slot");
            drop(bufs);
        }
        println!("{COPIED}");
    }

    /// The finalizers on a CPU backend, in a child of this test binary (RELINKS is the process's): x's rows, two
    /// outputs of a graph with no launch, which the seam runs, x's bytes joined (a row in the other's slice shows), run
    /// by run_into, read by Backend::read, run by compute_full_with and, in a reserved scratch, by compute_in_into, by
    /// their copies through the seam, then again other bytes. A chunk's poison ranges where it ran, by hand (`ranges`;
    /// a one-off's buffer is freed as it returns). After each run_into its region notes its plan's id and the base it
    /// ran at, and RELINKS each run's plan compared and none relinked
    #[test]
    fn the_finalizers_copy_on_a_cpu_backend() {
        let tests = module_path!().split_once("::").map_or("", |(_, path)| path);
        let out = Command::new(read_link("/proc/self/exe").expect("the test binary"))
            .args(["--exact", &format!("{tests}::child_finalizers_copy"), "--ignored", "--nocapture"]).output()
            .expect("a child");
        let (said, err) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success() && said.contains(FINALIZED), "the child ended {}: {said}{err}", out.status);
    }

    /// What `child_finalizers_copy` prints once its runs held
    const FINALIZED: &str = "the finalizers copied by the recorder's";

    /// the_finalizers_copy_on_a_cpu_backend's child; in a test run that is not its child, it returns at once
    #[test]
    #[ignore]
    fn child_finalizers_copy() {
        let parent = read_link(format!("/proc/{}/exe", parent_id()));
        if !matches!((read_link("/proc/self/exe"), parent), (Ok(me), Ok(parent)) if me == parent) {
            return;
        }
        let be = Backend::new(false, ExecOpts::default()).expect("a CPU backend");
        let rec = || {
            let r = Rec::new();
            let x = r.input(Ty::F32, &[64, 2]).and_then(|t| r.name(t, "x")).expect("x");
            for at in [0, 256] { r.out(r.view_2d(x, 64, 1, 256, at).expect("a row of x")); }
            (r, x)
        };
        // `xs` fed and read back: by run_into and Backend::read of its plan, a one-off and a chunk, each of its own Rec
        let runs = |be: &Backend, xs: &[f32]| -> Result<Vec<Vec<f32>>, String> {
            let ((r, x), [mut a, mut b], [mut c, mut d]) = (rec(), [[0.0f32; 64]; 2], [[0.0f32; 64]; 2]);
            let plan = be.plan_with(r)?;
            be.run_into(&plan, &[(x, bytes(xs))], &mut [&mut a, &mut b])?;
            assert_eq!(region_of(&plan).ran(), Some((plan.id, region_of(&plan).base())));
            let read: Vec<_> = plan.ctx.outs().iter().map(|&t| be.read(&plan, t)).collect::<Result<_, _>>()?;
            let ((r, x), mut got) = (rec(), vec![[a, b].concat(), read.concat()]);
            got.push(be.compute_full_with(&r, &[(x, bytes(xs))])?.0.concat());
            let s = be.reserve(&rec().0)?;
            let (r, x) = rec();
            be.compute_in_into(&s, &r, &[(x, bytes(xs))], &mut [&mut c, &mut d])?.map_err(|e| e.to_string())?;
            // the chunk's poison ranges where it ran: x, its one root, at the scratch's base
            let at = s.buf.base();
            assert_eq!(ranges(&r, &be.held.borrow()), Ok(vec![(at, 512)]));
            got.push([c, d].concat());
            Ok(got)
        };
        let (xs, nx): (Vec<_>, Vec<_>) = ((0..128).map(|i| i as f32).collect(), (0..128).map(|i| -i as f32).collect());
        let relinked = relinks();
        let relinks_since = || -> Vec<[u64; 2]> {
            relinks().iter().zip(relinked).map(|((_, n), (_, m))| [n[0] - m[0], n[1] - m[1]]).collect()
        };
        let want = (Ok(vec![xs.clone(); 4]), Ok(vec![nx.clone(); 4]));
        assert_eq!((runs(&be, &xs), runs(&be, &nx)), want, "x's bytes, then other bytes");
        assert_eq!(relinks_since(), vec![[0, 2], [0, 0]], "each run's plan compared, none relinked");
        println!("{FINALIZED}");
    }

    /// A tensor of a plan's Rec where its bytes lie (`Plan::root_of`), as a debug read gathers a strided view from its
    /// root: a view of an import (`consumer`'s row, 64 bytes into the producer's planes) the import, its offset and its
    /// own Desc; a strided view of a root, as a rollback takes the rows of conv_in it keeps, in its second row, the
    /// root at the row's offset past its first tap, its own strides; a root, itself at 0
    #[test]
    fn a_view_lies_in_its_root() {
        let (lane, (producer, planes)) = (weight(), planned_producer());
        let (r, [row, _]) = consumer(&producer, planes, &lane, |i| i).expect("the consumer");
        let conv_in = r.leaf(Ty::F32, &[4, 5, 2]).expect("conv_in");
        let keep = r.view_3d(conv_in, [3, 5, 1], 16, 80, 84).expect("the window");
        let import = match r.mem(row) { Mem::View { root, .. } => root, m => panic!("the row in {m:?}") };
        let plan = plan_at(r, reading(&producer));
        assert_eq!(plan.root_of(row), (import, 64, plan.ctx.d(row)), "a view of an import");
        assert_eq!(plan.root_of(keep), (conv_in, 84, plan.ctx.d(keep)));
        assert_eq!(plan.ctx.d(keep).nb, [4, 16, 80, 80], "the window's strides");
        assert_eq!(plan.root_of(conv_in), (conv_in, 0, plan.ctx.d(conv_in)), "a root");
    }

    /// A Rec of an input of `n` f32 and its output, all of it: no launch, so that it runs on the host
    fn whole(n: i64) -> (Rec, Tn) {
        let r = Rec::new();
        let x = r.input(Ty::F32, &[n]).expect("x");
        r.out(r.reshape(x, &[n]).expect("all of x"));
        (r, x)
    }

    /// A region notes the plan that ran last in it and the base its bytes lay at (`Region::ran`): after a run, and no
    /// plan from a run's begin on, so after one that fails at its feed or at a launch; none after a chunk that ran, was
    /// refused as too large or failed, and none after a move in, but as before after a refused one. A one-off, in a
    /// region of its own, and a run elsewhere change nothing. A plan that reads another's (a rollback, a restore) runs
    /// only where its producer is that plan, wherever it was before; Backend::read reads that plan alone. The note is
    /// written in two places, a run's token and `overwritten`, and the token is used up on the line after the tape's
    /// run
    #[test]
    fn a_region_notes_its_last_plan() {
        let be = Backend::new(false, ExecOpts::default()).expect("a CPU backend");
        let made = || {
            let (r, x) = whole(64);
            (be.plan_with(r).expect("a plan"), x)
        };
        let reader = |p: &Plan| be.plan_nodes(Rec::new(), &[], p).expect("a reader");
        let run = |p: &Plan, x, v: f32| be.run_into(p, &[(x, bytes(&[v; 64]))], &mut [&mut [0.0; 64]]);
        let third = Err("a plan that reads another plan's tensors ran after a third graph: they may be overwritten"
            .to_string());
        let old = |what: Result<Vec<f32>, String>| what.is_err_and(|e| e.contains("not the last plan that ran"));
        let ((mut a, x), (mut b, y)) = (made(), made());
        let mut ra = reader(&a);
        assert!(old(be.read(&a, x)) && be.run_into(&ra, &[], &mut []) == third, "a plan that never ran");
        let at = |p: &Plan| region_of(p).base();
        assert_eq!((run(&a, x, 1.0), region_of(&a).ran()), (Ok(()), Some((a.id, at(&a)))), "after its run");
        // elsewhere: another plan's region, a one-off
        assert_eq!(run(&b, y, 2.0), Ok(()));
        let (r, z) = whole(64);
        assert_eq!(be.compute_full_with(&r, &[(z, bytes(&[3.0; 64]))]).map(|_| ()), Ok(()));
        assert_eq!(be.read(&a, x), Ok(vec![1.0; 64]), "after a run and a one-off elsewhere");
        assert_eq!(be.run_into(&ra, &[], &mut []), Ok(()));
        assert_eq!(region_of(&a).ran(), Some((ra.id, at(&a))), "its reader, at its producer's base");
        assert!(old(be.read(&a, x)) && be.run_into(&ra, &[], &mut []) == third, "after its reader");
        // failed at the feed, then at a launch
        for (p, x, launch) in [(&a, x, false), (&a, x, true)] {
            assert_eq!(run(p, x, 1.0), Ok(()));
            let failed = if launch {
                let (r, [w, _]) = copies(16, 1);
                let l = plan_at(r, Home::Own(Rc::clone(region_of(p))));
                l.ctx.finish(None, &mut l.planned.borrow_mut()).expect("a plan");
                be.run_into(&l, &[(w, &[0; 64])], &mut [&mut [0.0; 16]])
            } else {
                be.run_into(p, &[(x, &[0; 3])], &mut [&mut [0.0; 64]])
            };
            assert_eq!(failed, Err(if launch { LOOPED } else { "input wants 256 B, got 3 B" }.into()));
            assert_eq!(region_of(p).ran(), None, "no plan after a failed run, at a launch: {launch}");
            assert!(old(be.read(p, x)) && be.run_into(&ra, &[], &mut []) == third);
        }
        // moves: refused, nothing changed; done, no plan until one runs there
        assert_eq!(run(&a, x, 1.0), Ok(()));
        assert!(be.share(&mut [&mut a], "without its reader").is_err());
        assert_eq!(be.read(&a, x), Ok(vec![1.0; 64]), "after a refused move");
        let arena = be.share(&mut [&mut a, &mut ra], "arena").expect("moved");
        assert!(old(be.read(&a, x)) && be.run_into(&ra, &[], &mut []) == third, "after the move");
        assert_eq!((run(&a, x, 1.0), be.read(&a, x)), (Ok(()), Ok(vec![1.0; 64])));
        be.join(&arena, &mut [&mut b]).expect("joined");
        assert_eq!(arena.buf.ran(), None, "after another plan moved in");
        assert_eq!((run(&a, x, 1.0), run(&b, y, 2.0)), (Ok(()), Ok(())));
        assert!(old(be.read(&a, x)) && be.run_into(&ra, &[], &mut []) == third, "after another plan there");
        assert_eq!(be.read(&b, y), Ok(vec![2.0; 64]));
        // chunks in the scratch its plans live in
        let s = be.reserve(&whole(64).0).expect("a scratch");
        for (n, bytes_fed, want) in [(64, 256, Ok(Ok(()))), (64, 3, Err("input wants 256 B, got 3 B".to_string())),
                                     (4096, 4 << 12, Ok(Err(Short { need: 4 << 12, have: s.bytes() })))] {
            be.place_in(&s, &mut [&mut b]).expect("placed");
            assert_eq!(run(&b, y, 2.0), Ok(()));
            let (r, z) = whole(n);
            let (fed, mut o) = (vec![0u8; bytes_fed], vec![0.0; n as usize]);
            assert_eq!(be.compute_in_into(&s, &r, &[(z, &fed)], &mut [&mut o]), want);
            assert_eq!((s.buf.ran(), old(be.read(&b, y))), (None, true), "after a chunk: {want:?}");
        }
        let [mem, code] = [include_str!("mem.rs"), include_str!("plan.rs")].map(|t| non_test(t).expect("the code"));
        assert_eq!((mem.matches("ran.set(").count(), mem.matches("Running(self)").count()), (2, 1), "its writes");
        let done = "self.run_tape(&plan.ctx, &plan.planned.borrow(), &plan.label)?;\n            run.done(";
        assert_eq!((code.matches("run.done(").count(), code.matches(done).count()), (1, 1), "after the tape's run");
    }

    /// Memory lives as long as someone may reach it, whatever goes first. An arena and a scratch dropped before a plan
    /// in it: the plan runs and is read. A producer dropped before its reader: the reader is refused, by a run and by a
    /// read, unless an arena keeps the bytes, where it still runs. A reader dropped: its producer moves alone again.
    /// `release` frees an arena or a scratch no plan is in, readers or not, and is else an Err that names it, counts
    /// the plans and gives it back; given up after that, its memory goes with the last plan
    #[test]
    fn memory_outlives_its_last_holder() {
        let be = Backend::new(false, ExecOpts::default()).expect("a CPU backend");
        let made = || {
            let (r, x) = whole(64);
            (be.plan_with(r).expect("a plan"), x)
        };
        let reader = |p: &Plan| be.plan_nodes(Rec::new(), &[], p).expect("a reader");
        let runs = |p: &Plan, x, v: f32| {
            be.run_into(p, &[(x, bytes(&[v; 64]))], &mut [&mut [0.0; 64]])?;
            be.read(p, x)
        };
        let live = |region: &Weak<Region>| region.strong_count() > 0;
        let ((mut a, x), (mut b, y), (mut c, z)) = (made(), made(), made());
        let own = Rc::downgrade(region_of(&a));
        let arena = be.share(&mut [&mut a, &mut b], "an arena").expect("shared");
        let at = Rc::downgrade(&arena.buf);
        assert!(!live(&own) && live(&at), "a's own region freed by its move");
        drop(arena);
        assert_eq!((runs(&a, x, 1.0), runs(&b, y, 2.0)), (Ok(vec![1.0; 64]), Ok(vec![2.0; 64])), "the arena dropped");
        drop(b);
        assert_eq!((runs(&a, x, 3.0), live(&at)), (Ok(vec![3.0; 64]), true), "and one plan");
        drop(a);
        assert!(!live(&at), "freed with its last plan");
        let s = be.reserve(&whole(64).0).expect("a scratch");
        let at = Rc::downgrade(&s.buf);
        be.place_in(&s, &mut [&mut c]).expect("placed");
        assert_eq!(runs(&c, z, 4.0), Ok(vec![4.0; 64]));
        drop(s);
        assert_eq!((be.read(&c, z), live(&at)), (Ok(vec![4.0; 64]), true), "the scratch dropped");
        // readers
        let gone = |r: &Plan| {
            let e = " '': the plan it reads is gone, and its memory";
            assert_eq!(be.run_into(r, &[], &mut []), Err(format!("run_into{e}")));
            assert_eq!(be.read(r, Tn::default()), Err(format!("read{e}")));
        };
        let rc = reader(&c);
        assert_eq!((c.readers(), be.run_into(&rc, &[], &mut [])), (1, Ok(())));
        drop(c);
        gone(&rc);
        let (mut a, x) = made();
        let ra = reader(&a);
        assert!(be.share(&mut [&mut a], "without its reader").is_err());
        drop(ra);
        let arena = be.share(&mut [&mut a], "alone").expect("its reader gone, it moves alone");
        let ra = reader(&a);
        runs(&a, x, 1.0).expect("a run");
        drop(a);
        assert_eq!(be.run_into(&ra, &[], &mut []), Ok(()), "its producer gone, the bytes there and the last run's");
        // release: with a reader alone, with a plan, tried again, and given up
        let at = Rc::downgrade(&arena.buf);
        assert!(arena.release().is_ok() && !live(&at), "a reader holds nothing");
        gone(&ra);
        let ((mut a, _), (mut b, y)) = (made(), made());
        let arena = be.share(&mut [&mut a, &mut b], "held").expect("shared");
        let (at, base, n) = (Rc::downgrade(&arena.buf), arena.buf.base(), arena.bytes());
        let Err(Unreleased::Held { owner, why }) = arena.release() else { panic!("released under two plans") };
        assert_eq!(why, "release 'held': its 0 KiB are held by others too, 2 of them");
        assert_eq!((owner.buf.base(), owner.bytes(), live(&at)), (base, n, true), "the same arena");
        drop(a);
        let e = owner.release().expect_err("one plan left");
        assert_eq!(e.to_string(), "release 'held': its 0 KiB are held by others too, 1 of them");
        drop(e);
        assert_eq!((runs(&b, y, 5.0), live(&at)), (Ok(vec![5.0; 64]), true), "given up, its plan runs");
        drop(b);
        assert!(!live(&at), "freed with the last plan");
        let (s, (mut d, _)) = (be.reserve(&whole(64).0).expect("a scratch"), made());
        let at = Rc::downgrade(&s.buf);
        be.place_in(&s, &mut [&mut d]).expect("placed");
        let Err(Unreleased::Held { owner, .. }) = s.release() else { panic!("released under a plan") };
        drop(d);
        assert!(owner.release().is_ok() && !live(&at), "a scratch, once its plan is gone");
    }

    /// Thousands of calls in a random order, shift mode off and on, on host memory: plans made, run, read, moved, read
    /// by a rollback and dropped, runs that fail, chunks, one-offs, arenas and scratches given up or released, and
    /// another Backend's tries. A model holds for each region who ran last in it and with which value, and says of each
    /// call whether it is an Err; what a call reads is the model's value. So none of these calls, whose runs feed every
    /// input, gives a plan the bytes of another. Seeded, so that a failure comes again
    #[test]
    fn random_calls_follow_the_model() {
        /// A plan by the model: its input, how many f32 that holds, the plan it reads, its region
        struct Is { plan: Plan, x: Tn, n: usize, reads: Option<usize>, at: usize }
        /// Who holds a region beside its plans
        enum Holds { Arena(Arena), Scratch(Scratch) }
        impl Holds {
            fn bytes(&self) -> usize { match self { Holds::Arena(a) => a.bytes(), Holds::Scratch(s) => s.bytes() } }
        }
        let mut seen = BTreeMap::new();
        for seed in 1..=24u64 {
            let shift = if seed % 2 == 0 { Shift::On { fault: false } } else { Shift::Off };
            let new = |shift| Backend::new(false, ExecOpts { shift, ..ExecOpts::default() }).expect("a CPU backend");
            let (be, other) = (new(shift), new(Shift::Off));
            // the plans by number; the regions' holders by the region's number; each region's last plan and its value
            let mut plans: BTreeMap<usize, Is> = BTreeMap::new();
            let mut held: BTreeMap<usize, Holds> = BTreeMap::new();
            let mut last: Vec<Option<(usize, f32)>> = Vec::new();
            let (mut state, mut made) = (seed.wrapping_mul(0x9E37_79B9_7F4A_7C15), 0);
            let mut roll = |n: usize| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 33) as usize % n
            };
            for step in 0..600 {
                let v = step as f32 + 1.0;
                let size = [16, 64, 200][roll(3)];
                let some = |k: usize, of: Vec<usize>| (!of.is_empty()).then(|| of[k % of.len()]);
                let any = some(roll(1 << 20), plans.keys().copied().collect());
                let owner = some(roll(1 << 20), held.keys().copied().collect());
                let lives = |at: usize, plans: &BTreeMap<usize, Is>, held: &BTreeMap<usize, Holds>| {
                    held.contains_key(&at) || plans.values().any(|p| p.at == at && p.reads.is_none())
                };
                let act = roll(20);
                let (what, went) = match (act, any, owner) {
                    (0..=2, ..) if plans.len() < 12 => {
                        let (r, x) = whole(size as i64);
                        let plan = be.plan_with(r).expect("a plan");
                        plans.insert(made, Is { plan, x, n: size, reads: None, at: last.len() });
                        (made, last) = (made + 1, [last, vec![None]].concat());
                        ("made", true)
                    }
                    (3 | 4, Some(k), _) if plans.len() < 12 => {
                        let p = &plans[&k];
                        let r = Rec::new();
                        let x = p.reads.is_none().then(|| r.import(&p.plan.export(p.x).expect("x's Import")));
                        let got = be.plan_nodes(r, &[], &p.plan);
                        assert_eq!(got.is_ok(), x.is_some(), "seed {seed}, step {step}: a reader of {k}");
                        let (Ok(plan), Some(x)) = (got, x) else { continue };
                        let is = Is { plan, x, n: p.n, reads: Some(k), at: p.at };
                        plans.insert(made, is);
                        made += 1;
                        ("a reader made", true)
                    }
                    (5..=8, Some(k), _) => {
                        let p = &plans[&k];
                        let (fed, mut out) = (vec![v; p.n], vec![0.0; p.n]);
                        let short = p.reads.is_none() && roll(6) == 0;
                        let fed = if short { &fed[1..] } else { &fed[..] };
                        let (got, fine) = match p.reads {
                            None => (be.run_into(&p.plan, &[(p.x, bytes(fed))], &mut [&mut out]), !short),
                            Some(of) => {
                                let follows = lives(p.at, &plans, &held) && last[p.at].is_some_and(|(id, _)| id == of);
                                (be.run_into(&p.plan, &[], &mut []), follows)
                            }
                        };
                        assert_eq!(got.is_ok(), fine, "seed {seed}, step {step}: a run of {k}: {got:?}");
                        match (p.reads, fine) {
                            (None, true) => {
                                assert_eq!(out, vec![v; p.n], "seed {seed}, step {step}: its output");
                                last[p.at] = Some((k, v));
                            }
                            (None, false) => last[p.at] = None,
                            // the bytes are its producer's still
                            (Some(_), true) => last[p.at] = last[p.at].map(|(_, v)| (k, v)),
                            (Some(_), false) => {}
                        }
                        (if p.reads.is_some() { "a reader run" } else { "run" }, fine)
                    }
                    (9..=11, Some(k), _) => {
                        let p = &plans[&k];
                        let ran = last[p.at].filter(|&(id, _)| id == k && lives(p.at, &plans, &held));
                        let got = be.read(&p.plan, p.x);
                        assert_eq!(got.as_ref().ok(), ran.map(|(_, v)| vec![v; p.n]).as_ref(),
                                   "seed {seed}, step {step}: a read of {k}: {:?}", got.as_ref().err());
                        (if p.reads.is_some() { "a reader read" } else { "read" }, got.is_ok())
                    }
                    (12 | 13, Some(k), _) => {
                        // two plans or one, with their readers, or without one of them
                        let two = [k, some(roll(1 << 20), plans.keys().copied().collect()).unwrap_or(k)];
                        let mut set: Vec<usize> = plans.iter().filter(|(i, p)| {
                            two.contains(i) || p.reads.is_some_and(|of| two.contains(&of))
                        }).map(|(&i, _)| i).collect();
                        if set.len() > 1 && roll(4) == 0 { set.remove(roll(set.len())); }
                        let whole = set.iter().all(|i| match plans[i].reads {
                            Some(of) => set.contains(&of),
                            None => plans.iter().all(|(j, p)| p.reads != Some(*i) || set.contains(j)),
                        });
                        let need = set.iter().map(|i| plans[i].plan.bytes()).max().unwrap_or(0);
                        let mut moving: Vec<&mut Plan> =
                            plans.iter_mut().filter(|(i, _)| set.contains(i)).map(|(_, p)| &mut p.plan).collect();
                        let into = owner.filter(|_| roll(3) > 0);
                        let (got, at, fits) = match into.map(|at| (at, &held[&at])) {
                            Some((at, h)) => {
                                let got = match h {
                                    Holds::Arena(a) => be.join(a, &mut moving),
                                    Holds::Scratch(s) => be.place_in(s, &mut moving),
                                };
                                (got, at, need <= h.bytes())
                            }
                            None => {
                                let got = be.share(&mut moving, "shared");
                                last.push(None);
                                let at = last.len() - 1;
                                (got.map(|a| drop(held.insert(at, Holds::Arena(a)))), at, need > 0)
                            }
                        };
                        let fine = fits && whole;
                        assert_eq!(got.is_ok(), fine, "seed {seed}, step {step}: a move of {set:?}: {got:?}");
                        if fine {
                            last[at] = None;
                            for i in set { plans.get_mut(&i).expect("there").at = at; }
                        }
                        ("moved", fine)
                    }
                    (14, ..) => {
                        let (r, x) = whole(size as i64);
                        let got = be.compute_full_with(&r, &[(x, bytes(&vec![v; size]))]).map(|(f, _)| f);
                        assert_eq!(got, Ok(vec![vec![v; size]]), "seed {seed}, step {step}: a one-off");
                        ("a one-off", true)
                    }
                    (15, _, Some(at)) => match &held[&at] {
                        Holds::Scratch(s) => {
                            let ((r, x), mut out) = (whole(size as i64), vec![0.0; size]);
                            let got = be.compute_in_into(s, &r, &[(x, bytes(&vec![v; size]))], &mut [&mut out]);
                            let fits = size * 4 <= s.bytes();
                            assert_eq!(got.map(|g| g.is_ok()), Ok(fits), "seed {seed}, step {step}: a chunk");
                            assert!(!fits || out == vec![v; size], "seed {seed}, step {step}: its output");
                            last[at] = None;
                            ("a chunk", fits)
                        }
                        Holds::Arena(_) => continue,
                    },
                    (16, ..) if held.len() < 4 => {
                        let s = be.reserve(&whole(size as i64).0).expect("a scratch");
                        held.insert(last.len(), Holds::Scratch(s));
                        last.push(None);
                        ("reserved", true)
                    }
                    (17, Some(k), _) => { drop(plans.remove(&k)); ("dropped", true) }
                    (18, _, Some(at)) => {
                        let alone = !plans.values().any(|p| p.at == at && p.reads.is_none());
                        let holds = held.remove(&at).expect("there");
                        if roll(2) == 0 { ("given up", alone) } else {
                            let back = match holds {
                                Holds::Arena(a) => a.release().map_err(|e| e.map(Holds::Arena)),
                                Holds::Scratch(s) => s.release().map_err(|e| e.map(Holds::Scratch)),
                            };
                            assert_eq!(back.is_ok(), alone, "seed {seed}, step {step}: a release of {at}: {back:?}");
                            if let Err(Unreleased::Held { owner, .. }) = back { held.insert(at, owner); }
                            ("released", alone)
                        }
                    }
                    (19, Some(k), _) => {
                        let p = &plans[&k];
                        let got = [other.read(&p.plan, p.x).map(drop), other.run_into(&p.plan, &[], &mut []),
                                   other.plan_nodes(Rec::new(), &[], &p.plan).map(drop)];
                        assert!(got.iter().all(Result::is_err), "seed {seed}, step {step}: another Backend: {got:?}");
                        ("another Backend's", false)
                    }
                    _ => continue,
                };
                *seen.entry((what, went)).or_insert(0usize) += 1;
            }
            // the Backend first, then the rest in the maps' order
            drop(be);
        }
        let both = ["a reader run", "run", "a reader read", "read", "moved", "a chunk", "given up", "released"];
        let rare: Vec<_> = both.iter().flat_map(|&w| [(w, true), (w, false)])
            .filter(|k| seen.get(k).is_none_or(|&n| n < 20)).collect();
        assert!(rare.is_empty(), "too few of {rare:?} in {seen:?}");
        println!("{seen:?}");
    }

    /// A move whose second producer cannot be linked at the new place, which no call reaches: its own bytes would meet
    /// a persistent tensor there, held by hand. All the plans are at home in the new region then, the readers too, and
    /// each is linked there or, the second, nowhere: the others run as before, and it is linked at its next run once
    /// it can be, and comes to its launch. In shift mode, whose fill goes where a plan was linked, and off
    #[test]
    fn a_move_that_fails_leaves_no_plan_behind() {
        for shift in [Shift::Off, Shift::On { fault: false }] {
            let be = Backend::new(false, ExecOpts { shift, ..ExecOpts::default() }).expect("a CPU backend");
            let run = |p: &Plan, x, v: f32| be.run_into(p, &[(x, bytes(&[v; 64]))], &mut [&mut [0.0; 64]]);
            let made = || { let (r, x) = whole(64); (be.plan_with(r).expect("a plan"), x) };
            let s = be.reserve(&whole(1024).0).expect("a scratch");
            let (d, at) = (Desc::new(Ty::F32, &[16]), addr(s.buf.base()));
            let met = Ext::fixture(ExtKey(7), d, at, Name::new("e"));
            let (r, z) = whole(64);
            let src = [(r.external(&met), Eff::In)];
            r.out(r.made(Lk::Copy, Ty::F32, &[16], &src, Out::New, DstEff::Full, "y").expect("y"));
            let mut b = be.plan_with(r).expect("a plan");
            b.planned.get_mut().checked = true;
            let ((mut a, x), (mut c, y)) = (made(), made());
            let mut ra = be.plan_nodes(Rec::new(), &[], &a).expect("a reader");
            for (p, x) in [(&a, x), (&c, y)] { assert_eq!(run(p, x, 1.0), Ok(())); }
            let old = Rc::downgrade(region_of(&c));
            let e = be.place_in(&s, &mut [&mut a, &mut b, &mut ra, &mut c]).expect_err("b's bytes would meet e's");
            assert!(e.contains("tape tensor"), "{e}");
            assert!([&a, &b, &c].iter().all(|p| Rc::ptr_eq(region_of(p), &s.buf)), "all at home there");
            let there = Some(s.buf.base());
            assert_eq!([&a, &b, &c].map(|p| p.base()), [there, None, there], "linked there, or nowhere");
            assert_eq!(ra.planned.borrow().at(), Some((0, there)), "and the reader");
            assert_eq!((old.strong_count(), s.buf.ran()), (0, None), "their own regions freed, no plan noted");
            assert!(be.run_into(&ra, &[], &mut []).is_err() && be.read(&a, x).is_err(), "nothing ran there");
            assert_eq!((run(&a, x, 2.0), be.run_into(&ra, &[], &mut [])), (Ok(()), Ok(())));
            assert_eq!((run(&c, y, 3.0), be.read(&c, y)), (Ok(()), Ok(vec![3.0; 64])));
            let two = |b: &Plan| be.run_into(b, &[(z, bytes(&[4.0; 64]))], &mut [&mut [0.0; 64], &mut [0.0; 16]]);
            // a step along, in shift mode, nothing meets
            let refused = two(&b).is_err_and(|e| e.contains("relink"));
            assert!(refused || shift != Shift::Off, "not linked over it at its run either");
            b.planned.get_mut().checked = false;
            assert_eq!(two(&b), Err(LOOPED.into()), "linked at its run, which comes to its launch");
        }
    }

    /// A region and the plans in it are for the Backend that made them, which alone knows its slack, its checks and its
    /// shift: another's run, read, reader, move, join and chunk are each an Err, and change nothing
    #[test]
    fn a_region_is_for_one_backend() {
        let on = |shift| Backend::new(false, ExecOpts { shift, ..ExecOpts::default() }).expect("a CPU backend");
        let (be, other) = (on(Shift::Off), on(Shift::On { fault: false }));
        let made = |be: &Backend| {
            let (r, x) = whole(64);
            (be.plan_with(r).expect("a plan"), x)
        };
        let ((mut a, x), (mut b, y), (mut foreign, _)) = (made(&be), made(&be), made(&other));
        let arena = be.share(&mut [&mut a], "arena").expect("shared");
        let s = be.reserve(&whole(64).0).expect("a scratch");
        be.place_in(&s, &mut [&mut b]).expect("placed");
        let reader = be.plan_nodes(Rec::new(), &[], &a).expect("a reader");
        let fed = [1.0f32; 64];
        for (p, x) in [(&a, x), (&b, y)] {
            assert_eq!(be.run_into(p, &[(x, bytes(&fed))], &mut [&mut [0.0; 64]]), Ok(()));
        }
        let (toggled, mut o) = (other.shift.get(), [0.0f32; 64]);
        let (r, z) = whole(64);
        let refused = [
            ("run_into", other.run_into(&a, &[(x, bytes(&fed))], &mut [&mut o])),
            ("run_into", other.run_into(&reader, &[], &mut [])),
            ("read", other.read(&a, x).map(drop)),
            ("plan_nodes", other.plan_nodes(Rec::new(), &[], &a).map(drop)),
            ("place", other.share(&mut [&mut b], "theirs").map(drop)),
            ("place", other.join(&arena, &mut [&mut foreign])),
            ("place", other.place_in(&s, &mut [&mut foreign])),
            ("place", be.join(&arena, &mut [&mut foreign])),
            ("compute_in_into", other.compute_in_into(&s, &r, &[(z, bytes(&fed))], &mut [&mut o]).map(drop)),
        ];
        for (what, got) in refused {
            assert!(got.as_ref().is_err_and(|e| e.starts_with(what) && e.ends_with("is another Backend's")), "{got:?}");
        }
        assert_eq!((other.shift.get(), be.read(&b, y)), (toggled, Ok(vec![1.0; 64])), "the scratch as it was");
        assert_eq!(be.run_into(&reader, &[], &mut []), Ok(()), "the arena as it was: its reader runs");
    }

    /// A reader imports from the plan it reads and no other: plan_nodes builds a rollback of the plan whose root it
    /// imports, and refuses, in imports_from's words, one whose import is another plan's (another lane's plan,
    /// of the same shape) and one whose `reads` is. In a child of this test binary, so that the child's first plan, the
    /// first in its process, holds that no plan's id is 0 whatever order the tests run in. Then a producer with a
    /// Planned, moved, whose reader is linked at the base it moved to, its finish_ordered's Err the plan's. The
    /// region it moves to (`join`) notes no plan, so that a reader made after the move is refused before it runs
    #[test]
    fn plan_nodes_refuses_an_import_from_another_plan() {
        let tests = module_path!().split_once("::").map_or("", |(_, path)| path);
        let out = Command::new(read_link("/proc/self/exe").expect("the test binary"))
            .args(["--exact", &format!("{tests}::child_imports"), "--ignored", "--nocapture"]).output()
            .expect("a child");
        let (said, err) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success() && said.contains(IMPORTS), "the child ended {}: {said}{err}", out.status);
    }

    /// What `child_imports` prints once its plans held
    const IMPORTS: &str = "imports held";

    /// plan_nodes_refuses_an_import_from_another_plan's child; in a test run that is not its child (whose parent runs
    /// another binary), it returns at once. Its first plan's id is the process's first, which is not 0
    #[test]
    #[ignore]
    fn child_imports() {
        let parent = read_link(format!("/proc/{}/exe", parent_id()));
        if !matches!((read_link("/proc/self/exe"), parent), (Ok(me), Ok(parent)) if me == parent) {
            return;
        }
        assert!(bare(Rec::new()).id != PlanId::default(), "the counter's first id is 0");
        // two producers of one shape, each its root `planes`
        let ([(a, ta), (b, tb)], be) = ([planned_producer(), planned_producer()], no_device());
        // a row of `from`'s planes, imported, as a plan that reads `reads`
        let rollback = |from: &Plan, t: Tn, reads: &Plan| {
            let r = Rec::new();
            let row = from.export(t).and_then(|i| r.view_1d(r.import(&i), 16, 64))?;
            be.plan_nodes(r, &[row], reads).map(|p| p.reads())
        };
        let refused = |from: &Plan, reads: &Plan| {
            Err(format!("plan_nodes: planes is plan {:?}'s, and the plan reads {:?}", from.id, reads.id))
        };
        assert_eq!(rollback(&a, ta, &a), Ok(Some(a.id)), "a's import, reading a");
        assert_eq!(rollback(&b, tb, &a), refused(&b, &a), "b's import, reading a");
        assert_eq!(rollback(&a, ta, &b), refused(&a, &b), "a's import, reading b");
        // a Planned's reader, its producer moved before its readers are built (`place`), linked at the base it moved
        // to; finish_ordered's Err the plan's own
        let (mut p, planes) = planned_producer();
        let (lane, arena) = (weight(), Arena { buf: cpu(p.bytes()), slack: 0 });
        ran_last(&p);
        be.join(&arena, &mut [&mut p]).expect("moved");
        let base = arena.buf.base();
        assert_eq!((p.base(), arena.buf.ran()), (Some(base), None), "the producer's base, where it moved");
        let (r, nodes) = consumer(&p, planes, &lane, |i| i).expect("the consumer");
        let reader = be.plan_nodes(r, &nodes, &p).expect("a reader made after the move");
        let row = base + p.export(planes).expect("the planes").offs + 64;
        let tape = reader.planned.borrow();
        assert!(tape.tape().tensors.iter().any(|x| x.t.data as usize == row), "linked where it moved");
        drop(tape);
        let refused = "a plan that reads another plan's tensors ran after a third graph: they may be overwritten";
        assert_eq!(be.run_into(&reader, &[], &mut []), Err(refused.into()), "the reader refused after the move");
        let ours = "finish_ordered: s has no data: its root is a plan's own (plan_nodes' Err)";
        let r = Rec::new();
        let s = r.leaf(Ty::F32, &[64]).and_then(|t| r.name(t, "s")).expect("s");
        assert_eq!(be.plan_nodes(r, &[s], &p).err().as_deref(), Some(ours), "a leaf a plan owns");
        println!("{IMPORTS}");
    }

    /// Made and ordered plans, in a child of this test binary, whose stderr the parent reads, with the allocation log
    /// and census on (`ExecOpts`): on a CPU backend, plan_with's plan a buffer of its need of its own, linked there; an
    /// unread input refused in finish's words; plan_within's plan, and its refusal a byte short; with no limit, and
    /// under usize::MAX, it plans as plan_with, no line of the allocation log its own; and plan_nodes' plan of a
    /// producer's import, nothing allocated, linked at the producer's base. Each census and allocation log line up to
    /// the child's marker has the walk's count.
    ///
    /// Then a made plan moved again by its Planned, the moved plans' own regions freed, fed and read at its slots
    /// through the seam, its poison ranges another plan's of the recording but for their base, its launches refused by
    /// the seam; exported under ExtKey::import's key, its Errs export's; and read by an ordered plan, after which it
    /// moves only with it, linked at its base, Backend::read reading its row there, the planes' bytes; an ordered plan
    /// of a node its plan owns refused in finish_ordered's words, and one of a producer not linked, placed nowhere,
    /// which exports none. Unnamed roots exported under ggml's walk names (`graph_name`), a plan with no output not
    /// moved, and a Within past its root's life refused by finish's lives check in ours' words
    #[test]
    fn made_and_ordered_plans_plan_alone() {
        let tests = module_path!().split_once("::").map_or("", |(_, path)| path);
        let out = Command::new(read_link("/proc/self/exe").expect("the test binary"))
            .args(["--exact", &format!("{tests}::child_plans_alone"), "--ignored", "--nocapture"]).output()
            .expect("a child");
        let (said, err) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success() && said.contains(PLANS_ALONE), "the child ended {}: {said}{err}", out.status);
        let counted = &err[..err.find(COUNTED).expect("the child's marker")];
        let lines = |prefix: &str| counted.lines().filter(|l| l.starts_with(prefix)).collect::<Vec<_>>();
        // two plan_with, an unread input's, four plan_within (a byte short, at the need, two with no limit it reaches),
        // then plan_nodes'
        let census = [vec!["census: 3 nodes"; 7], vec!["census: 2 nodes"]].concat();
        assert_eq!(lines("census: "), census, "census's lines");
        let layout = "  plan: inspiral's layout 0 MiB for 3 nodes";
        assert_eq!(lines("  plan: inspiral's layout "), [layout; 2], "plan_with's");
        assert_eq!(lines("  plan_nodes: "), ["  plan_nodes: 2 nodes placed"], "plan_nodes'");
    }

    /// What `child_plans_alone` prints once its plans held, and on stderr once its counted lines are made
    const PLANS_ALONE: &str = "the made and ordered plans planned";
    const COUNTED: &str = "child_plans_alone: the counted lines end";

    /// made_and_ordered_plans_plan_alone's child; in a test run that is not its child, it returns at once
    #[test]
    #[ignore]
    fn child_plans_alone() {
        let parent = read_link(format!("/proc/{}/exe", parent_id()));
        if !matches!((read_link("/proc/self/exe"), parent), (Ok(me), Ok(parent)) if me == parent) {
            return;
        }
        corpus::keep_labels();
        let be = Backend::new(false, ExecOpts { alloc_log: true, census: true, ..ExecOpts::default() })
            .expect("a CPU backend");
        // a producer, as the plan a rollback reads is one: x, h a copy of it, and conv and planes copies of h, its
        // outputs (x read by h alone, at the first step)
        let made = |r: &Rec| {
            let copy = |s, name| {
                r.made(Lk::Copy, Ty::F32, &[64], &[(s, Eff::In)], Out::New, DstEff::Full, name).expect(name)
            };
            let x = r.input(Ty::F32, &[64]).and_then(|t| r.name(t, "x")).expect("x");
            let h = copy(x, "h");
            let (conv, planes) = (copy(h, "conv"), copy(h, "planes"));
            r.out(conv);
            r.out(planes);
            [x, planes]
        };
        let (t, f) = (Rec::new(), Rec::new());
        let ([_, planes], _) = (made(&t), made(&f));
        let (mut a, mut b) = (be.plan_with(t).expect("a plan"), be.plan_with(f).expect("another"));
        let need = b.planned.borrow().need();
        assert!(b.bytes == need && need > 0, "its need");
        assert_eq!(b.planned.borrow().base(), Some(region_of(&b).base()), "linked in its own buffer");
        let sizes = [&a, &b].map(|p| region_of(p).size());
        assert_eq!(sizes, [need; 2], "a buffer of its need, each");
        let r = Rec::new();
        let [x, ..] = made(&r);
        r.input(Ty::F32, &[4]).and_then(|t| r.name(t, "y")).expect("y");
        let refused = Some("plan: input y is not reachable from any output".to_string());
        assert_eq!(be.plan_with(r).err(), refused, "an unread input");
        // with no limit, and under one no need reaches, plan_within plans as plan_with does
        for (limit, fits) in [(Some(need - 1), Err(need)), (Some(need), Ok(need)), (None, Ok(need)),
                              (Some(usize::MAX), Ok(need))] {
            let r = Rec::new();
            made(&r);
            let within = be.plan_within(r, limit).map(|p| p.map(|p| p.bytes));
            assert_eq!(within, Ok(fits), "within {limit:?}");
        }
        let arena = be.share(&mut [&mut a, &mut b], "plan").expect("moved into one arena");
        let at = arena.buf.base();
        assert_eq!(b.planned.borrow().base(), Some(at), "moved by its Planned");
        assert!([&a, &b].iter().all(|p| Rc::ptr_eq(region_of(p), &arena.buf)), "at home there");
        let lane = weight();
        // a row of the planes copied in place into a row of the lane, as a rollback copies one
        let reader = |r: Rec, i: Import| {
            let row = r.view_1d(r.import(&i), 16, 64).expect("a row of the planes");
            let lane = persistent(&r, &lane).and_then(|l| r.view_1d(l, 16, 128)).expect("a row of the lane");
            let src = [(row, Eff::In), (lane, Eff::Out)];
            let keep = r.made(Lk::Copy, Ty::F32, &[16], &src, Out::Alias(1), DstEff::Full, "keep").expect("keep");
            (r, [row, keep])
        };
        let ia = a.export(planes).expect("the planes");
        let (r, nodes) = reader(Rec::new(), ia);
        let first = be.plan_nodes(r, &nodes, &a).expect("an ordered plan");
        assert!(first.bytes == 0 && first.reads() == Some(a.id), "nothing allocated");
        assert_eq!(first.planned.borrow().at(), Some((0, Some(at))), "linked at its producer's base");
        eprintln!("{COUNTED}");
        let other = cpu_of(be.id, need);
        unsafe { place(&mut [&mut b], &other, be.opts) }.expect("moved again");
        assert_eq!(b.planned.borrow().base(), Some(other.base()), "where it moved");
        let xs: Vec<f32> = (0..64).map(|i| i as f32).collect();
        unsafe { be.feeds(&b.planned.borrow(), &[(x, bytes(&xs))]) }.expect("fed at its slot");
        ran_last(&b);
        assert_eq!(be.read(&b, x), Ok(xs.clone()), "read back at its place");
        let (mut o, mut q) = ([0.0f32; 64], [0.0f32; 64]);
        let looped = be.run_into(&b, &[(x, bytes(&xs))], &mut [&mut o, &mut q]);
        assert_eq!(looped, Err(LOOPED.into()), "its launches, the seam's");
        let from_base = |p: &Plan, at: usize| {
            ranges(&p.ctx, &p.planned.borrow()).map(|v| v.into_iter().map(|(x, n)| (x - at, n)).collect::<Vec<_>>())
        };
        assert_eq!(from_base(&b, other.base()), from_base(&a, at), "its poison ranges its Planned's, the other's");
        let stray = b.ctx.leaf(Ty::F32, &[16]).and_then(|s| b.ctx.name(s, "stray")).expect("a leaf after its plan");
        let view = b.ctx.view_1d(planes, 16, 0).expect("a view of the planes");
        let cut = "export: x: not live to its plan's last step, after which its reader runs";
        let refused = ["export: stray: not its Planned's", "export: planes (view) is not a root this plan owns"];
        let es = [b.export(x), b.export(stray), b.export(view)].map(|e| e.err());
        assert_eq!((es, b.readers()), ([Some(cut.into()), Some(refused[0].into()), Some(refused[1].into())], 0));
        let ib = b.export(planes).expect("the planes' Import");
        let p = b.planned.get_mut();
        let offs = p.offsets()[p.owned().iter().position(|&o| o == planes).expect("its own")];
        let (d, name) = (Desc::new(Ty::F32, &[64]), Name::new("planes"));
        assert_eq!(ib, Import { from: b.id, key: ExtKey::import(b.id, planes), d, offs, name }, "by its Planned alone");
        assert_eq!((ia.offs, ia.d, ia.name, ia.from), (offs, d, name, a.id), "the other's, of its own id");
        let (r, nodes) = reader(Rec::new(), ib);
        let c = be.plan_nodes(r, &nodes, &b).expect("an ordered plan of b");
        let without = ") ('') moves with 0 of the 1 ordered plans that read it";
        let e = unsafe { place(&mut [&mut b], &other, be.opts) }.expect_err("without its reader");
        assert!(e.starts_with("place: plan PlanId(") && e.ends_with(without), "without its reader: {e}");
        let row = other.base() + offs + 64;
        let tape = c.planned.borrow();
        assert!(tape.tape().tensors.iter().any(|x| x.t.data as usize == row), "the row at its producer's base");
        drop(tape);
        // the planes' bytes written where b placed them, as its run would: the row read below is theirs from 16
        unsafe { slice::from_raw_parts_mut((other.base() + offs) as *mut f32, 64) }.copy_from_slice(&xs);
        other.begin().done(c.id, other.base());
        assert_eq!(be.read(&c, nodes[0]), Ok(xs[16..32].to_vec()),
                   "a debug read of the row, an import's view, there");
        // ordered's refusals: a node whose root is its plan's own, finish_ordered's Err; and a producer not linked,
        // placed nowhere, which exports nothing
        let r = Rec::new();
        let s = r.leaf(Ty::F32, &[64]).and_then(|t| r.name(t, "s")).expect("s");
        let own = "finish_ordered: s has no data: its root is a plan's own (plan_nodes' Err)";
        assert_eq!(be.plan_nodes(r, &[s], &b).err().as_deref(), Some(own), "a node of the plan's own");
        let r = Rec::new();
        let y = r.input(Ty::F32, &[64]).and_then(|t| r.name(t, "y")).expect("y");
        let h = plan_at(r, Home::Own(cpu_of(be.id, ALIGN)));
        assert_eq!(h.export(y).err().as_deref(), Some("export: y: not its Planned's"), "a plan with an empty Planned");
        let (d, name) = (Desc::new(Ty::F32, &[64]), Name::new("y"));
        let (r, nodes) = reader(Rec::new(), Import { from: h.id, key: ExtKey::import(h.id, y), d, offs: 0, name });
        let nowhere = "plan_nodes: its producer is placed nowhere";
        assert_eq!(be.plan_nodes(r, &nodes, &h).err().as_deref(), Some(nowhere), "a producer with no Planned");
        let r = Rec::new();
        let l = persistent(&r, &lane).expect("the lane");
        let ordered = "plan_nodes: its producer owns no bytes: it reads another plan's";
        assert_eq!(be.plan_nodes(r, &[l], &first).err().as_deref(), Some(ordered), "an ordered plan, no bytes its own");
        // a plan with no output, its root sunk: nothing to move
        let r = Rec::new();
        let x = r.input(Ty::F32, &[64]).expect("x");
        r.sink(r.made(Lk::Copy, Ty::F32, &[64], &[(x, Eff::In)], Out::New, DstEff::Full, "g").expect("g"));
        let mut plan = be.plan_with(r).expect("a plan of a sunk root");
        let still = Err("place: a hand-placed plan has nothing to move".to_string());
        assert_eq!(unsafe { place(&mut [&mut plan], &other, be.opts) }, still, "a plan with no output");
        // unnamed roots exported, as the rollbacks' planes leaf is: named as ggml's walk names them, a leaf g that a
        // copy writes in place and a copy z, the outputs' roots
        let r = Rec::new();
        let x = r.input(Ty::F32, &[64]).expect("x");
        let g = r.leaf(Ty::F32, &[64]).expect("g");
        let copy = |src: &[(Tn, Eff)], out| {
            r.made(Lk::Copy, Ty::F32, &[64], src, out, DstEff::Full, "").expect("an unnamed copy")
        };
        r.out(copy(&[(x, Eff::In), (g, Eff::Out)], Out::Alias(1)));
        let z = copy(&[(x, Eff::In)], Out::New);
        r.out(z);
        let plan = be.plan_with(r).expect("a plan of unnamed roots");
        let walked = [Ok(Name::new("leaf_1")), Ok(Name::new("node_1"))];
        assert_eq!([g, z].map(|t| plan.export(t).map(|i| i.name)), walked, "ggml's walk names");
        // finish's lives check, through ours: a Within past its root's life refused
        let cut = "): launch 0 'w' at step 0 touches 256 B at 0: owned root 0 (node 0) Life { size: 128, from: 0, \
                   to: 0 }";
        let r = Rec::new();
        let g = r.leaf(Ty::F32, &[16]).expect("g");
        r.out(r.made(Lk::Copy, Ty::F32, &[64], &[(g, Eff::Out)], Out::Within(0), DstEff::Full, "w").expect("w"));
        corpus::label!("within");
        let e = be.plan_with(r).err().expect("a Within past its root's life refused");
        assert!(e.starts_with("layout: plan_with 'within': lives: plan PlanId(") && e.ends_with(cut), "{e}");
        drop((a, b, first, c, arena, other));
        println!("{PLANS_ALONE}");
    }

    /// A plan linked again at its run, in a child of this test binary (RELINKS is the process's): on a CPU backend, a
    /// plan run where it was made relinks nothing, each run of a Planned counted. Its home moved by hand to another
    /// buffer between runs, as shift mode moves a base with no move: its next run links it there before its feed, its
    /// tape a fresh plan's of the same recording moved there, x fed at its new slot (the old one's bytes the first
    /// run's), its poison's ranges moved, its corpus record renewed, one relink counted; the run after relinks nothing.
    /// A Ref of its Planned held across its run: where nothing differs no mutable borrow and no panic; where a relink
    /// is due, refused in its words, nothing linked, then linked once the Ref is dropped.
    ///
    /// A reader of the plan linked at its base, then at the base the region notes that its producer ran at (set by
    /// hand, since no run of a plan with a launch completes on the host): nothing where it was linked, its imports
    /// where the note moved. Each run relink does not refuse ends at the seam's refusal, after its relink and its feed;
    /// no plan noted after relink's Err, RELINKS' deltas exact
    #[test]
    fn a_plan_relinks_where_its_bytes_are() {
        let tests = module_path!().split_once("::").map_or("", |(_, path)| path);
        let out = Command::new(read_link("/proc/self/exe").expect("the test binary"))
            .args(["--exact", &format!("{tests}::child_relinks"), "--ignored", "--nocapture"]).output()
            .expect("a child");
        let (said, err) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success() && said.contains(RELINKED), "the child ended {}: {said}{err}", out.status);
    }

    /// What `child_relinks` prints once its runs relinked
    const RELINKED: &str = "the plans relinked where their bytes are";

    /// a_plan_relinks_where_its_bytes_are's child; in a test run that is not its child, it returns at once
    #[test]
    #[ignore]
    fn child_relinks() {
        let parent = read_link(format!("/proc/{}/exe", parent_id()));
        if !matches!((read_link("/proc/self/exe"), parent), (Ok(me), Ok(parent)) if me == parent) {
            return;
        }
        let be = Backend::new(false, ExecOpts::default()).expect("a CPU backend");
        // child_plans_alone's producer: x, h a copy of it, and conv and planes copies of h, its outputs
        let made = |r: Rec| {
            let copy = |s, name| {
                r.made(Lk::Copy, Ty::F32, &[64], &[(s, Eff::In)], Out::New, DstEff::Full, name).expect(name)
            };
            let x = r.input(Ty::F32, &[64]).and_then(|t| r.name(t, "x")).expect("x");
            let h = copy(x, "h");
            let (conv, planes) = (copy(h, "conv"), copy(h, "planes"));
            r.out(conv);
            r.out(planes);
            (be.plan_with(r).expect("a plan"), x, planes)
        };
        let at = |p: &Plan| p.planned.borrow().at();
        let tape = |p: &Plan| -> Vec<*mut c_void> {
            p.planned.borrow().tape().tensors.iter().map(|x| x.t.data).collect()
        };
        let from = relinks();
        let counts = || -> Vec<[u64; 2]> {
            relinks().iter().zip(from).map(|((_, n), (_, m))| [0, 1].map(|k| n[k] - m[k])).collect()
        };
        let ((mut b, x, planes), mut outs) = (made(Rec::new()), [[0.0f32; 64]; 2]);
        let (xs, ys): (Vec<f32>, Vec<_>) = ((0..64).map(|i| i as f32).collect(), (0..64).map(|i| -i as f32).collect());
        let mut run = |p: &Plan, v: &[f32]| {
            let [o, q] = &mut outs;
            be.run_into(p, &[(x, bytes(v))], &mut [o, q])
        };
        let (looped, home) = (Err(LOOPED.to_string()), region_of(&b).base());
        assert_eq!(run(&b, &xs), looped, "where it was made");
        assert_eq!((counts(), at(&b)), (vec![[0, 1], [0, 0]], Some((home, None))), "run, no relink");
        // its home moved by hand, as a shift moves a base: linked there by its next run, as a fresh plan moved there
        let (other, own) = (cpu_of(be.id, b.bytes), Rc::clone(region_of(&b)));
        let (mut fresh, ..) = made(Rec::new());
        unsafe { place(&mut [&mut fresh], &other, be.opts) }.expect("a fresh plan moved there");
        let old = b.ctx.place(&b.planned.borrow(), x).expect("x's slot").0;
        b.home = Home::Own(Rc::clone(&other));
        *b.owned.get_mut() = Some(vec![(old, 256)]);
        b.dumped.set(true);
        assert_eq!(run(&b, &ys), looped, "moved by hand");
        assert_eq!((counts(), at(&b)), (vec![[1, 2], [0, 0]], Some((other.base(), None))), "relinked at its home");
        assert!(!tape(&b).is_empty() && tape(&b) == tape(&fresh), "its tape a fresh plan's there");
        assert_eq!((b.owned.borrow().clone(), b.dumped.get()), (Some(vec![(old - home + other.base(), 256)]), false),
                   "its poison's ranges moved with it, its corpus record renewed");
        noted(&b, other.base());
        assert_eq!(be.read(&b, x), Ok(ys.clone()), "x fed at its new slot");
        assert_eq!(unsafe { slice::from_raw_parts(old as *const f32, 64) }, &xs[..], "the old slot's, the first run's");
        assert_eq!((run(&b, &ys), counts()), (looped.clone(), vec![[1, 3], [0, 0]]), "linked where it is: none");
        // a Ref of its Planned across its run: no relink due, no mutable borrow; one due, refused, nothing linked
        let held = b.planned.borrow();
        assert_eq!(run(&b, &xs), looped, "a Ref held, nothing differs: no panic");
        b.home = Home::Own(own);
        noted(&b, home);
        assert_eq!(run(&b, &xs), Err("run_into '': relink: its Planned is borrowed".into()), "a Ref held, a relink");
        assert_eq!(region_of(&b).ran(), None, "no plan noted after relink's Err");
        assert_eq!((counts(), at(&b)), (vec![[1, 5], [0, 0]], Some((other.base(), None))), "nothing linked");
        drop(held);
        assert_eq!(run(&b, &xs), looped, "the Ref dropped");
        assert_eq!((counts(), at(&b)), (vec![[2, 6], [0, 0]], Some((home, None))), "relinked back home");
        // a reader of b's planes, linked at b's base, then where the region's note says b ran
        let lane = weight();
        let reader = |r: Rec, p: &Plan, planes| {
            let i = p.export(planes).expect("the planes' Import");
            let row = r.view_1d(r.import(&i), 16, 64).expect("a row of the planes");
            let lane = persistent(&r, &lane).and_then(|l| r.view_1d(l, 16, 128)).expect("a row of the lane");
            let src = [(row, Eff::In), (lane, Eff::Out)];
            let keep = r.made(Lk::Copy, Ty::F32, &[16], &src, Out::Alias(1), DstEff::Full, "keep").expect("keep");
            (be.plan_nodes(r, &[row, keep], p).expect("a reader"), i)
        };
        let (c, i) = reader(Rec::new(), &b, planes);
        let row_at = |at: usize| tape(&c).contains(&((at + i.offs + 64) as *mut c_void));
        let read = |ran| {
            noted(&b, ran);
            be.run_into(&c, &[], &mut [])
        };
        assert_eq!((at(&c), read(home), counts()), (Some((0, Some(home))), looped.clone(), vec![[2, 6], [0, 1]]),
                   "its producer ran where it was linked: no relink");
        assert_eq!((read(other.base()), counts()), (looped, vec![[2, 6], [1, 2]]), "its producer ran elsewhere");
        assert_eq!(at(&c), Some((0, Some(other.base()))), "linked there");
        assert!(row_at(other.base()) && !row_at(home), "the row where its producer ran");
        drop((b, c, fresh, other));
        println!("{RELINKED}");
    }

    /// Shift mode (`ExecOpts::shift`), in a child of this test binary, then again with its planted fault
    /// (`Shift::On`'s `fault`), in another (the counts are the process's), on a CPU backend.
    /// - The slack: a plan's own buffer, an arena and a scratch are each SHIFT more than its need, which their bytes()
    ///   leave out, so that join, place_in and a chunk's Short refuse at the need as with the mode off, and a Short
    ///   toggles nothing
    /// - Each run of a plan that reads none toggles: linked at its home one step along, then back, its old place 0xFF
    ///   and the rest of its buffer untouched, x fed at its new slot; a plan in the arena likewise there
    /// - A reader's run toggles nothing, linked where the region notes that its producer ran (set by hand: no run of
    ///   a plan with a launch completes on the host) -- under the fault left at its producer's old place, whose bytes
    ///   are now 0xFF, each skip counted
    /// - A chunk toggles and is placed one step along in the scratch, x fed there; a one-off toggles
    /// - The shift set past the slack by hand is refused at relink (its step bound) and at a chunk and a one-off (the
    ///   region check, `within`)
    /// - Each run past relink ends at the seam's refusal; the toggles, the skips and RELINKS' deltas are exact
    /// - A due relink allocates nothing, counted by lib.rs's allocator (`engine_thread`): a plan's with its poison's
    ///   ranges and without them, and a reader's; the ranges move with the plan and are a fresh `ranges` there
    /// - Two plans moved where the second's need and the slack do not fit are refused in the region check's words
    ///   before anything moves, each where it was, the first too
    #[test]
    fn a_shift_moves_every_region() {
        let tests = module_path!().split_once("::").map_or("", |(_, path)| path);
        for (fault, child) in [(false, "child_shift"), (true, "child_shift_fault")] {
            let out = Command::new(read_link("/proc/self/exe").expect("the test binary"))
                .args(["--exact", &format!("{tests}::{child}"), "--ignored", "--nocapture"]).output()
                .expect("a child");
            let (said, err) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            assert!(out.status.success() && said.contains(SHIFTED), "fault {fault}: {}: {said}{err}", out.status);
        }
    }

    /// What `child_shift` prints once every region moved
    const SHIFTED: &str = "every region shifted";

    /// a_shift_moves_every_region's child in shift mode; in a test run that is not its child, it returns at once
    #[test]
    #[ignore]
    fn child_shift() { shifted(false) }

    /// ... and in shift mode with the relink fault
    #[test]
    #[ignore]
    fn child_shift_fault() { shifted(true) }

    /// a_shift_moves_every_region's children: shift mode, the relink fault where `fault`
    fn shifted(fault: bool) {
        let parent = read_link(format!("/proc/{}/exe", parent_id()));
        if !matches!((read_link("/proc/self/exe"), parent), (Ok(me), Ok(parent)) if me == parent) {
            return;
        }
        let opts = ExecOpts { shift: Shift::On { fault }, ..ExecOpts::default() };
        let be = Backend::new(false, opts).expect("a CPU backend");
        // child_relinks' producer over n floats: x, h a copy of it, and conv and planes copies of h, its outputs
        let made = |n: i64| {
            let r = Rec::new();
            let copy = |s, name| {
                r.made(Lk::Copy, Ty::F32, &[n], &[(s, Eff::In)], Out::New, DstEff::Full, name).expect(name)
            };
            let x = r.input(Ty::F32, &[n]).and_then(|t| r.name(t, "x")).expect("x");
            let h = copy(x, "h");
            let (conv, planes) = (copy(h, "conv"), copy(h, "planes"));
            r.out(conv);
            r.out(planes);
            (be.plan_with(r).expect("a plan"), x, planes)
        };
        let at = |p: &Plan| p.planned.borrow().at();
        let lit = |from: usize, n: usize| unsafe { slice::from_raw_parts(from as *const u8, n) }.to_vec();
        let (from, toggled) = (relinks(), shifts());
        let counts = || -> (Vec<[u64; 2]>, [u64; 2]) {
            let r = relinks().iter().zip(from).map(|((_, n), (_, m))| [0, 1].map(|k| n[k] - m[k])).collect();
            (r, array::from_fn(|k| shifts()[k] - toggled[k]))
        };
        let ((b, x, planes), mut outs) = (made(64), [[0.0f32; 64]; 2]);
        let (xs, ys): (Vec<f32>, Vec<_>) = ((0..64).map(|i| i as f32).collect(), (0..64).map(|i| -i as f32).collect());
        let mut run = |p: &Plan, v: &[f32]| {
            let [o, q] = &mut outs;
            be.run_into(p, &[(x, bytes(v))], &mut [o, q])
        };
        let (looped, need, home) = (Err(LOOPED.to_string()), b.bytes, region_of(&b).base());
        assert_eq!((region_of(&b).size(), b.bytes()), (need.max(ALIGN) + SHIFT, need),
                   "its own buffer's slack, not its bytes");
        unsafe { (home as *mut u8).write_bytes(0x11, region_of(&b).size()) };
        let mut moved = |v: &[f32], to: usize, left: usize, n: [u64; 2]| {
            assert_eq!(run(&b, v), looped, "a run that reads no plan's bytes");
            assert_eq!((counts(), at(&b)), ((vec![n, [0, 0]], [n[1], 0]), Some((to, None))), "linked one step along");
            assert!(lit(left, need).iter().all(|&c| c == 0xFF), "its old place poisoned");
            noted(&b, to);
            assert_eq!(be.read(&b, x), Ok(v.to_vec()), "x fed at its new slot");
        };
        moved(&xs, home + SHIFT, home, [1, 1]);
        assert!(lit(home + need, SHIFT - need).iter().all(|&c| c == 0x11), "the rest of its buffer untouched");
        moved(&ys, home, home + SHIFT, [2, 2]);
        // a reader of b's planes, linked where b is now; b toggled away, the note saying it ran there
        let lane = weight();
        let r = Rec::new();
        let i = b.export(planes).expect("the planes' Import");
        let row = r.view_1d(r.import(&i), 16, 64).expect("a row of the planes");
        let lane = persistent(&r, &lane).and_then(|l| r.view_1d(l, 16, 128)).expect("a row of the lane");
        let src = [(row, Eff::In), (lane, Eff::Out)];
        let keep = r.made(Lk::Copy, Ty::F32, &[16], &src, Out::Alias(1), DstEff::Full, "keep").expect("keep");
        let c = be.plan_nodes(r, &[row, keep], &b).expect("a reader");
        moved(&xs, home + SHIFT, home, [3, 3]);
        let row_at = |at: usize| {
            c.planned.borrow().tape().tensors.iter().any(|t| t.t.data as usize == at + i.offs + 64)
        };
        noted(&b, home + SHIFT);
        assert_eq!(be.run_into(&c, &[], &mut []), looped, "a reader's run");
        let (linked, reads) = if fault { (home, [0, 1]) } else { (home + SHIFT, [1, 1]) };
        assert_eq!((counts(), at(&c)), ((vec![[3, 3], reads], [3, fault as u64]), Some((0, Some(linked)))),
                   "a reader toggles nothing, linked where its producer ran, but under the fault");
        assert!(row_at(linked) && (fault || !row_at(home)), "its row where it is linked");
        assert!(!fault || lit(home + i.offs + 64, 64).iter().all(|&c| c == 0xFF), "the fault's row: NaN");
        noted(&b, home + SHIFT);
        assert_eq!(be.run_into(&c, &[], &mut []), looped, "again");
        let reads = if fault { [0, 2] } else { [1, 2] };
        assert_eq!(counts(), (vec![[3, 3], reads], [3, 2 * fault as u64]), "nothing due, or skipped again");
        // an arena: its slack not its bytes, a plan larger than them refused; its plan linked there one step along
        let ((mut e, ..), (mut big, ..)) = (made(64), made(128));
        let arena = be.share(&mut [&mut e], "arena").expect("an arena");
        assert_eq!((arena.bytes(), arena.buf.size()), (e.bytes, e.bytes + SHIFT), "an arena's slack, not its bytes");
        assert!(big.bytes > e.bytes && be.join(&arena, &mut [&mut big]).is_err(), "join at its bytes");
        let mut run = |p: &Plan| {
            let [o, q] = &mut outs;
            be.run_into(p, &[(x, bytes(&xs))], &mut [o, q])
        };
        assert_eq!((run(&e), at(&e)), (looped.clone(), Some((arena.buf.base(), None))), "toggled home: no relink");
        assert_eq!((run(&e), at(&e)), (looped.clone(), Some((arena.buf.base() + SHIFT, None))), "one step along");
        assert_eq!(counts().1, [5, 2 * fault as u64], "two toggles");
        // a scratch: its slack not its bytes; a plan or a chunk past them refused, the Short toggling nothing
        let chain = |r: &Rec, n: i64| {
            let x = r.input(Ty::F32, &[n]).and_then(|t| r.name(t, "x")).expect("x");
            let copy = |s, name| {
                r.made(Lk::Copy, Ty::F32, &[n], &[(s, Eff::In)], Out::New, DstEff::Full, name).expect(name)
            };
            r.out(copy(copy(x, "h"), "y"));
            x
        };
        let r = Rec::new();
        chain(&r, 64);
        let s = be.reserve(&r).expect("reserved");
        let have = be.held.borrow().need();
        let reserved = (s.buf.base(), s.buf.size());
        assert_eq!((s.bytes(), reserved.1), (have, have + SHIFT), "a scratch's slack, not its bytes");
        assert!(big.bytes > have && be.place_in(&s, &mut [&mut big]).is_err(), "place_in at its bytes");
        let (r, mut y) = (Rec::new(), [0.0f32; 128]);
        let x = chain(&r, 128);
        let short = be.compute_in_into(&s, &r, &[(x, bytes(&[xs.clone(), ys.clone()].concat()))], &mut [&mut y]);
        let need = be.held.borrow().need();
        assert!(need > have && need <= have + SHIFT, "a chunk the slack would hold");
        assert_eq!((short, counts().1[0]), (Ok(Err(Short { need, have })), 5), "a Short, no toggle");
        let r = Rec::new();
        let x = chain(&r, 64);
        let chunked = be.compute_in_into(&s, &r, &[(x, bytes(&xs))], &mut [&mut y[..64]]);
        assert_eq!(chunked, Err(LOOPED.into()), "a chunk that fits");
        let (held, step) = (be.held.borrow(), be.shift.get());
        assert_eq!((counts().1[0], step, held.base()), (6, 0, Some(reserved.0)), "toggled home, placed there");
        let fed = held.slot(Io::Feed, x, 256).expect("x's slot");
        assert_eq!(unsafe { slice::from_raw_parts(fed as *const f32, 64) }, &xs[..], "x fed at its slot");
        drop(held);
        let r = Rec::new();
        let x = chain(&r, 64);
        let chunked = be.compute_in_into(&s, &r, &[(x, bytes(&ys))], &mut [&mut y[..64]]);
        assert_eq!(chunked, Err(LOOPED.into()), "a chunk again");
        let held = be.held.borrow();
        assert_eq!((counts().1[0], held.base()), (7, Some(reserved.0 + SHIFT)), "placed one step along");
        let fed = held.slot(Io::Feed, x, 256).expect("x's slot");
        assert_eq!(unsafe { slice::from_raw_parts(fed as *const f32, 64) }, &ys[..], "x fed there, ys this time");
        drop(held);
        let r = Rec::new();
        let x = chain(&r, 64);
        assert_eq!(be.compute_full_with(&r, &[(x, bytes(&xs))]).err().as_deref(), Some(LOOPED), "a one-off");
        assert_eq!(counts().1[0], 8, "a one-off toggles");
        // the shift past the slack refused
        let past = |unit: &str, by: usize| Err(format!("{unit}: {by:#x} past its region's base, more than the \
                                                        {SHIFT:#x} of slack it was made with"));
        be.shift.set(2 * SHIFT);
        let linked = at(&e);
        assert_eq!((run(&e), at(&e)), (past("run_into '': relink", 3 * SHIFT), linked), "relink past the slack");
        let r = Rec::new();
        let x = chain(&r, 64);
        // a chunk and a one-off past it refused by the region check
        let hold = |unit: &str, by: usize| format!("{unit} '': {have} B at {by:#x} past its region's base would end \
                                                    past the region's {} B", have + SHIFT);
        let chunk = be.compute_in_into(&s, &r, &[(x, bytes(&xs))], &mut [&mut y[..64]]);
        assert_eq!(chunk, Err(hold("compute_in_into", 2 * SHIFT)), "a chunk past the slack");
        let r = Rec::new();
        let x = chain(&r, 64);
        let one = be.compute_full_with(&r, &[(x, bytes(&xs))]).err();
        assert_eq!(one, Some(hold("compute_full_with", 3 * SHIFT)), "a one-off past the slack");
        assert_eq!(counts(), (vec![[4, 6], [fault as u64 ^ 1, 2]], [11, 2 * fault as u64]), "the counts");
        // on a thread whose allocations are counted (`engine_thread`) a due relink allocates nothing: a plan's, its
        // poison's ranges set or not, and a reader's; the ranges moved with it, a fresh `ranges` of where it is now, in
        // order
        engine_thread();
        let fresh = || ranges(&b.ctx, &b.planned.borrow()).expect("its ranges");
        be.shift.set(SHIFT);
        for memo in [false, true] {
            *b.owned.borrow_mut() = memo.then(fresh);
            be.toggle();
            let from = tally();
            assert_eq!((b.relink(&be, (home + be.shift.get(), None)), tally()), (Ok(()), from),
                       "a plan's relink allocates nothing");
        }
        assert_eq!(*b.owned.borrow(), Some(fresh()), "its poison's ranges moved with it");
        let (from, ran) = (tally(), if fault { home + SHIFT } else { home });
        assert_eq!((c.relink(&be, (0, Some(ran))), tally()), (Ok(()), from), "nor a reader's");
        assert_eq!(counts(), (vec![[6, 8], [2 * (fault as u64 ^ 1), 3]], [13, 3 * fault as u64]), "each due");
        // two plans moved where the first's need and the slack fit and the second's do not: refused before anything
        // moves, each plan where it was (its own buffer, its home, its link), the first too
        let (mut f, ..) = made(64);
        let (tight, was) = (cpu_of(be.id, f.bytes + SHIFT), |p: &Plan| (region_of(p).base(), at(p)));
        let before = [was(&f), was(&big)];
        let refused = format!("place '': {} B at {SHIFT:#x} past its region's base would end past the region's {} B",
                              big.bytes, tight.size());
        let placed = unsafe { place(&mut [&mut f, &mut big], &tight, be.opts) };
        assert_eq!((placed, [was(&f), was(&big)]), (Err(refused), before), "a slack-less place, nothing moved");
        drop((b, c, e, f, big, arena, tight));
        println!("{SHIFTED}");
    }

    /// Shift mode's vacated bytes, the part of a plan's old place its new one does not cover, filled through the seam
    /// (a Backend with no stream): moved up by less than its bytes, the head; down, the tail; by more, all of it; not
    /// moved, nothing
    #[test]
    fn a_vacated_window_is_the_place_left() {
        let be = no_device();
        let window = |old: usize, new: usize, n: usize| {
            let mut buf = vec![0u8; 96];
            let p = buf.as_mut_ptr() as usize;
            unsafe { be.vacate(p + old, p + new, n) }.expect("filled");
            let lit: Vec<usize> = (0..96).filter(|&k| buf[k] == 0xFF).collect();
            lit.first().map(|&a| (a, lit.len())).filter(|&(a, n)| lit.last() == Some(&(a + n - 1)))
        };
        assert_eq!((window(16, 32, 48), window(32, 16, 48)), (Some((16, 16)), Some((64, 16))), "the head, the tail");
        assert_eq!((window(0, 64, 16), window(64, 0, 16)), (Some((0, 16)), Some((64, 16))), "all of it");
        assert_eq!(window(8, 8, 48), None, "not moved");
    }

    /// Chunks, one-offs, reserve and measure, in a child of this test binary, whose stderr the parent reads, with the
    /// allocation log and census on (`ExecOpts`): on a CPU backend, each planned into the Backend's plan (`held`):
    /// reserve's scratch of its need and measure's need; a chunk a byte short of its need Short, its Planned whole; a
    /// chunk of x's rows, which has no launch, placed in the scratch by its Planned alone, linked at its base, x fed at
    /// its slot and read back through the seam; a one-off's likewise, in a buffer of its own. Each census, `scratch:`
    /// and `compute buffer` line up to the child's marker has the walk's count. A chunk and a one-off with a launch
    /// refused by the seam, x fed first. A Rec cleared counts its Ids from 0 again
    #[test]
    fn chunks_and_one_offs_plan_alone() {
        let tests = module_path!().split_once("::").map_or("", |(_, path)| path);
        let out = Command::new(read_link("/proc/self/exe").expect("the test binary"))
            .args(["--exact", &format!("{tests}::child_chunks_alone"), "--ignored", "--nocapture"]).output()
            .expect("a child");
        let (said, err) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success() && said.contains(CHUNKS_ALONE), "the child ended {}: {said}{err}", out.status);
        let counted = &err[..err.find(CHUNKS_COUNTED).expect("the child's marker")];
        // census's lines whole, the allocation log's to their node count, the rest a time
        for (prefix, line, n) in [("census: ", "census: 2 nodes", 5),
                                  ("  scratch: ", "  scratch: 0 of 0 MiB for 2 nodes", 1),
                                  ("  compute buffer ", "  compute buffer 0 MiB for 2 nodes", 1)] {
            let lines: Vec<&str> = counted.lines().filter(|l| l.starts_with(prefix) && l.contains(" nodes")).collect();
            let whole = |l: &&str| if prefix == "census: " { *l == line } else { l.starts_with(line) };
            assert!(lines.len() == n && lines.iter().all(whole), "{prefix}: {lines:?}");
        }
    }

    /// What `child_chunks_alone` prints once its finalizations held, and on stderr once its counted lines are made
    const CHUNKS_ALONE: &str = "the chunks, one-offs, reserve and measure planned";
    const CHUNKS_COUNTED: &str = "child_chunks_alone: the counted lines end";

    /// chunks_and_one_offs_plan_alone's child; in a test run that is not its child, it returns at once
    #[test]
    #[ignore]
    fn child_chunks_alone() {
        let parent = read_link(format!("/proc/{}/exe", parent_id()));
        if !matches!((read_link("/proc/self/exe"), parent), (Ok(me), Ok(parent)) if me == parent) {
            return;
        }
        let be = Backend::new(false, ExecOpts { alloc_log: true, census: true, ..ExecOpts::default() })
            .expect("a CPU backend");
        // a chunk in small, x and copies of it, launches the seam refuses; and x's rows, views and no launch, which it
        // runs
        let chain = |r: &Rec| {
            let x = r.input(Ty::F32, &[64]).and_then(|t| r.name(t, "x")).expect("x");
            let copy = |s, name| {
                r.made(Lk::Copy, Ty::F32, &[64], &[(s, Eff::In)], Out::New, DstEff::Full, name).expect(name)
            };
            r.out(copy(copy(x, "h"), "y"));
            x
        };
        let rows = |r: &Rec| {
            let x = r.input(Ty::F32, &[64, 2]).and_then(|t| r.name(t, "x")).expect("x");
            for at in [0, 256] { r.out(r.view_2d(x, 64, 1, 256, at).expect("a row of x")); }
            x
        };
        // one recording on a Rec of its own
        let rec = |made: &dyn Fn(&Rec) -> Tn| {
            let f = Rec::new();
            let x = made(&f);
            (f, x)
        };
        let held = || take(&mut *be.held.borrow_mut());
        let s = be.reserve(&rec(&chain).0).expect("reserved");
        let need = s.bytes();
        assert_eq!(held().need(), need, "a scratch of its need");
        let (f, _) = rec(&chain);
        assert_eq!(be.measure(&f), Ok(need), "measured, reserve's");
        assert_eq!(held().need(), need, "measure's plan");
        let (short, xs) = (cpu_of(be.id, need - 1), (0..128).map(|i| i as f32).collect::<Vec<_>>());
        let short = Scratch { buf: short, slack: 0 };
        let (f, x) = rec(&chain);
        let mut y = [0.0f32; 64];
        let want = Ok(Err(Short { need, have: need - 1 }));
        assert_eq!(be.compute_in_into(&short, &f, &[(x, bytes(&xs[..64]))], &mut [&mut y]), want, "a Short");
        assert_eq!(held().need(), need, "a Short chunk's plan, whole");
        // x's rows in a scratch of their own: no launch, so that the seam runs them
        let rowed = Scratch { buf: cpu_of(be.id, 4096), slack: 0 };
        let (f, x) = rec(&rows);
        let (mut c, mut d) = ([0.0f32; 64], [0.0f32; 64]);
        let ran = be.compute_in_into(&rowed, &f, &[(x, bytes(&xs))], &mut [&mut c, &mut d]);
        assert_eq!((ran, [c, d].concat()), (Ok(Ok(())), xs.clone()), "a chunk of x's rows");
        let pf = held();
        let rowed_at = Some(rowed.buf.base());
        assert_eq!(pf.base(), rowed_at, "placed in the scratch by its Planned, linked at its base");
        let at = pf.slot(Io::Feed, x, 512).expect("x's slot");
        assert_eq!(unsafe { slice::from_raw_parts(at as *const f32, 128) }, &xs[..], "x fed at its slot, the seam's");
        let (f, x) = rec(&rows);
        let ran = be.compute_full_with(&f, &[(x, bytes(&xs))]).map(|(got, _)| got.concat());
        assert_eq!(ran, Ok(xs.clone()), "a one-off of x's rows");
        assert!(held().base().is_some_and(|b| Some(b) != rowed_at), "linked in a buffer of its own");
        eprintln!("{CHUNKS_COUNTED}");
        // a launch refused by the seam, x fed at its slot first; a chunk's in the scratch, a one-off's in its own
        let (f, x) = rec(&chain);
        let looped = be.compute_in_into(&rowed, &f, &[(x, bytes(&xs[..64]))], &mut [&mut y]);
        assert_eq!(looped, Err(LOOPED.into()), "a chunk's launch");
        let at = held().slot(Io::Feed, x, 256).expect("x's slot");
        assert_eq!(unsafe { slice::from_raw_parts(at as *const f32, 64) }, &xs[..64], "x fed at its slot, the chunk's");
        let (f, x) = rec(&chain);
        let looped = be.compute_full_with(&f, &[(x, bytes(&xs[..64]))]).err();
        assert_eq!(looped.as_deref(), Some(LOOPED), "a one-off's launch");
        // a chunk's Rec cleared, as a caller that records chunk after chunk clears it
        let r = Rec::new();
        let at = r.input(Ty::F32, &[4]).expect("a recording");
        r.clear();
        assert_eq!(r.input(Ty::F32, &[4]), Ok(at), "cleared, its Ids from 0 again");
        println!("{CHUNKS_ALONE}");
    }

    /// The chunk host line: its spans, each from the end of the one before, the tape's taken by `print`, sum to the
    /// time from its start to its last lap, the total, exactly; the line names them in Stage's order, each in ms, then
    /// the total, their sum but for rounding. With the time off a Laps reads no clock and a lap keeps nothing, and
    /// `print` prints nothing: its lap and its line under its check, read off the code
    #[test]
    fn a_chunks_host_total_is_its_spans() {
        let mut laps = Laps { at: Some(Instant::now()), spans: [Duration::ZERO; 4] };
        let start = laps.at.expect("a start");
        for stage in [Stage::Plan, Stage::Place, Stage::Feed] {
            sleep(Duration::from_micros(300));
            laps.lap(stage);
        }
        sleep(Duration::from_micros(300));
        laps.print(5);
        assert!(laps.spans.iter().all(|&s| s >= Duration::from_micros(300)), "{:?}", laps.spans);
        assert_eq!(laps.total(), laps.at.expect("the last lap") - start, "the total");
        let line = laps.to_string();
        let parts: Vec<(&str, f64)> = line.split(", ").skip(1).map(|p| {
            let (stage, ms) = p.strip_suffix(" ms").and_then(|p| p.split_once(' ')).expect(p);
            (stage, ms.parse().expect(ms))
        }).collect();
        let named: Vec<&str> = parts.iter().map(|p| p.0).collect();
        assert_eq!(named, ["plan", "place", "feed", "tape", "total"], "{line}");
        let sum: f64 = parts[..4].iter().map(|p| p.1).sum();
        assert!((sum - parts[4].1).abs() < 0.003, "{line}");
        let mut off = Laps { at: None, spans: [Duration::ZERO; 4] };
        off.lap(Stage::Plan);
        let (off_at, on_at) = (Laps::start(false).at, Laps::start(true).at.is_some());
        assert_eq!((off_at, on_at, off.total()), (None, true, Duration::ZERO), "with the time off, and on");
        let code = non_test(concat!(include_str!("backend.rs"), include_str!("plan.rs"))).expect("their code");
        let print = code.split_once("    fn print(&mut self, nodes: c_int) {\n").expect("print").1.lines().take(3);
        let said = r#"eprintln!("chunk host: {nodes} nodes{self}");"#;
        assert!(print.map(str::trim).eq(["if self.at.is_some() {", "self.lap(Stage::Tape);", said]), "print's check");
    }
}
