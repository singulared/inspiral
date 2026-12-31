//! The executor: a forward pass as a tape -- a table of the tensors it touches and the launches over them, in order --
//! run on one stream. The recorder makes every tape (rec.rs): its launches go in the plan's order (that of
//! `ggml_build_forward_expand`, or the one an ordered plan is given), each with the arguments its ops function makes. A
//! launch is lowered where its plan is finished: its dispatches, or its product for a BLAS library, are made then, from
//! the tensors' descriptors, and held as the tape's steps, each pointer argument a placeholder with a relocation that
//! `patch` applies where the plan is bound, so that a run issues what is already made.

use std::ffi::c_void;
use std::fmt::Write;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

use inspiral_kernel_abi::FieldInfo;
#[cfg(any(test, feature = "test-support"))]
use inspiral_kernel_abi::Kind;

use crate::registry::Registry;
use super::funnel::{Blas, Dispatch, Issuer, Made};
use super::lk::Lk;
use super::tensor::{T, MAX_SRC};

/// The bytes of params a launch takes: what ggml's 64 bytes of op_params (GGML_MAX_OP_PARAMS) leave beside a callback
/// and its userdata.
pub const PARAMS: usize = 48;

/// No source in this position.
pub const NONE: u32 = u32::MAX;

/// Every launch any tape has made (the funnel's count).
pub static LAUNCHES: AtomicU64 = AtomicU64::new(0);

/// A tensor as the tape holds it: its descriptor, and the memory it is part of -- `root` the tensor that owns the
/// memory (itself unless this is a view), `offs` this one's byte offset into it. The planner (layout.rs) places roots.
#[derive(Clone, Copy, Debug)]
pub struct Tensor {
    pub t: T,
    pub root: u32,
    pub offs: usize,
}

/// One launch: what it does (its name and params are its Lk's), its output and sources (indices into the tape's
/// tensors, `NONE` where absent).
#[derive(Clone, Copy)]
pub struct Op {
    pub lk: Lk,
    pub dst: u32,
    pub srcs: [u32; MAX_SRC],
}

/// What a run does for an op, one or more in order, or none.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Step {
    /// a listed kernel's launch, made where the plan was finished: issued as it is
    Kernel(Dispatch),
    /// a BLAS library's product, made there too: handed to the library as it is
    Blas(Blas),
    /// what the op's lowering refused (the tape's `refused` text of this index), after the steps it made first: the
    /// run's Err at this step, as the launch's own was at its turn
    Refused(u32),
}

impl Step {
    /// What a lowering handed its sink, as the tape holds it.
    pub(super) fn of(made: Made) -> Step {
        match made { Made::Kernel(d) => Step::Kernel(*d), Made::Blas(b) => Step::Blas(*b) }
    }

    /// The launch's name in an error.
    fn what(&self) -> &'static str {
        match self { Step::Kernel(d) => d.what(), Step::Blas(b) => b.what(), Step::Refused(_) => "a refusal" }
    }

    /// The pointer argument at byte `at` pointed at `to`: a relocation, applied.
    fn point(&mut self, at: u8, to: usize) {
        match self { Step::Kernel(d) => d.point(at, to), Step::Blas(b) => b.point(at, to), Step::Refused(_) => {} }
    }
}

/// A lowered step's pointer argument: `add` bytes into tape tensor `t`, written at byte `at` of step `step`'s arguments
/// where the plan is bound (`Tape::patch`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Reloc {
    step: u32,
    t: u32,
    add: usize,
    at: u8,
}

/// A tensor's address while its launch is lowered, where no plan is bound yet: this bit, which no device address has,
/// the operand's number from bit `SLOT` (1 the output, k + 2 source k) and a byte offset below 2^`OFFSET`, every
/// other bit clear. A lowering may offset one within its tensor and pass it on; it never reads, compares or tests one.
const PLACE: usize = 1 << 63;
const SLOT: u32 = 56;
const OFFSET: u32 = 48;

/// Operand `n`'s placeholder (1 the output, k + 2 source k).
fn placeholder(n: usize) -> *mut c_void { (PLACE | n << SLOT) as *mut c_void }

/// The operand's number (1 the output, k + 2 source k) and the byte offset `p` holds, where it is a placeholder a
/// lowering offset within its tensor; None for any other value.
fn placed(p: usize) -> Option<(usize, usize)> {
    let (n, add) = ((p & !PLACE) >> SLOT, p & ((1 << OFFSET) - 1));
    ((1..=MAX_SRC + 1).contains(&n) && p == PLACE | n << SLOT | add).then_some((n, add))
}

#[derive(Default)]
pub struct Tape {
    pub tensors: Vec<Tensor>,
    pub ops: Vec<Op>,
    /// each op's name (its first 32 bytes), for errors: refilling a tape allocates nothing
    pub names: Vec<[u8; 32]>,
    /// every op's steps, in the ops' order
    steps: Vec<Step>,
    /// each op's end in `steps`: its steps lie from the op before's end (0 for the first) to there
    ends: Vec<u32>,
    relocs: Vec<Reloc>,
    /// the lowerings' refusals, each a `Step::Refused`'s text: none in a plan that runs
    refused: Vec<String>,
    /// whether the steps hold the tensors' addresses: `patch` applied every relocation since the last push and the
    /// last link (`unbind`). A run issues a step from a bound tape alone.
    bound: bool,
}

impl Tape {
    /// Empty it, keeping its capacity: a prefill chunk's tape is refilled in place.
    pub fn clear(&mut self) {
        self.tensors.clear();
        self.ops.clear();
        self.names.clear();
        self.steps.clear();
        self.ends.clear();
        self.relocs.clear();
        self.refused.clear();
        self.bound = false;
    }

    /// An op's output and sources as its launch takes them, `T::NONE` in an absent slot: as the tape holds them, or
    /// (`placed`) each with its operand's placeholder for its address.
    fn operands(&self, dst: u32, srcs: &[u32; MAX_SRC], placed: bool) -> (T, [T; MAX_SRC]) {
        let at = |n: usize, j: u32| {
            let t = self.tensors[j as usize].t;
            if placed { T { data: placeholder(n), ..t } } else { t }
        };
        let mut s = [T::NONE; MAX_SRC];
        for (k, &j) in srcs.iter().enumerate() {
            if j != NONE { s[k] = at(k + 2, j); }
        }
        (at(1, dst), s)
    }

    /// A launch of `lk` after the others, its output `dst` and its sources `srcs` among the tape's tensors, under
    /// `name`: its op, and its steps, lowered from the tensors' descriptors over placeholder addresses, each pointer
    /// argument a relocation (`relocate`). What the lowering refuses is kept as its last step, after those it made.
    /// Allocates nothing in a tape that held as much, but a refusal's text.
    pub fn push(&mut self, lk: Lk, dst: u32, srcs: [u32; MAX_SRC], name: [u8; 32]) {
        let from = self.steps.len();
        let (d, s) = self.operands(dst, &srcs, true);
        let steps = &mut self.steps;
        let lowered = lk.lower()(&mut |made: Made| steps.push(Step::of(made)), &d, &s, &lk.params());
        // the steps before a refusal are relocated too: the run issues them first
        if let Err(e) = self.relocate(from, dst, &srcs).and(lowered) {
            self.steps.push(Step::Refused(self.refused.len() as u32));
            self.refused.push(e);
        }
        self.bound = false;
        self.ops.push(Op { lk, dst, srcs });
        self.names.push(name);
        self.ends.push(self.steps.len() as u32);
    }

    /// The relocations of the steps from `from` on, an op's of output `dst` and sources `srcs`: each pointer argument
    /// that is not null is a placeholder, its operand the tensor and its offset the add. Err, the steps and their
    /// relocations dropped, for one that is no tensor of the launch: no step with such an argument is kept.
    fn relocate(&mut self, from: usize, dst: u32, srcs: &[u32; MAX_SRC]) -> Result<(), String> {
        let Tape { steps, relocs, .. } = self;
        let first = relocs.len();
        let mut place = |k: usize, step: &Step, f: &FieldInfo, p: usize| {
            if p == 0 { return Ok(()); }
            let t = placed(p).map(|(n, add)| (if n == 1 { dst } else { srcs[n - 2] }, add));
            let Some((t, add)) = t.filter(|&(t, _)| t != NONE) else {
                return Err(format!("{}: argument {} points at none of the launch's tensors", step.what(), f.name));
            };
            relocs.push(Reloc { step: k as u32, t, add, at: f.offset });
            Ok(())
        };
        let done = steps.iter().enumerate().skip(from).try_for_each(|(k, step)| match step {
            Step::Kernel(d) => d.pointers().try_for_each(|(f, p)| place(k, step, f, p)),
            Step::Blas(b) => b.pointers().try_for_each(|(f, p)| place(k, step, f, p)),
            Step::Refused(_) => Ok(()),
        });
        if done.is_err() {
            steps.truncate(from);
            relocs.truncate(first);
        }
        done
    }

    /// The tensors are about to be linked elsewhere (`Planned::resolve`): until `patch` has followed them, the steps
    /// hold addresses that are no longer theirs, and no run issues one.
    pub(super) fn unbind(&mut self) { self.bound = false; }

    /// Every relocation applied: each step's pointer arguments where the tensors lie now, as `resolve` linked
    /// them, and the tape bound. Allocates nothing; again after a move it points them where the tensors moved to.
    /// Err, the tape left unbound, where a relocation's tensor is linked at null: the launch was made over a tensor
    /// that is there, and only an absent one is null (the funnel refuses a null in a field that may not be).
    pub fn patch(&mut self) -> Result<(), String> {
        let Tape { tensors, steps, relocs, bound, .. } = self;
        *bound = false;
        for r in relocs.iter() {
            let (step, to) = (&mut steps[r.step as usize], tensors[r.t as usize].t.data as usize);
            if to == 0 { return Err(format!("tape tensor {}: linked at null, an operand of {}", r.t, step.what())); }
            step.point(r.at, to.wrapping_add(r.add));
        }
        *bound = true;
        Ok(())
    }

    /// Op `i`'s steps' places.
    fn places(&self, i: usize) -> Range<usize> {
        (if i == 0 { 0 } else { self.ends[i - 1] as usize })..self.ends[i] as usize
    }

    /// The steps at `at` on `stream`, in order, each issued as it was made and patched, to the kernels and the stream
    /// asked for once before the first; an Err where the tape is not bound, whose steps hold no plan's addresses. For
    /// no steps nothing is asked. A step's Err names its op, `launch {i} ('{name}')`. Allocates nothing.
    unsafe fn issue(&self, at: Range<usize>, stream: *mut c_void) -> Result<(), String> {
        if at.is_empty() { return Ok(()); }
        if !self.bound { return Err("a lowered launch of a tape that is not bound".to_string()); }
        let to = Issuer::new(stream, "a run")?;
        for k in at {
            let issued = match &self.steps[k] {
                Step::Kernel(d) => unsafe { to.kernel(d) },
                Step::Blas(b) => unsafe { to.blas(b) },
                Step::Refused(r) => Err(self.refused[*r as usize].clone()),
            };
            issued.map_err(|e| {
                // the first op that ends past the step: one with no steps ends where the op before it does
                let i = self.ends.partition_point(|&end| end as usize <= k);
                let n = &self.names[i];
                let name = String::from_utf8_lossy(&n[..n.iter().position(|&b| b == 0).unwrap_or(n.len())]);
                format!("launch {i} ('{name}'): {e}")
            })?;
        }
        Ok(())
    }

    /// Op `i` alone on `stream` (`issue`). The audit runs a tape by it, one op at a time (backend.rs).
    pub(super) unsafe fn launch(&self, i: usize, stream: *mut c_void) -> Result<(), String> {
        unsafe { self.issue(self.places(i), stream) }
    }

    /// Every launch in order on `stream` (`issue`). Returns once the last launch is issued, not when it is done.
    ///
    /// # Safety
    /// The tape is that of a plan which plan.rs's `ours` or `ordered` let through, so that each launch's tensors lie
    /// within their roots (`held_lives`, `held_roots`): the builders' proofs rest on it. What it is bound to stays
    /// allocated, and no one else's to touch, until the stream is done. And `stream` is a live one of HIP's.
    pub unsafe fn run(&self, stream: *mut c_void) -> Result<(), String> {
        unsafe { self.issue(0..self.steps.len(), stream) }?;
        LAUNCHES.fetch_add(self.ops.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    /// The test builds' check where a plan is bound (`Planned::resolve`'s): every op's steps, patched, are what its
    /// launch lowers to over the tensors as they are linked now -- the same dispatches byte for byte or the same
    /// product, in their order, and no other; with `refused`, an op whose lowering was refused too, to the same
    /// refusal after the same steps (its text is an allocation, so `resolve` leaves those ops out and `rec::digests`
    /// holds them). Err naming the op and the step.
    #[cfg(any(test, feature = "test-support"))]
    pub fn relowered(&self, refused: bool) -> Result<(), String> {
        for (i, op) in self.ops.iter().enumerate() {
            let steps = &self.steps[self.places(i)];
            if !refused && steps.iter().any(|s| matches!(s, Step::Refused(_))) { continue; }
            let (d, s) = self.operands(op.dst, &op.srcs, false);
            let (mut k, mut differs) = (0, None);
            let again = op.lk.lower()(&mut |made: Made| {
                if steps.get(k) != Some(&Step::of(made)) { differs.get_or_insert(k); }
                k += 1;
            }, &d, &s, &op.lk.params());
            let ends = match (&again, steps.get(k)) {
                (Ok(()), None) => true,
                (Err(e), Some(Step::Refused(kept))) => *e == self.refused[*kept as usize],
                _ => false,
            };
            if let Some(k) = differs.or((!ends).then_some(k)) {
                return Err(format!("launch {i} ('{}'): step {k} of {} is not what its tensors lower to now ({again:?})",
                                   op.lk.name(), steps.len()));
            }
        }
        Ok(())
    }

    /// Each pointer argument of the steps, in their order: its op, the tape tensor it points into and its field's kind,
    /// the kernel list's or a product's (what `rec::passed_as_declared` holds to the node's declared effects).
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn reaches(&self) -> impl Iterator<Item = (usize, u32, Kind)> + '_ {
        let mut op = 0;
        self.relocs.iter().filter_map(move |r| {
            while self.ends[op] <= r.step { op += 1; }
            let field = match &self.steps[r.step as usize] {
                Step::Kernel(d) => d.pointers().find(|(f, _)| f.offset == r.at),
                Step::Blas(b) => b.pointers().find(|(f, _)| f.offset == r.at),
                Step::Refused(_) => None,
            };
            field.map(|(f, _)| (op, r.t, f.kind))
        })
    }

    /// The tape as the corpus records it, one line per launch: its name (its Lk's), its params in hex (the zero bytes
    /// that pad them to `PARAMS` left out), its output `d` and each source `s<k>` up to the last (`-` where absent) as
    /// type, shape, strides and memory -- the registry's name for the range the data is in and the offset there -- and
    /// the node's name, unless the recorder's walk made it up (`node_%d`, `leaf_%d`: its number there). No address and
    /// no table index, so that two tapes compare launch for launch on resolved descriptors. An address the tables do
    /// not know is written `?` and counted by `reg`.
    pub fn canon(&self, reg: &Registry) -> String {
        let mut s = format!("tape ops={}\n", self.ops.len());
        for (i, op) in self.ops.iter().enumerate() {
            let _ = write!(s, "{i} {} p=", op.lk.name());
            let params = op.lk.params();
            let used = params.iter().rposition(|&b| b != 0).map_or(0, |k| k + 1);
            if used == 0 { s.push('-'); }
            for b in &params[..used] { let _ = write!(s, "{b:02x}"); }
            s.push_str(" d=");
            canon_tensor(&self.tensors[op.dst as usize].t, reg, &mut s);
            let last = op.srcs.iter().rposition(|&j| j != NONE).map_or(0, |k| k + 1);
            for (k, &j) in op.srcs[..last].iter().enumerate() {
                let _ = write!(s, " s{k}=");
                if j == NONE { s.push('-'); } else { canon_tensor(&self.tensors[j as usize].t, reg, &mut s); }
            }
            let n = &self.names[i];
            let name = String::from_utf8_lossy(&n[..n.iter().position(|&b| b == 0).unwrap_or(n.len())]);
            if !name.is_empty() && !auto_named(&name) { let _ = write!(s, " n={name}"); }
            s.push('\n');
        }
        s
    }
}

/// One tensor of a canonical tape: `F32[ne0,ne1,ne2,ne3][nb0,nb1,nb2,nb3]@<range>+<offset>`.
fn canon_tensor(t: &T, reg: &Registry, s: &mut String) {
    let (ne, nb) = (t.ne, t.nb);
    let _ = write!(s, "{:?}[{},{},{},{}][{},{},{},{}]@", t.ty, ne[0], ne[1], ne[2], ne[3], nb[0], nb[1], nb[2], nb[3]);
    reg.write(t.data as usize, s);
}

/// A name the recorder gave a node or leaf that had none when it walked the graph (as ggml_visit_parents_graph does):
/// its index there.
fn auto_named(name: &str) -> bool {
    let number = |d: &str| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit());
    ["node_", "leaf_"].iter().any(|p| name.strip_prefix(p).is_some_and(number))
}

#[cfg(test)]
mod tests {
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};

    use inspiral_kernel_abi::Kind;

    use super::{auto_named, placed, placeholder, Reloc, Step, Tape, Tensor, NONE, OFFSET, PLACE, SLOT};
    use super::super::funnel::{lower_blas, tapped, Gemm};
    use super::super::kernels::{add_f32, exl3_rot, kda_scan};
    use super::super::lk::Lk;
    use super::super::ops::LidParams;
    use crate::registry::Registry;
    use super::super::tensor::{Ty, T, MAX_SRC};

    impl Step {
        /// A launch's or a product's text, a refusal's its place among the tape's
        pub(crate) fn text(&self) -> String {
            match self { Step::Kernel(d) => d.text(), Step::Blas(b) => b.text(), Step::Refused(k) => format!("{k}") }
        }
    }

    impl Tape {
        /// Op `i`'s steps as a golden holds them, a line each: a launch's or a product's text, a refusal's
        pub(crate) fn step_lines(&self, i: usize) -> Vec<String> {
            self.steps[self.places(i)].iter().map(|step| match step {
                Step::Refused(k) => format!("refused: {}", self.refused[*k as usize]),
                step => step.text(),
            }).collect()
        }

        /// How many steps and relocations it holds
        pub(crate) fn lowered(&self) -> (usize, usize) { (self.steps.len(), self.relocs.len()) }

        /// Its first relocation four bytes on: a wrong one, for the tests of what holds them
        pub(crate) fn skew(&mut self) { self.relocs[0].add += 4; }
    }

    /// A product of the matrices at `a` and `b` into `c`, as a step
    fn product(a: usize, b: usize, c: usize) -> Step {
        let mut step = None;
        let gemm = Gemm::Lt { k: 2, n: 2, m: 2 };
        lower_blas(&mut |made| step = Some(Step::of(made)), gemm, a as *const _, b as *const _, c as *mut _)
            .expect("a product");
        step.expect("handed over")
    }

    fn tensor(at: usize, ty: Ty, ne: [i64; 4]) -> Tensor {
        let e = ty.size();
        let nb = [e, e * ne[0] as usize, e * (ne[0] * ne[1]) as usize, e * (ne[0] * ne[1] * ne[2]) as usize];
        Tensor { t: T { data: at as *mut c_void, ty, ne, nb }, root: 0, offs: 0 }
    }

    /// `lk` over `dst` and `src` pushed onto `t` under `name`
    fn push(t: &mut Tape, lk: Lk, dst: u32, src: &[u32], name: &str) {
        let mut srcs = [NONE; MAX_SRC];
        srcs[..src.len()].copy_from_slice(src);
        let mut n = [0u8; 32];
        n[..name.len()].copy_from_slice(name.as_bytes());
        t.push(lk, dst, srcs, n);
    }

    /// Two launches over a weight, a cache and a plan's scratch, at `base` + the same offsets in the scratch.
    fn tape(base: usize) -> Tape {
        let tensors = vec![tensor(base + 0x100, Ty::F32, [8, 2, 1, 1]), tensor(base, Ty::F32, [8, 2, 1, 1]),
                           tensor(0x1000_0040, Ty::F32, [8, 1, 1, 1]), tensor(0x2000_0000, Ty::F16, [8, 2, 1, 1])];
        let mut t = Tape { tensors, ..Tape::default() };
        push(&mut t, Lk::RmsNorm { eps: 1e-6 }, 0, &[1, 2], "node_17");
        push(&mut t, Lk::Copy, 3, &[0, NONE, 3], "copy");
        t
    }

    fn registry(base: usize) -> Registry {
        let mut r = Registry::default();
        r.add("w:blk.0.attn_norm.weight".into(), 0x1000_0000, 0x100);
        r.add("dsa[3]".into(), 0x2000_0000, 0x10_0000);
        r.add("region:scratch".into(), base, 0x1000);
        r
    }

    #[test]
    fn the_canonical_tape_names_launches_and_memory_never_addresses() {
        let reg = registry(0x7000_0000);
        assert_eq!(tape(0x7000_0000).canon(&reg),
                   "tape ops=2\n\
                    0 rms_norm p=bd378635 d=F32[8,2,1,1][4,32,64,64]@region:scratch+0x100 \
                    s0=F32[8,2,1,1][4,32,64,64]@region:scratch+0x0 \
                    s1=F32[8,1,1,1][4,32,32,32]@w:blk.0.attn_norm.weight+0x40\n\
                    1 copy p=- d=F16[8,2,1,1][2,16,32,32]@dsa[3]+0x0 \
                    s0=F32[8,2,1,1][4,32,64,64]@region:scratch+0x100 s1=- \
                    s2=F16[8,2,1,1][2,16,32,32]@dsa[3]+0x0 n=copy\n");
        assert_eq!(reg.misses(), 0);
        // the same tape where the scratch is somewhere else: the same text
        assert_eq!(tape(0x9100_0000).canon(&registry(0x9100_0000)), tape(0x7000_0000).canon(&reg));
    }

    #[test]
    fn an_unknown_address_is_a_counted_question_mark() {
        let reg = registry(0x7000_0000);
        let mut t = tape(0x7000_0000);
        t.tensors[2].t.data = 0x1000_0100 as *mut c_void; // one past the weight
        let text = t.canon(&reg);
        assert!(!text.contains("attn_norm") && text.contains("[4,32,32,32]@?\n"), "{text}");
        assert_eq!(reg.misses(), 1);
    }

    #[test]
    fn ggml_auto_names_are_left_out() {
        assert!(auto_named("node_0") && auto_named("node_3383") && auto_named("leaf_12"));
        assert!(!auto_named("node_") && !auto_named("node_x") && !auto_named("copy") && !auto_named("sa-rust-3"));
        assert!(!auto_named("blk.3.attn_q.weight#foldt") && !auto_named("node_1 (view)"));
    }

    /// A placeholder names its operand and an offset within its tensor, and nothing else is one: a device address, a
    /// null, an operand past the sources, an offset of 2^48 or more, and one a lowering took backwards out of its
    /// tensor
    #[test]
    fn a_placeholder_is_its_operand_and_an_offset() {
        for n in 1..=MAX_SRC + 1 {
            let p = placeholder(n) as usize;
            assert_eq!((placed(p), placed(p + 0x1234_5678)), (Some((n, 0)), Some((n, 0x1234_5678))));
            assert_eq!(placed(p + (1 << OFFSET) - 1), Some((n, (1 << OFFSET) - 1)), "the last offset");
            assert_eq!((placed(p + (1 << OFFSET)), placed(p - 1)), (None, None), "operand {n}: out of its tensor");
        }
        assert_eq!(placeholder(1) as usize, PLACE | 1 << SLOT, "bit 63 and the operand from bit 56");
        for p in [0, 0x7f12_3456_7000, PLACE, PLACE | (MAX_SRC + 2) << SLOT, 1 << SLOT, usize::MAX] {
            assert_eq!(placed(p), None, "{p:#x}");
        }
    }

    /// What `relocate` makes of a step's pointer arguments, on launches made by hand: every operand's placeholder is
    /// its tensor's relocation -- the output's and each source's up to the last, in fields of every kind (kda_scan's
    /// In, InOut and Out, exl3_rot's Maybe and MaybeOut), an offset of 4 GiB and more its add whole, a null none --
    /// and `patch` points each there; an argument that is no operand's placeholder (a device address, an absent
    /// source's, an operand past the sources, an offset taken backwards out of its tensor) is the lowering's bug: an
    /// Err that names the launch and the argument, the launch's steps and relocations dropped, those before it kept
    #[test]
    fn a_pointer_that_is_no_operand_s_is_refused() {
        let at = |k: usize| 0x10_0000 * (k + 1);
        let tensors = (0..=MAX_SRC).map(|k| tensor(at(k), Ty::F32, [8, 1, 1, 1])).collect();
        let mut t = Tape { tensors, ..Tape::default() };
        let mut srcs = [NONE; MAX_SRC];
        for (k, j) in srcs.iter_mut().enumerate() {
            *j = k as u32 + 1;
        }
        let p = |n: usize, add: usize| (placeholder(n) as usize + add) as *mut f32;
        let scan = kda_scan(p(2, 4), p(3, 0), p(4, 0), p(5, 0), p(6, 0), p(7, 0), p(8, 0), p(9, 0), p(10, 0).cast(), 1,
                            1, 1, 1.0, 1, 0);
        let rot = exl3_rot(p(11, 0), p(2, 1 << 33), null(), null_mut(), p(1, 8).cast(), 128, 1);
        t.steps.extend([Step::Kernel(scan.expect("a launch")), Step::Kernel(rot.expect("a launch")),
                        product(p(3, 0) as usize, p(2, 16) as usize, p(1, 0) as usize)]);
        assert_eq!(t.relocate(0, 0, &srcs), Ok(()));
        let mut want: Vec<(u32, u32, usize)> = (1..=9).map(|k| (0, k, if k == 1 { 4 } else { 0 })).collect();
        want.extend([(1, 10, 0), (1, 1, 1 << 33), (1, 0, 8), (2, 2, 0), (2, 1, 16), (2, 0, 0)]);
        assert_eq!(t.relocs.iter().map(|r| (r.step, r.t, r.add)).collect::<Vec<_>>(), want);
        assert_eq!(t.patch(), Ok(()));
        let pointers = |t: &Tape, k: usize| match &t.steps[k] {
            Step::Kernel(d) => d.pointers().map(|(_, p)| p).collect::<Vec<_>>(),
            Step::Blas(b) => b.pointers().map(|(_, p)| p).collect(),
            Step::Refused(_) => vec![],
        };
        assert_eq!(pointers(&t, 0), [at(1) + 4, at(2), at(3), at(4), at(5), at(6), at(7), at(8), at(9)]);
        assert_eq!(pointers(&t, 1), [at(10), at(1) + (1 << 33), 0, 0, at(0) + 8]);
        assert_eq!(pointers(&t, 2), [at(2), at(1) + 16, at(0)]);
        srcs[2] = NONE;
        let step = |a: usize, b: usize, y: usize| {
            Step::Kernel(add_f32(a as *const f32, b as *const f32, y as *mut f32, 8).expect("a launch"))
        };
        let (steps, relocs) = t.lowered();
        for wrong in [0x7f12_3456_7000, placeholder(4) as usize, PLACE | (MAX_SRC + 2) << SLOT,
                      placeholder(2) as usize - 4] {
            for (made, what) in [(step as fn(usize, usize, usize) -> Step, "add_f32"), (product, "dense_gemm")] {
                t.steps.push(made(placeholder(2) as usize, placeholder(3) as usize, placeholder(1) as usize));
                t.steps.push(made(placeholder(2) as usize, wrong, placeholder(1) as usize));
                assert_eq!(t.relocate(steps, 0, &srcs),
                           Err(format!("{what}: argument b points at none of the launch's tensors")), "{wrong:#x}");
                assert_eq!(t.lowered(), (steps, relocs), "{wrong:#x}: the launch's steps and relocations dropped");
            }
        }
    }

    /// The steps of `tape`'s two launches at `base`, as its tensors lie there
    fn steps(base: usize) -> Vec<Vec<String>> {
        let mut t = tape(base);
        t.patch().expect("bound");
        (0..2).map(|i| t.step_lines(i)).collect()
    }

    /// `tape`'s two launches lowered and patched afresh over `t`'s tensors where they lie now
    fn moved(t: &Tape) -> Tape {
        let mut fresh = tape(0);
        fresh.tensors.clone_from(&t.tensors);
        fresh.patch().expect("bound");
        fresh
    }

    /// A tape lowers each launch as it is pushed: a step with a placeholder in each pointer argument and a
    /// relocation for each, patched to where the tensors lie, again after they move, and held to what the same
    /// launch makes of the tensors themselves; a relocation's tensor, add or place changed, or one left out, is not
    #[test]
    fn steps_are_patched_where_the_tensors_lie() {
        let mut t = tape(0x7000_0000);
        // before any patch: the output operand 1, source k operand k + 2, the gate absent (the plain kernel)
        let line = t.step_lines(0).remove(0);
        assert!(line.starts_with("rms_norm_256 grid 2x1x1 block 256 ") && line.ends_with(
            " x=0x8200000000000000 w=0x8300000000000000 y=0x8100000000000000 ncols=0x8 stride=0x8 eps=0x358637bd"),
                "{line}");
        assert_eq!(t.lowered(), (2, 5));
        assert_eq!(t.relocs[..3], [Reloc { step: 0, t: 1, add: 0, at: 0 }, Reloc { step: 0, t: 2, add: 0, at: 8 },
                                   Reloc { step: 0, t: 0, add: 0, at: 16 }]);
        assert!(t.relowered(true).is_err(), "placeholders are not the tensors' addresses");
        t.patch().expect("bound");
        assert_eq!(t.relowered(true), Ok(()));
        assert!(t.step_lines(0)[0].contains(" x=0x70000000 w=0x10000040 y=0x70000100 "), "{:?}", t.step_lines(0));
        let copy = t.step_lines(1).remove(0);
        assert!(copy.starts_with("copy_fh ") && copy.contains(" x=0x70000100 y=0x20000000 "), "{copy}");
        // moved: the scratch's two tensors elsewhere, the others where they were
        for k in [0, 1] {
            t.tensors[k].t.data = (t.tensors[k].t.data as usize + 0x2100_0000) as *mut c_void;
        }
        assert!(t.relowered(true).is_err(), "moved and not patched");
        t.patch().expect("bound");
        assert_eq!(t.relowered(true), Ok(()));
        assert_eq!((0..2).map(|i| t.step_lines(i)).collect::<Vec<_>>(), steps(0x9100_0000));
        // the controls: every tensor moved, and each relocation in turn pointing at another tensor, a byte further,
        // written at another argument, or left out
        for k in 0..t.relocs.len() {
            let good = t.relocs[k];
            let other = Reloc { t: (good.t + 1) % 4, ..good };
            let wrongs = [Some(other), Some(Reloc { add: good.add + 1, ..good }),
                          Some(Reloc { at: (good.at + 8) % 24, ..good }), None];
            for wrong in wrongs {
                for x in &mut t.tensors {
                    x.t.data = (x.t.data as usize + 0x40) as *mut c_void;
                }
                match wrong {
                    Some(wrong) => t.relocs[k] = wrong,
                    None => { t.relocs.remove(k); }
                }
                t.patch().expect("bound");
                assert!(t.relowered(true).is_err(), "relocation {k} as {wrong:?}");
                // lowered afresh where the tensors lie now (a wrong place may have overwritten a value)
                t = moved(&t);
                assert_eq!((t.relowered(true), t.relocs[k]), (Ok(()), good), "relocation {k} again");
            }
        }
    }

    /// A lowering offsets a placeholder within its tensor, and the offset is its relocation's add: the second copy of
    /// a concat of rows lands after the first's rows, and a gather of more rows than a grid takes is one launch for
    /// each 65,535, each on its slice of the indices and of the output
    #[test]
    fn an_offset_is_the_relocation_s_add() {
        let tensors = vec![tensor(0x1000, Ty::F32, [8, 2, 1, 1]), tensor(0x2000, Ty::F32, [8, 3, 1, 1]),
                           tensor(0x3000, Ty::F32, [8, 5, 1, 1]), tensor(0x10_0000, Ty::F16, [4, 10, 1, 1]),
                           tensor(0x20_0000, Ty::I32, [70000, 1, 1, 1]),
                           tensor(0x4000_0000, Ty::F32, [4, 70000, 1, 1])];
        let mut t = Tape { tensors, ..Tape::default() };
        push(&mut t, Lk::ConcatRows, 2, &[0, 1], "rows");
        push(&mut t, Lk::GatherRows, 5, &[3, 4], "gather");
        assert_eq!(t.lowered(), (4, 10));
        let adds = |t: &Tape| t.relocs.iter().map(|r| (r.step, r.t, r.add)).collect::<Vec<_>>();
        // the copies: a, then the output; b, then the output two rows of 8 floats on
        assert_eq!(adds(&t)[..4], [(0, 0, 0), (0, 2, 0), (1, 1, 0), (1, 2, 64)]);
        // the gathers: x, the indices and the output, the second launch's 65,535 indices and rows of 4 floats on
        assert_eq!(adds(&t)[4..], [(2, 3, 0), (2, 4, 0), (2, 5, 0), (3, 3, 0), (3, 4, 65535 * 4), (3, 5, 65535 * 16)]);
        let lines = t.step_lines(1);
        assert!(lines[0].starts_with("gather_rows_f16 grid 1x65535x1 ") && lines[1].contains(" grid 1x4465x1 "),
                "{lines:?}");
        t.patch().expect("bound");
        assert_eq!(t.relowered(true), Ok(()));
        // the check holds a launch of several steps, each step: every relocation of the two second steps in turn
        for k in [2, 3, 7, 8, 9] {
            t.relocs[k].add += 4;
            t.patch().expect("bound");
            assert!(t.relowered(true).is_err(), "relocation {k} four bytes on");
            t.relocs[k].add -= 4;
        }
        t.patch().expect("bound");
        assert_eq!(t.relowered(true), Ok(()));
        assert!(t.step_lines(0)[1].contains(" x=0x2000 y=0x3040 "), "{:?}", t.step_lines(0));
        assert!(t.step_lines(1)[1].contains(&format!(" idx={:#x} y={:#x} ", 0x20_0000 + 65535 * 4,
                                                     0x4000_0000 + 65535 * 16)), "{:?}", t.step_lines(1));
    }

    /// A product of a BLAS library is held as a launch is: one step, its operands placeholders with a relocation each,
    /// pointed where the tensors lie; a relocation's tensor, add or place changed, or a product of another number, is
    /// not what the launch makes. An operand linked at null is the patch's Err; one that is absent, or a weight of no
    /// inputs, by which its rows are counted, the launch's refusal. And a step is no larger for it
    #[test]
    fn a_product_is_relocated_as_a_launch_is() {
        let tensors = vec![tensor(0x1000, Ty::F16, [3, 5, 1, 1]), tensor(0x2000, Ty::F16, [3, 4, 1, 1]),
                           tensor(0x3000, Ty::F16, [4, 5, 1, 1]), tensor(0x4000, Ty::F16, [0, 4, 1, 1])];
        let mut t = Tape { tensors, ..Tape::default() };
        let rb = Lk::DenseGemmRb { nn: true, f32acc: false };
        push(&mut t, rb, 0, &[1, 2], "product");
        let held = [Reloc { step: 0, t: 1, add: 0, at: 0 }, Reloc { step: 0, t: 2, add: 0, at: 8 },
                    Reloc { step: 0, t: 0, add: 0, at: 16 }];
        assert_eq!((t.lowered(), &t.relocs[..]), ((1, 3), &held[..]));
        t.patch().expect("bound");
        assert_eq!(t.relowered(true), Ok(()));
        let line = t.step_lines(0).remove(0);
        assert!(line.starts_with("Roc(Gemm { k: 4, n: 3, m: 5, ") && line.ends_with(" a=0x2000 b=0x3000 c=0x1000"),
                "{line}");
        assert_eq!(t.reaches().collect::<Vec<_>>(), [(0, 1, Kind::In), (0, 2, Kind::In), (0, 0, Kind::Out)]);
        // the same library's product of the same three operands, but for a row of the second factor's
        t.tensors[2].t.ne[1] = 6;
        assert!(t.relowered(true).is_err(), "a product of another number");
        t.tensors[2].t.ne[1] = 5;
        for (k, good) in held.into_iter().enumerate() {
            for wrong in [Reloc { t: (good.t + 1) % 3, ..good }, Reloc { add: 2, ..good },
                          Reloc { at: (good.at + 8) % 24, ..good }] {
                t.relocs[k] = wrong;
                for x in &mut t.tensors {
                    x.t.data = (x.t.data as usize + 0x40) as *mut c_void;
                }
                t.patch().expect("bound");
                assert!(t.relowered(true).is_err(), "relocation {k} as {wrong:?}");
                t.relocs[k] = good;
                t.patch().expect("bound");
                assert_eq!(t.relowered(true), Ok(()), "relocation {k} again");
            }
        }
        t.tensors[2].t.data = null_mut();
        assert_eq!(t.patch(), Err("tape tensor 2: linked at null, an operand of dense_gemm_rb".to_string()));
        t.clear();
        t.tensors.extend(tape(0).tensors);
        for (k, (lk, srcs, refusal)) in [(rb, &[1][..], "dense_gemm_rb: a null operand"),
                                         (Lk::DenseGemm, &[1], "dense_gemm: a null operand"),
                                         (rb, &[], "dense_gemm_rb: a weight of no inputs"),
                                         (Lk::DenseGemm, &[], "dense_gemm: a weight of no inputs")]
            .into_iter().enumerate() {
            push(&mut t, lk, 0, srcs, "refused");
            assert_eq!(t.step_lines(k), [format!("refused: {refusal}")]);
        }
        assert_eq!((t.lowered(), size_of::<Step>()), ((4, 0), 144), "a step's bytes");
    }

    /// A run issues each op's steps once, in the ops' order and an op's in the order its lowering made them, as `patch`
    /// left them, a BLAS library's product where its op stands among the kernels' launches (`tapped`: no host has the
    /// kernels or the libraries): ops of two steps, one, five and none. One op alone is its own steps, as the audit
    /// issues it. The kernels and the stream are asked for once, before the first step, and by no run of no step; a
    /// step is issued from a bound tape alone: not before a patch, not after a push, and not where a patch found an
    /// operand linked at null. And an Err names the op its step is of, past one with no steps, and ends the run
    #[test]
    fn a_run_issues_each_step_once_in_order() {
        let experts = |at: usize| [tensor(at, Ty::I16, [32, 48, 12, 6]), tensor(at + 0x100, Ty::F32, [192, 6, 1, 1]),
                                   tensor(at + 0x200, Ty::F32, [768, 6, 1, 1])];
        let ([g, gsuh, gsvh], [u, usuh, usvh]) = (experts(0xa000), experts(0xb000));
        let tensors = vec![tensor(0x1000, Ty::F32, [8, 2, 1, 1]), tensor(0x2000, Ty::F32, [8, 3, 1, 1]),
                           tensor(0x3000, Ty::F32, [8, 5, 1, 1]), tensor(0x4000, Ty::F32, [8, 4, 3, 1]),
                           tensor(0x5000, Ty::F32, [8, 9, 3, 1]), tensor(0x6000, Ty::F32, [4, 9, 3, 1]),
                           tensor(0x7000, Ty::F32, [768, 5, 15, 1]), tensor(0x8000, Ty::F32, [192, 1, 15, 1]),
                           tensor(0x9000, Ty::I32, [5, 15, 1, 1]), g, u, gsuh, usuh, gsvh, usvh,
                           tensor(0xc000, Ty::I32, [91, 1, 1, 1]), tensor(0xd000, Ty::F16, [57600, 1, 1, 1]),
                           tensor(0xe000, Ty::F32, [192, 64, 0, 1]), tensor(0xf000, Ty::F32, [8, 5, 1, 1])];
        let mut t = Tape { tensors, ..Tape::default() };
        push(&mut t, Lk::ConcatRows, 2, &[0, 1], "rows");
        push(&mut t, Lk::Sgemm, 5, &[3, 4], "product");
        push(&mut t, Lk::Exl3MoeGu { n_used: 5 }, 6, &[7, 8, 9, 10, 11, 12, 13, 14, 15, 16], "experts");
        push(&mut t, Lk::SparseAttn { scale: 1.0, layer: 63 }, 2, &[17, 16, 8, 0], "no token");
        push(&mut t, Lk::Add, 18, &[2, 2], "sum");
        push(&mut t, Lk::Sgemm, 5, &[3, 4], "last");
        assert_eq!(t.ends, [2, 3, 8, 8, 9, 10]);
        let unbound = Err("a lowered launch of a tape that is not bound".to_string());
        assert_eq!(tapped(|| unsafe { t.run(null_mut()) }), (unbound.clone(), vec![]), "before any patch");
        assert_eq!(tapped(|| unsafe { t.launch(1, null_mut()) }), (unbound.clone(), vec![]), "the product alone");
        t.patch().expect("bound");
        let (ran, issued) = tapped(|| unsafe { t.run(null_mut()) });
        let held: Vec<Vec<String>> = (0..6).map(|i| t.step_lines(i)).collect();
        assert_eq!((ran, issued.iter().map(Step::text).collect::<Vec<_>>()), (Ok(()), held.concat()));
        let lines: Vec<&str> = held.iter().flatten().map(String::as_str).collect();
        for (line, (begins, holds)) in lines.iter().zip([
            ("copy_ff ", " x=0x1000 y=0x3000 "), ("copy_ff ", " x=0x2000 y=0x3040 "),
            ("Hip { half: false, m: 4, n: 9, k: 8, ", "batch: 3 } a=0x4000 b=0x5000 c=0x6000"),
            ("exl3_moe_route ", " ids=0x9000 "), ("exl3_moe_gather ", " suh=0xa100 "),
            ("exl3_moe_gemm2 ", " trellis=0xa000 "), ("exl3_moe_gather ", " suh=0xb100 "),
            ("exl3_moe_gemm2 ", " trellis=0xb000 "), ("add_f32 ", " a=0x3000 b=0x3000 y=0xf000 "),
            ("Hip { half: false, m: 4, n: 9, k: 8, ", "batch: 3 } a=0x4000 b=0x5000 c=0x6000")]) {
            assert!(line.starts_with(begins) && line.contains(holds), "{begins}{holds}: {lines:#?}");
        }
        for (i, held) in held.iter().enumerate() {
            let (ran, alone) = tapped(|| unsafe { t.launch(i, null_mut()) });
            assert_eq!((ran, alone.iter().map(Step::text).collect::<Vec<_>>()), (Ok(()), held.clone()), "op {i}");
        }
        // off a tap the kernels are asked for, which no host has, but not by an op of no step
        let unloaded = unsafe { t.run(null_mut()) }.expect_err("no kernels on a host");
        assert!(unloaded.starts_with("the kernels are not loaded: "), "{unloaded}");
        assert_eq!(unsafe { t.launch(3, null_mut()) }, Ok(()));
        // a push after the patch: the new op's steps hold placeholders; its refusal names it, neither the op of no step
        // nor the op after it, whose step is not issued
        push(&mut t, Lk::Copy, 0, &[1], "short");
        push(&mut t, Lk::Add, 18, &[2, 2], "after");
        assert_eq!(tapped(|| unsafe { t.run(null_mut()) }), (unbound.clone(), vec![]), "after a push");
        t.patch().expect("bound");
        let short = Err("launch 6 ('short'): copy: [8, 3, 1, 1] into [8, 2, 1, 1]".to_string());
        let (ran, before) = tapped(|| unsafe { t.run(null_mut()) });
        assert_eq!((ran, before), (short, issued), "every step before the refusal, none after it");
        // an operand linked at null: the patch's Err, and the tape stays unbound
        t.tensors[1].t.data = null_mut();
        assert_eq!(t.patch(), Err("tape tensor 1: linked at null, an operand of copy".to_string()));
        assert_eq!(tapped(|| unsafe { t.run(null_mut()) }), (unbound.clone(), vec![]), "after a patch that failed");
        t.tensors[1].t.data = 0x2000 as *mut c_void;
        t.patch().expect("bound");
        // unbound again where its tensors are about to be linked, and cleared: then it runs with nothing
        t.unbind();
        assert_eq!(tapped(|| unsafe { t.run(null_mut()) }), (unbound, vec![]), "unbound");
        t.patch().expect("bound");
        t.clear();
        assert_eq!((t.bound, unsafe { t.run(null_mut()) }), (false, Ok(())), "cleared");
    }

    /// lid holds its slot's width to its tensors where it is lowered: a width of all the cache's rows is taken, and
    /// none, one past them, or at decode another than the score plane is made for is the launch's one step, a refusal
    /// that a run raises there
    #[test]
    fn lid_refuses_a_width_its_tensors_do_not_hold() {
        let widths = [(300, true, 2), (300, false, 1), (301, false, 0), (0, false, 0), (299, true, 0)];
        for (p_slot, decode, held) in widths {
            let tensors = vec![tensor(0x1000, Ty::I32, [24, 2, 1, 1]), tensor(0x2000, Ty::F32, [4096, 2, 1, 1]),
                               tensor(0x3000, Ty::F16, [128, 300, 1, 1]), tensor(0x4000, Ty::F32, [32, 2, 1, 1]),
                               tensor(0x5000, Ty::F32, [1, 2, 1, 1]), tensor(0x6000, Ty::F32, [600, 1, 1, 1]),
                               tensor(0x7000, Ty::I32, [2, 1, 1, 1])];
            let mut t = Tape { tensors, ..Tape::default() };
            let lid = LidParams { k: 24, splits: 1, layer: 3, decode, p_slot };
            push(&mut t, Lk::Lid(lid), 0, &[1, 2, 3, 4, 5, 6], "lid");
            t.patch().expect("bound");
            let text = format!("width {p_slot} pools, a cache of 300 rows, a scratch of 600 for 2 queries");
            let ran = if held > 0 { Ok(()) } else { Err(format!("launch 0 ('lid'): {text}")) };
            let (got, issued) = tapped(|| unsafe { t.run(null_mut()) });
            assert_eq!((got, issued.len(), t.lowered().0), (ran, held, held.max(1)), "{lid:?}: {:?}", t.step_lines(0));
        }
    }

    /// What a launch's lowering refuses is its last step, after those it made, and the run's Err at that step: a
    /// copy between tensors of other sizes makes none, the second copy of a concat of rows follows the first
    #[test]
    fn a_refusal_is_the_launch_s_last_step() {
        let tensors = vec![tensor(0x1000, Ty::F32, [8, 2, 1, 1]), tensor(0x2000, Ty::F32, [8, 3, 1, 1]),
                           tensor(0x3000, Ty::I32, [8, 1, 1, 1]), tensor(0x4000, Ty::F32, [8, 3, 1, 1])];
        let mut t = Tape { tensors, ..Tape::default() };
        push(&mut t, Lk::Copy, 0, &[1], "short");
        push(&mut t, Lk::ConcatRows, 3, &[0, 2], "rows");
        push(&mut t, Lk::Add, 3, &[1, 1], "sum");
        assert_eq!(t.step_lines(0), ["refused: copy: [8, 3, 1, 1] into [8, 2, 1, 1]"]);
        assert_eq!(t.step_lines(1), ["refused: concat_rows: b's shape"]);
        assert_eq!(t.step_lines(2).len(), 1);
        t.patch().expect("bound");
        assert_eq!(t.relowered(true), Ok(()));
        // the control: a kept refusal in other words than the launch's own, held only where refused launches are
        t.refused[1].push('!');
        assert!(t.relowered(true).is_err_and(|e| e.starts_with("launch 1 ('concat_rows'): step 0 of 1 ")), "held");
        assert_eq!(t.relowered(false), Ok(()), "a refused launch left out");
        t.refused[1].pop();
        let short = Err("launch 0 ('short'): copy: [8, 3, 1, 1] into [8, 2, 1, 1]".to_string());
        assert_eq!(tapped(|| unsafe { t.launch(0, null_mut()) }), (short.clone(), vec![]));
        assert_eq!(tapped(|| unsafe { t.run(null_mut()) }), (short, vec![]));
        // a launch refused after its first step: that step is kept and relocated, the refusal after it
        t.clear();
        t.tensors.extend([tensor(0x1000, Ty::F32, [8, 2, 1, 1]), tensor(0x2000, Ty::F32, [8, 3, 2, 1]),
                          tensor(0x3000, Ty::F32, [8, 8, 1, 1])]);
        push(&mut t, Lk::ConcatRows, 2, &[0, 1], "rows");
        let lines = t.step_lines(0);
        assert!(lines.len() == 2 && lines[0].starts_with("copy_ff ") && lines[0].contains(" x=0x82000"), "{lines:?}");
        assert_eq!(lines[1], "refused: copy: [8, 3, 2, 1] into [8, 3, 1, 1]");
        assert_eq!(t.lowered(), (2, 2));
        t.patch().expect("bound");
        assert_eq!(t.relowered(true), Ok(()));
        assert!(t.step_lines(0)[0].contains(" x=0x1000 y=0x3000 "), "{:?}", t.step_lines(0));
        // and the run issues that step, as patched, before it raises the refusal
        let (ran, issued) = tapped(|| unsafe { t.launch(0, null_mut()) });
        assert_eq!(ran, Err("launch 0 ('rows'): copy: [8, 3, 2, 1] into [8, 3, 1, 1]".to_string()));
        let issued: Vec<String> = issued.iter().map(Step::text).collect();
        assert_eq!(issued[..], t.step_lines(0)[..1], "the first copy, then the refusal");
        // cleared, it holds nothing and keeps what it grew to
        t.clear();
        assert_eq!((t.lowered(), t.ops.len(), t.ends.len(), t.refused.len()), ((0, 0), 0, 0, 0));
        assert!(t.steps.capacity() >= 2 && t.relocs.capacity() >= 2);
    }
}
