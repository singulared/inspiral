//! The split-k counters of `exl3_linear`, `exl3_linear_ids` and `exl3_linear_shared`, in a type of their own: the
//! runtime makes and zeroes them, and nothing else can stand in their place.

use crate::backend::Backend;
use crate::mem::fill;
#[cfg(any(test, feature = "test-support"))]
use crate::mem::Packed;
use crate::rec::{Desc, Ext, Rec, Tn};
use crate::tensor::Ty;

/// The counters' name in a recording and in a dump's registry
const NAME: &str = "exl3.counters";

/// Counters in the device's memory, for every EXL3 linear of a model. Each kernel splits a product into blocks, and the
/// blocks of one group count themselves there: the last one adds the parts up and sets its counter back to zero. So the
/// kernels need zeros before the first launch and leave zeros after each. Over any other memory the products would be
/// wrong, and the memory would be written.
///
/// The memory is an allocation of its own, and no function gives out its `Ext`, so no copy, `fill` or feed reaches it.
/// Its node can be had from a recording (`Rec::src`), but it is I32, and the builders that write a tensor they are
/// given (`copy`, `set_rows`, `kda_scan`, `kda_put`, `ngram_keep`, `ngram_put`) take f32, or f16 too, and refuse it. A
/// clone is another handle to the same counters. The memory is freed with the last of them: the handles, the recordings
/// that took one, and the plans of those.
///
/// ```
/// # use inspiral_runtime::ops::{counters::Exl3Counters, exl3::exl3_linear, weights::Exl3Matrix};
/// # use inspiral_runtime::{backend::Backend, rec::{Rec, Tn}};
/// unsafe fn product(be: &Backend, r: &Rec, x: Tn, w: Exl3Matrix) -> Result<Tn, String> {
///     let counters = Exl3Counters::new(be, 1024)?;
///     unsafe { exl3_linear(r, x, w, &counters) }
/// }
/// ```
///
/// A tensor of the recording does not stand for them:
///
/// ```compile_fail,E0308
/// # use inspiral_runtime::ops::{counters::Exl3Counters, exl3::exl3_linear, weights::Exl3Matrix};
/// # use inspiral_runtime::{backend::Backend, rec::{Rec, Tn}, tensor::Ty};
/// unsafe fn product(be: &Backend, r: &Rec, x: Tn, w: Exl3Matrix) -> Result<Tn, String> {
///     let counters = r.leaf(Ty::I32, &[1024])?;
///     unsafe { exl3_linear(r, x, w, &counters) }
/// }
/// ```
///
/// Nor are they made of a persistent tensor that something else may write:
///
/// ```compile_fail,E0423
/// # use inspiral_runtime::{ops::counters::Exl3Counters, rec::Ext};
/// fn made(e: Ext) -> Exl3Counters { Exl3Counters(e) }
/// ```
///
/// And the tensor inside is not to be had:
///
/// ```compile_fail,E0616
/// # use inspiral_runtime::{ops::counters::Exl3Counters, rec::Ext};
/// fn inside(c: &Exl3Counters) -> &Ext { &c.0 }
/// ```
#[derive(Clone)]
pub struct Exl3Counters(Ext);

impl Exl3Counters {
    /// `n` counters, zeroed and waited for: as many as the widest launch has groups (`kernels::exl3_counters`; for
    /// `exl3_linear_ids` and `exl3_linear_shared` those of each slot). One set does for all launches, as no two of them
    /// overlap: a stream runs them in turn, and a run waits for its stream before it returns, so that another Backend's
    /// run on this thread comes after it. Err where there is no memory for them, and for a count of 0.
    pub fn new(be: &Backend, n: usize) -> Result<Exl3Counters, String> {
        // a count past an i64 is a dim below 0 here, which `packed` refuses
        let d = Desc::new(Ty::I32, &[n as i64]);
        let mem = be.packed([d], NAME, true)?;
        mem.register(format_args!("{NAME}"));
        let counters = mem.ext(0, d).named(NAME);
        fill(&counters, 0, d.nbytes(), 0)?;
        Ok(Exl3Counters(counters))
    }

    /// Counters of a fake's, for test fixtures that record and never run: `n` at the address `at`, none of their own.
    ///
    /// # Safety
    /// `Packed::fake`'s, for the `n` I32s at `at`. And a launch over them needs zeros there.
    #[cfg(any(test, feature = "test-support"))]
    pub unsafe fn fake(at: usize, n: usize) -> Exl3Counters {
        let d = Desc::new(Ty::I32, &[n as i64]);
        // SAFETY: this fn's own condition
        Exl3Counters(unsafe { Packed::fake(at, d.nbytes()) }.ext(0, d).named(NAME))
    }

    /// How many there are
    pub(super) fn count(&self) -> i64 { self.0.d.ne[0] }

    /// Their node in `ctx`, one a recording
    pub(super) fn tensor(&self, ctx: &Rec) -> Tn { ctx.external(&self.0) }
}

#[cfg(test)]
mod tests {
    use super::Exl3Counters;
    use crate::backend::{Backend, Checks, ExecOpts};
    use crate::kernels::exl3_counters;
    use crate::mem::d2h;
    use crate::ops::copy::{copy, set_rows};
    use crate::ops::exl3::{exl3_linear, exl3_linear_ids, exl3_linear_shared, exl3_share};
    use crate::ops::kda::{kda_put, kda_scan};
    use crate::ops::weights::{Exl3Matrix, Exl3Stack};
    use crate::rec::{Desc, Rec, Tn};
    use crate::tensor::Ty::{F32, I16, I32};
    use crate::tests::non_test;

    fn backend(checks: Checks) -> Backend {
        Backend::new(false, ExecOpts { checks, ..ExecOpts::default() }).expect("a CPU backend")
    }

    /// One row of 256 through a matrix of 16 x 16 tiles
    fn product(r: &Rec, c: &Exl3Counters) -> Result<Tn, String> {
        let t = |ty, ne: &[i64]| r.input(ty, ne).expect("an input");
        let (x, trellis, suh, svh) = (t(F32, &[256]), t(I16, &[32, 16, 16]), t(F32, &[256]), t(F32, &[256]));
        unsafe { exl3_linear(r, x, Exl3Matrix::new(r, trellis, suh, svh)?, c) }
    }

    /// The memory comes with every byte 0xA5 in the tests (`Packed::host`), and the counters are zeros of the count
    /// asked for, I32 under their name. None, and more than there is memory for, are refused
    #[test]
    fn the_counters_are_made_zero() {
        let be = backend(Checks::Off);
        for n in [1, 300, 1024] {
            let c = Exl3Counters::new(&be, n).expect("counters");
            let mut bytes = vec![1; 4 * n];
            let made = (c.count(), c.0.d, c.0.name.to_string());
            assert_eq!(made, (n as i64, Desc::new(I32, &[n as i64]), "exl3.counters".into()));
            assert_eq!((d2h(&c.0, 0, &mut bytes), bytes.iter().all(|&b| b == 0)), (Ok(()), true), "{n} counters");
        }
        for n in [0, i64::MAX as usize, 1 << 63, usize::MAX] {
            let refused = Exl3Counters::new(&be, n).err().unwrap_or_else(|| panic!("{n} counters made"));
            assert!(refused.starts_with("could not allocate exl3.counters"), "{refused}");
        }
    }

    /// What this file gives of the counters, held as text: two makers, one of them `unsafe` and the tests' alone, their
    /// count and their node, and no trait's impl; so no function of this file gives their Ext, which a copy could
    /// write, and those of the others are lib.rs's `handles_come_from_their_owners`'s to hold. And their name in a
    /// dump's registry, which no test turns on
    #[test]
    fn no_function_here_gives_their_ext() {
        let code = non_test(include_str!("counters.rs")).expect("counters.rs's code");
        let lines = |probe: &str| code.lines().map(str::trim).filter(|l| l.contains(probe)).collect::<Vec<_>>();
        assert_eq!(lines("fn "), ["pub fn new(be: &Backend, n: usize) -> Result<Exl3Counters, String> {",
                                  "pub unsafe fn fake(at: usize, n: usize) -> Exl3Counters {",
                                  "pub(super) fn count(&self) -> i64 { self.0.d.ne[0] }",
                                  "pub(super) fn tensor(&self, ctx: &Rec) -> Tn { ctx.external(&self.0) }"]);
        assert_eq!((lines("impl"), lines("struct")), (vec!["impl Exl3Counters {"],
                                                      vec!["pub struct Exl3Counters(Ext);"]));
        assert_eq!(lines("derive"), ["#[derive(Clone)]"]);
        assert_eq!(lines("register"), ["mem.register(format_args!(\"{NAME}\"));"]);
    }

    /// A fake's are at the address given, with the name and the Desc of the runtime's own
    #[test]
    fn fake_counters_are_like_the_others() {
        // SAFETY: nothing copies, runs over or reads them
        let (fake, own) = (unsafe { Exl3Counters::fake(1 << 40, 8) }, Exl3Counters::new(&backend(Checks::Off), 8));
        let own = own.expect("counters");
        assert_eq!((fake.0.at.0.get(), fake.0.d, fake.0.name), (1 << 40, own.0.d, own.0.name));
    }

    /// Every product of a recording has the one node of the counters, given by a clone or not, after its weights and
    /// before its part, and the next recording has one of its own
    #[test]
    fn a_recording_holds_one_node_of_them() {
        let (be, r) = (backend(Checks::Off), Rec::new());
        let c = Exl3Counters::new(&be, 8).expect("counters");
        for _ in 0..2 {
            let ys = [&c, &c.clone()].map(|c| product(&r, c).expect("a product"));
            let [a, b] = ys.map(|y| r.src(y, 4).expect("counters"));
            assert_eq!((a, r.ext(a), r.d(a)), (b, Some(*c.0), c.0.d), "one node, theirs");
            let places = [3, 4, 5].map(|k| r.src(ys[0], k).expect("a source").index());
            assert_eq!(places, [places[0], places[0] + 1, places[0] + 2], "svh, the counters, the part");
            r.clear();
        }
    }

    /// A plan with a product passes the effect checks: the counters lie in an owner that the region table knows
    #[test]
    fn the_effect_checks_know_them() {
        let (be, r) = (backend(Checks::Effects), Rec::new());
        let c = Exl3Counters::new(&be, 8).expect("counters");
        r.out(product(&r, &c).expect("a product"));
        assert!(be.measure(&r).is_ok(), "{:?}", be.measure(&r));
    }

    /// Fewer counters than a launch has groups are refused: for `exl3_linear` its output's groups of 32 tiles, twice
    /// that for the two chunks of 8 rows, and for both expert products those of every slot. A refused product records
    /// nothing past its tensors
    #[test]
    fn too_few_are_refused() {
        let (be, r) = (backend(Checks::Off), Rec::new());
        let t = |ty, ne: &[i64]| r.input(ty, ne).expect("an input");
        // 384 inputs and 640 outputs, 40 tiles of them: 2 groups
        let one = Exl3Matrix::new(&r, t(I16, &[32, 40, 24]), t(F32, &[384]), t(F32, &[640])).expect("a matrix");
        let six = Exl3Stack::new(&r, t(I16, &[32, 40, 24, 6]), t(F32, &[384, 6]), t(F32, &[640, 6])).expect("a stack");
        let (row, rows, xs, ids) = (t(F32, &[384, 1]), t(F32, &[384, 8]), t(F32, &[384, 1, 3]), t(I32, &[5, 3]));
        let linear = |x, n| {
            let c = Exl3Counters::new(&be, n).expect("counters");
            unsafe { exl3_linear(&r, x, one, &c) }.map(|_| ())
        };
        let linear_ids = |n| {
            let c = Exl3Counters::new(&be, n).expect("counters");
            unsafe { exl3_linear_ids(&r, xs, ids, six, &c) }.map(|_| ())
        };
        let table = exl3_share(&r, ids).expect("a table");
        let linear_shared = |n| {
            let c = Exl3Counters::new(&be, n).expect("counters");
            unsafe { exl3_linear_shared(&r, xs, &table, six, &c) }.map(|_| ())
        };
        assert_eq!([1, 8].map(|rows| exl3_counters(40, rows)), [2, 4]);
        let before = t(F32, &[1]).index();
        for refused in [linear(row, 1), linear(rows, 3), linear_ids(29), linear_shared(29)] {
            assert!(refused.as_ref().is_err_and(|e| e.contains("counters")), "{refused:?}");
        }
        assert_eq!(t(F32, &[1]).index(), before + 1, "nothing recorded");
        assert_eq!([linear(row, 2), linear(rows, 4), linear_ids(30), linear_shared(30)], [const { Ok(()) }; 4]);
    }

    /// The node that a recording gives back takes no write. Each builder that writes a tensor it is given takes one of
    /// F32 in every such place, and refuses the counters there, a view of them too
    #[test]
    fn no_builder_writes_their_node() {
        const N: i64 = 128 * 128;
        let (be, r) = (backend(Checks::Off), Rec::new());
        let c = Exl3Counters::new(&be, N as usize).expect("counters");
        let node = r.src(product(&r, &c).expect("a product"), 4).expect("the counters");
        let t = |ty, ne: &[i64]| r.input(ty, ne).expect("an input");
        let (row, idx, desc) = (t(F32, &[N, 1]), t(I32, &[1]), t(I32, &[4, 8]));
        let (q, beta, state) = (t(F32, &[128, 1, 2]), t(F32, &[1, 1, 2]), t(F32, &[N]));
        let (win, conv_in) = (t(F32, &[4, 4, 2]), t(F32, &[5, 4, 2]));
        for (to, taken) in [(t(F32, &[N]), true), (node, false)] {
            let view = |ne: &[i64]| r.reshape(to, ne).expect("a view");
            let scan = |state, planes| unsafe { kda_scan(&r, q, q, q, q, beta, state, planes, desc, 1, 0, 0) };
            let put = |win, state| unsafe { kda_put(&r, win, state, row, conv_in, desc, 1, 8, true, None) };
            let made = [("copy", copy(&r, row, to)),
                        ("copy to a view", copy(&r, row, view(&[N, 1]))),
                        ("set_rows", unsafe { set_rows(&r, view(&[N, 1]), row, idx) }),
                        ("kda_scan's state", scan(to, state)), ("kda_scan's planes", scan(state, to)),
                        ("kda_put's window", put(view(&[4, 4, N / 16]), state)), ("kda_put's state", put(win, to))];
            for (what, made) in made { assert_eq!(made.is_ok(), taken, "{what}: {made:?}"); }
        }
    }

    /// Nor does a table of shared experts, whose places the kernel takes as they are. A state of the scan has more
    /// elements than any table
    #[test]
    fn no_builder_writes_a_table() {
        const N: i64 = 4 * 256;
        let (be, r) = (backend(Checks::Off), Rec::new());
        let c = Exl3Counters::new(&be, 512).expect("counters");
        let t = |ty, ne: &[i64]| r.input(ty, ne).expect("an input");
        let (suh, svh) = (t(F32, &[384, 6]), t(F32, &[640, 6]));
        let stack = Exl3Stack::new(&r, t(I16, &[32, 40, 24, 6]), suh, svh).expect("a stack");
        let shared = exl3_share(&r, t(I32, &[8, 32])).expect("a table");
        // SAFETY: nothing runs it
        let made = unsafe { exl3_linear_shared(&r, t(F32, &[384, 1, 32]), &shared, stack, &c) }.expect("a product");
        let table = r.src(made, 6).expect("the table");
        assert_eq!((table, r.d(table).nelements()), (shared.table(), N));
        let (row, idx, desc) = (t(F32, &[N, 1]), t(I32, &[1]), t(I32, &[4, 8]));
        let (win, conv_in, state) = (t(F32, &[4, 4, 2]), t(F32, &[5, 4, 2]), t(F32, &[N]));
        for (to, taken) in [(t(F32, &[N]), true), (table, false)] {
            let view = |ne: &[i64]| r.reshape(to, ne).expect("a view");
            // SAFETY: nothing runs them
            let put = |win, state| unsafe { kda_put(&r, win, state, row, conv_in, desc, 1, 8, true, None) };
            let made = [("copy", copy(&r, row, view(&[N]))),
                        ("copy to a view", copy(&r, row, view(&[N, 1]))),
                        ("set_rows", unsafe { set_rows(&r, view(&[N, 1]), row, idx) }),
                        ("kda_put's window", put(view(&[4, 4, N / 16]), state)),
                        ("kda_put's state", put(win, view(&[N])))];
            for (what, made) in made { assert_eq!(made.is_ok(), taken, "{what}: {made:?}"); }
        }
    }
}
