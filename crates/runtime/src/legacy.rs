//! LEGACY's kernels (abi's `LEGACY`: probes, controls and test-only kernels), launched by hand; the list is meant to be
//! emptied. Here are their functions, their launchers and `launch_raw`, a launch with geometry of its caller's
//! choosing; `topk_select`, the streaming top k's, issues its listed launches through the funnel. A `LegacyFn` is
//! made here alone, in `Legacy::by_name` from a name on `LEGACY`, so a listed symbol's function never becomes one and
//! every listed kernel's launch is the funnel's (funnel.rs). lib.rs's test holds hipModuleLaunchKernel to
//! hip.rs, funnel.rs and this file, and `LegacyFn` to this file, whose code names it but as a field's or a parameter's
//! type only in its definition, its impl and by_name, and never says `Self`.

use std::ffi::c_void;
use std::ptr::null_mut;

use inspiral_kernel_abi::{self as abi, LEGACY};

use super::funnel::{issue, issue_on, ready, Function};
use super::hip::{self, Hip};
use super::kernels;

/// LEGACY's functions (abi's `LEGACY`: probes, controls and test-only kernels), launched by hand. `shadow_cmp` and
/// `vadd_mutant` have no launcher, so they are not here.
pub struct Legacy {
    pub vadd: LegacyFn,
    pub expf_probe: LegacyFn,
    pub expf_probe_fast: LegacyFn,
    pub wmma_probe_qk: LegacyFn,
    pub wmma_probe_pv: LegacyFn,
    pub lds_probe: LegacyFn,
    pub lds_echo: LegacyFn,
    pub topk_ggml_argsort: LegacyFn,
    pub topk_ggml_argsort_mutant: LegacyFn,
    pub topk_rank_sort: LegacyFn,
    pub topk_compact: LegacyFn,
    pub topk_stream: LegacyFn,
    pub exl3_dequant: LegacyFn,
    pub exl3_gemv_spike2: LegacyFn,
    pub exl3_gemv_spike3: LegacyFn,
}

/// A LEGACY kernel's function, what `launch_raw` and LEGACY's launchers take. Its field is private, and only
/// `Legacy::by_name` makes one, from a name on `LEGACY`, so a listed symbol's `Function` does not convert and its
/// launches stay the funnel's.
#[derive(Clone, Copy)]
pub struct LegacyFn(Function);

impl LegacyFn {
    fn as_ptr(self) -> *mut c_void { self.0.as_ptr() }
}

impl Legacy {
    /// LEGACY's functions in `module`, a module `hip` loaded: the kernel table's load (`Table::load`) looks them up
    /// here, after the list's symbols.
    pub(super) unsafe fn load(hip: &Hip, module: *mut c_void) -> Result<Legacy, String> {
        Legacy::by_name(|name| kernels::lookup(hip, module, name))
    }

    /// Each function `function`'s for its name, which must be on `LEGACY`.
    fn by_name(function: impl Fn(&[u8]) -> Result<Function, String>) -> Result<Legacy, String> {
        // the one place a LegacyFn is made
        let legacy_fn = |name: &[u8]| on_legacy(name).and_then(|()| function(name)).map(LegacyFn);
        Ok(Legacy {
            vadd: legacy_fn(abi::vadd::NAME)?,
            expf_probe: legacy_fn(abi::expf_probe::NAME)?,
            expf_probe_fast: legacy_fn(abi::expf_probe::NAME_FAST)?,
            wmma_probe_qk: legacy_fn(abi::wmma_probe::NAME_QK)?,
            wmma_probe_pv: legacy_fn(abi::wmma_probe::pv::NAME)?,
            lds_probe: legacy_fn(abi::lds_probe::NAME)?,
            lds_echo: legacy_fn(abi::lds_echo::NAME)?,
            topk_ggml_argsort: legacy_fn(abi::topk_argsort::NAME)?,
            topk_ggml_argsort_mutant: legacy_fn(abi::topk_argsort::NAME_MUTANT)?,
            topk_rank_sort: legacy_fn(abi::topk_rank_sort::NAME)?,
            topk_compact: legacy_fn(abi::topk_compact::NAME)?,
            topk_stream: legacy_fn(abi::topk_select::stream::NAME)?,
            exl3_dequant: legacy_fn(abi::exl3_dequant::NAME)?,
            exl3_gemv_spike2: legacy_fn(abi::exl3_gemv_spike::NAME2)?,
            exl3_gemv_spike3: legacy_fn(abi::exl3_gemv_spike::NAME3)?,
        })
    }
}

/// Ok if `name` (NUL-terminated) is on `LEGACY`; a listed symbol's is refused: its launches are the funnel's.
fn on_legacy(name: &[u8]) -> Result<(), String> {
    let shown = String::from_utf8_lossy(&name[..name.len() - 1]);
    if LEGACY.contains(&&*shown) { Ok(()) } else { Err(format!("{shown} is not on LEGACY: the funnel launches it")) }
}

/// LEGACY's functions, loaded; never loads them.
pub fn table() -> Result<&'static Legacy, String> { Ok(&kernels::gpu()?.table.legacy) }

/// c = a + b over n floats, on `stream`. Geometry from the abi crate, nothing from the caller.
pub unsafe fn vadd(stream: *mut c_void, a: *const f32, b: *const f32, c: *mut f32, n: u32) -> Result<(), String> {
    launch_vadd(table()?.vadd, "vadd", stream, a, b, c, n)
}

/// EXL3 dequant on `stream`: a `.trellis` [kts, nts, 16k] to `W_hat` (16·kts × 16·nts fp16 bits, row-major); for a
/// per-operation test of the decode.
pub unsafe fn exl3_dequant(stream: *mut c_void, trellis: *const u16, w: *mut u16, kts: u32, nts: u32, k: u32)
                           -> Result<(), String> {
    let hip = hip::get()?;
    let (mut trellis, mut w, mut nts_, mut k) = (trellis, w, nts, k);
    let mut params = [&mut trellis as *mut _ as *mut c_void, &mut w as *mut _ as *mut c_void,
                      &mut nts_ as *mut _ as *mut c_void, &mut k as *mut _ as *mut c_void];
    hip.check((hip.module_launch_kernel)(table()?.exl3_dequant.as_ptr(), nts, kts, 1, abi::exl3_dequant::BLOCK, 1, 1,
                                         abi::exl3_dequant::LDS_BYTES, stream, params.as_mut_ptr(), null_mut()),
              "exl3_dequant")
}

/// The decode GEMV spike at K = 2 or 3 on `stream`: n stacked trellises `[kts, nts, 16K]` against x f16 `[n][16·kts]`
/// into part f32 `[ksplit][n][16·nts]`.
pub unsafe fn exl3_gemv_spike(stream: *mut c_void, k: u32, trellis: *const u16, x: *const u16, part: *mut f32,
                              kts: u32, nts: u32, ksplit: u32, n: u32) -> Result<(), String> {
    use abi::exl3_gemv_spike::{BLOCK, LDS_BYTES};
    let hip = hip::get()?;
    let f = match k {
        2 => table()?.exl3_gemv_spike2,
        3 => table()?.exl3_gemv_spike3,
        _ => return Err(format!("exl3_gemv_spike: K={k}")),
    };
    if ksplit == 0 || kts % ksplit != 0 {
        return Err(format!("exl3_gemv_spike: ksplit {ksplit} does not divide {kts}"));
    }
    let (mut trellis, mut x, mut part, mut kts_, mut nts_) = (trellis, x, part, kts, nts);
    let mut params = [&mut trellis as *mut _ as *mut c_void, &mut x as *mut _ as *mut c_void,
                      &mut part as *mut _ as *mut c_void, &mut kts_ as *mut _ as *mut c_void,
                      &mut nts_ as *mut _ as *mut c_void];
    hip.check((hip.module_launch_kernel)(f.as_ptr(), nts.div_ceil(32), ksplit, n, BLOCK, 1, 1, LDS_BYTES, stream,
                                         params.as_mut_ptr(), null_mut()), "exl3_gemv_spike")
}

unsafe fn launch_vadd(f: LegacyFn, name: &str, stream: *mut c_void, a: *const f32, b: *const f32, c: *mut f32, n: u32)
                      -> Result<(), String> {
    let hip = hip::get()?;
    let (mut a, mut b, mut c, mut n) = (a, b, c, n);
    let mut params = [&mut a as *mut _ as *mut c_void, &mut b as *mut _ as *mut c_void,
                      &mut c as *mut _ as *mut c_void, &mut n as *mut _ as *mut c_void];
    hip.check((hip.module_launch_kernel)(f.as_ptr(), abi::vadd::grid(n), 1, 1, abi::vadd::BLOCK, 1, 1,
                                         abi::vadd::LDS_BYTES, stream, params.as_mut_ptr(), null_mut()),
              &format!("hipModuleLaunchKernel({name})"))
}

/// y = expf(x) over n floats with the scan's precise exp, or with the fast one (its control), on `stream`.
pub unsafe fn expf_probe(stream: *mut c_void, x: *const f32, y: *mut f32, n: u32, fast: bool) -> Result<(), String> {
    let hip = hip::get()?;
    let k = table()?;
    let (mut x, mut y, mut n) = (x, y, n);
    let mut params = [&mut x as *mut _ as *mut c_void, &mut y as *mut _ as *mut c_void,
                      &mut n as *mut _ as *mut c_void];
    let f = if fast { k.expf_probe_fast } else { k.expf_probe };
    hip.check((hip.module_launch_kernel)(f.as_ptr(), abi::expf_probe::grid(n), 1, 1, abi::expf_probe::BLOCK, 1, 1,
                                         abi::expf_probe::LDS_BYTES, stream, params.as_mut_ptr(), null_mut()),
              "hipModuleLaunchKernel(expf_probe)")
}

/// A launch of a LEGACY kernel (`LegacyFn`: no listed symbol's function converts) with geometry chosen by the caller,
/// for the tests that must launch wrongly on purpose and LEGACY's launchers. Every listed kernel's launch takes
/// its geometry from the abi crate and goes through the funnel instead.
pub unsafe fn launch_raw(f: LegacyFn, grid: u32, block: u32, lds_bytes: u32, stream: *mut c_void,
                         params: &mut [*mut c_void]) -> Result<(), String> {
    let hip = hip::get()?;
    hip.check((hip.module_launch_kernel)(f.as_ptr(), grid, 1, 1, block, 1, 1, lds_bytes, stream, params.as_mut_ptr(),
                                         null_mut()), "hipModuleLaunchKernel")
}

/// ggml's bitonic argsort of every row of x [ncols, nrows] (or, `mutant`, the
/// control that swaps equal scores), all ncols indices into out, on `stream`.
pub unsafe fn topk_ggml_argsort(stream: *mut c_void, x: *const f32, out: *mut i32, ncols: u32, nrows: u32, mutant: bool)
                                -> Result<(), String> {
    use abi::topk_argsort::{BLOCK, LDS_BYTES, MAX_COLS};
    if ncols == 0 || ncols > MAX_COLS { return Err(format!("topk_ggml_argsort: {ncols} columns, 1..={MAX_COLS}")); }
    let k = table()?;
    let (mut x, mut out, mut ncols_arg) = (x, out, ncols);
    let mut params = [&mut x as *mut _ as *mut c_void, &mut out as *mut _ as *mut c_void,
                      &mut ncols_arg as *mut _ as *mut c_void];
    launch_raw(if mutant { k.topk_ggml_argsort_mutant } else { k.topk_ggml_argsort }, nrows, BLOCK, LDS_BYTES, stream,
               &mut params)
}

/// Every row of x [ncols, nrows] in rocPRIM's order (ranks sorted largest first), on `stream`.
pub unsafe fn topk_rank_sort(stream: *mut c_void, x: *const f32, out: *mut i32, ncols: u32, nrows: u32)
                             -> Result<(), String> {
    use abi::topk_rank_sort::{BLOCK, LDS_BYTES, MAX_COLS};
    if ncols == 0 || ncols > MAX_COLS { return Err(format!("topk_rank_sort: {ncols} columns, 1..={MAX_COLS}")); }
    let k = table()?;
    let (mut x, mut out, mut ncols_arg) = (x, out, ncols);
    let mut params = [&mut x as *mut _ as *mut c_void, &mut out as *mut _ as *mut c_void,
                      &mut ncols_arg as *mut _ as *mut c_void];
    launch_raw(k.topk_rank_sort, nrows, BLOCK, LDS_BYTES, stream, &mut params)
}

/// The indices of x above thr into out[0..*count] (*count zeroed by the caller), on `stream`.
pub unsafe fn topk_compact(stream: *mut c_void, x: *const f32, thr: f32, out: *mut u32, count: *mut u32, n: u32)
                           -> Result<(), String> {
    use abi::topk_compact::{grid, BLOCK, LDS_BYTES};
    let k = table()?;
    let (mut x, mut thr, mut out, mut count, mut n_arg) = (x, thr, out, count, n);
    let mut params = [&mut x as *mut _ as *mut c_void, &mut thr as *mut _ as *mut c_void,
                      &mut out as *mut _ as *mut c_void, &mut count as *mut _ as *mut c_void,
                      &mut n_arg as *mut _ as *mut c_void];
    launch_raw(k.topk_compact, grid(n), BLOCK, LDS_BYTES, stream, &mut params)
}

/// The top k as the indexer's per-operation tests run it, on `stream`: up to 1,024 pools `kernels::topk_select`,
/// ggml's network; past them, and with `force_rank` (the control: rocPRIM's order where the network decides ties), the
/// streaming top k, LEGACY's, launched here by hand, its scan split `splits` ways and then merged by
/// `kernels::topk_merge` through the funnel (`cand`: t × splits × k u64 of scratch when splits > 1).
pub unsafe fn topk_select(stream: *mut c_void, scores: *const f32, p: u32, t: u32, k: u32, splits: u32, sel: *mut i32,
                          cand: *mut u64, force_rank: bool) -> Result<(), String> {
    use abi::topk_select::{bitonic, stream as st};
    if p <= bitonic::MAX_P && !force_rank {
        return issue_on(stream, kernels::topk_select(scores, p, t, k, splits, sel, cand, force_rank));
    }
    if !kernels::topk_checks(p, t, k, splits, cand)? { return Ok(()); }
    let (gpu, s) = ready(stream, "hipModuleLaunchKernel")?;
    let (mut scores, mut p_a, mut k_a, mut splits_a, mut sel_a, mut cand_a) = (scores, p, k, splits, sel, cand);
    let mut params = [&mut scores as *mut _ as *mut c_void, &mut p_a as *mut _ as *mut c_void,
                      &mut k_a as *mut _ as *mut c_void, &mut splits_a as *mut _ as *mut c_void,
                      &mut sel_a as *mut _ as *mut c_void, &mut cand_a as *mut _ as *mut c_void];
    launch_raw(gpu.table.legacy.topk_stream, t * splits, st::BLOCK, st::LDS_BYTES, stream, &mut params)?;
    if splits > 1 { issue(gpu, s, &kernels::topk_merge(cand, t, splits, k, sel)?)?; }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::ffi::c_void;
    use std::ptr::NonNull;

    use inspiral_kernel_abi::{LEGACY, NAMES};

    use super::{on_legacy, Legacy};
    use super::super::funnel::Function;

    /// The table's functions are looked up by LEGACY's names, each once but `shadow_cmp` and `vadd_mutant` (they have
    /// no launcher), and a listed symbol's name is refused: none of the list's functions becomes a `LegacyFn`.
    #[test]
    fn made_from_legacy_names_only() {
        let names = RefCell::new(Vec::new());
        let fake = |name: &[u8]| {
            names.borrow_mut().push(String::from_utf8_lossy(&name[..name.len() - 1]).into_owned());
            Function::new(NonNull::<c_void>::dangling().as_ptr()).ok_or_else(|| "a null function".to_string())
        };
        Legacy::by_name(fake).unwrap();
        let mut names = names.into_inner();
        names.sort();
        let no_launcher = ["shadow_cmp", "vadd_mutant"];
        let mut legacy: Vec<&str> = LEGACY.iter().copied().filter(|n| !no_launcher.contains(n)).collect();
        legacy.sort();
        assert_eq!(names, legacy);
        for n in NAMES {
            let refused = on_legacy(n.to_bytes_with_nul()).expect_err(&format!("{n:?} is listed"));
            assert!(refused.ends_with("is not on LEGACY: the funnel launches it"), "{refused}");
        }
    }
}
