//! inspiral's GPU kernels (`kernels-rs/gpu`): the code object build.rs built with the pinned nightly
//! and checked, embedded here, and loaded once into the process's HIP runtime (src/hip.rs). Launch
//! geometry comes from `inspiral-kernel-abi`, the crate the kernels compiled too. A listed kernel's launcher is a pure
//! function of its arguments: it checks them and returns the launch as a `Dispatch` of its entry's `Args` (several as
//! `Dispatches`), which its caller issues through the funnel (funnel.rs); it issues nothing, needs no stream and no
//! GPU. LEGACY's are launched by hand (legacy.rs).

use std::ffi::c_void;
use std::os::raw::c_char;
use std::ptr::null_mut;
use std::sync::OnceLock;

use inspiral_kernel_abi::{self as abi, k, In, InOut, KernelId, Maybe, MaybeOut, Out, ABI_HASH, NAMES, N_KERNELS};
use tracing::info;

use crate::capture;
use super::funnel::{Dispatch, Dispatches, Function, Geom};
use super::hip::{self, Hip};
use super::legacy::Legacy;

/// hipModuleLoadData reads the image in place; an ELF wants its header aligned, and include_bytes!
/// promises only byte alignment.
#[repr(C, align(4096))]
struct Aligned<B: ?Sized>(B);
static ELF: &Aligned<[u8]> = &Aligned(*include_bytes!(env!("INSPIRAL_KERNELS_ELF")));

pub const SHA256: &str = env!("INSPIRAL_KERNELS_SHA256");
pub const RUSTC: &str = env!("INSPIRAL_KERNELS_RUSTC");
/// "production", or the negative-control cfg these kernels were built with (build.rs's INSPIRAL_KERNELS_CFG)
pub const VARIANT: &str = env!("INSPIRAL_KERNELS_VARIANT");
/// The kernel list's `ABI_HASH`, which build.rs held the object to, then VGPR/SGPR/LDS/scratch of each kernel, as
/// build.rs read them from the object
pub const FACTS: &str = env!("INSPIRAL_KERNELS_FACTS");

/// The loaded state: the process's HIP runtime, and the kernels' module as its functions. Made once, by `load`, as the
/// GPU backend is created (`Backend::new`), before any graph is built: holding one proves both are there, so no launch
/// loads anything (ops.rs's contract: no module load in a run).
pub struct Gpu {
    pub hip: &'static Hip,
    pub table: Table,
}

/// The module's functions: one per listed symbol, by `KernelId` (the list's `NAMES`), and LEGACY's (legacy.rs). Never
/// unloaded: launches hold them for the life of the process.
pub struct Table {
    f: [Function; N_KERNELS],
    pub legacy: Legacy,
}

impl Table {
    /// a listed symbol's function (the funnel's)
    pub(super) fn function(&self, id: KernelId) -> Function { self.f[id as usize] }

    /// The code object loaded into `hip`, and every function looked up: the list's symbols, then LEGACY's (legacy.rs).
    fn load(hip: &Hip) -> Result<Table, String> {
        let mut module = null_mut();
        hip.check(unsafe { (hip.module_load_data)(&mut module, ELF.0.as_ptr() as *const c_void) },
                  "hipModuleLoadData")?;
        let function = |name: &[u8]| unsafe { lookup(hip, module, name) };
        let f: Vec<Function> = NAMES.iter().map(|n| function(n.to_bytes_with_nul())).collect::<Result<_, _>>()?;
        Ok(Table {
            f: f.try_into().map_err(|f: Vec<Function>| format!("{} functions for {N_KERNELS} symbols", f.len()))?,
            legacy: unsafe { Legacy::load(hip, module)? },
        })
    }
}

/// `name`'s function (NUL-terminated) in `module`, a module `hip` loaded: the list's symbols' (`Table::load`) and
/// LEGACY's (`Legacy::load`).
pub(super) unsafe fn lookup(hip: &Hip, module: *mut c_void, name: &[u8]) -> Result<Function, String> {
    let shown = || String::from_utf8_lossy(&name[..name.len() - 1]).into_owned();
    let mut f = null_mut();
    hip.check((hip.module_get_function)(&mut f, module, name.as_ptr() as *const c_char),
              &format!("hipModuleGetFunction({})", shown()))?;
    // the launch capture writes a launch of `f` under this name
    capture::kernel(f, name);
    Function::new(f).ok_or_else(|| format!("hipModuleGetFunction({}): a null function", shown()))
}

static GPU: OnceLock<Result<Gpu, String>> = OnceLock::new();

/// The kernels loaded into the process's HIP runtime, once: the GPU backend's creation calls this (`Backend::new`), so
/// every entry that launches has them from its start, and a later call returns the same. The load logs the kernels
/// line -- the code object's SHA256, the list's `ABI_HASH` and the variant -- the log's record of which kernels run.
pub fn load() -> Result<&'static Gpu, String> {
    let hip = hip::get()?; // its Err, before a HIP runtime is loaded, is not kept
    GPU.get_or_init(|| {
        let table = Table::load(hip)?;
        info!(sha256 = %SHA256, abi_hash = %format_args!("{ABI_HASH:#018x}"), variant = %VARIANT, "kernels");
        Ok(Gpu { hip, table })
    }).as_ref().map_err(|e| e.clone())
}

/// The loaded kernels; never loads them: an error until `load` has run.
pub fn gpu() -> Result<&'static Gpu, String> {
    let loaded = GPU.get().ok_or("the kernels are not loaded: the GPU backend loads them (Backend::new) before any \
                                  launch")?;
    loaded.as_ref().map_err(|e| e.clone())
}

/// The dequant transposed: `n` stacked trellises [kts, nts, 16k] to ggml [16·kts, 16·nts, n] fp16 bits.
pub fn exl3_dequant_t(trellis: *const u16, w: *mut u16, kts: u32, nts: u32, k: u32, n: u32)
                      -> Result<Dispatch, String> {
    use abi::exl3_dequant_t::TILES;
    if !(2..=5).contains(&k) || kts % TILES != 0 { return Err(format!("exl3_dequant_t: K={k}, {kts} tile rows (K 2..=5, a multiple of {TILES})")); }
    let (block, lds) = (abi::exl3_dequant_t::BLOCK, abi::exl3_dequant_t::LDS_BYTES);
    let geom = Geom { grid: [kts / TILES, nts, n], block, lds };
    let args = k::exl3_dequant_t::Args { trellis: In(trellis), w: Out(w.cast()), kts, nts, k };
    Dispatch::new(KernelId::exl3_dequant_t, geom, &args, "exl3_dequant_t")
}

/// Whether the dense EXL3 linears have a kernel for K: one for 2 to 5, which takes K, and one for 8 alone, which does
/// not. So a launcher that takes an 8 must choose its kernel by it: the first would run it as 5.
fn exl3_dense_rate(k: u32) -> bool { matches!(k, 2..=5 | 8) }

/// The block count `exl3_ksplit` stays within (found by a sweep of the GPU's occupancy). The kernels of K 8 take more
/// registers, so the best count for them may be another: it is not measured.
pub const EXL3_BLOCK_CAP: u32 = 240;

/// The product of a launch's sizes, for its launcher `what`. Err past a u32: its low word would launch a part of the
/// work, and nothing would say so.
fn count(what: &str, sizes: &[u32]) -> Result<u32, String> {
    let n = sizes.iter().try_fold(1u32, |n, &m| n.checked_mul(m));
    n.ok_or_else(|| format!("{what}: {sizes:?}: a product that a u32 does not hold"))
}

/// The product of what a scratch, or a part of one, is sized by. It stops at the most a usize holds, which no recording
/// takes as a dim: a wrapped one would make a scratch that its kernel writes past.
fn scratch(sizes: &[u32]) -> usize { sizes.iter().fold(1usize, |n, &m| n.saturating_mul(m as usize)) }

/// `exl3_linear`'s rows (1..=8) as (R, chunks): chunks of at most 4 rows (an 8×16 accumulator block spills), as even as
/// they come (5 = 3 + 2, 7 = 4 + 3).
pub fn exl3_chunks(rows: u32) -> (u32, u32) {
    let chunks = rows.div_ceil(4);
    (rows.div_ceil(chunks), chunks)
}

/// The split of a [kts, ·] trellis's tile rows over `groups` column groups: the most splits (whole 128-blocks each) that
/// keep the launch near the block cap and `fits` the LDS, failing that the fewest that fit. No allocation: it runs
/// where a launch is recorded, for the size of its part, and again where it is lowered.
fn exl3_split(kts: u32, groups: u32, fits: impl Fn(u32) -> bool) -> u32 {
    let n = kts / 8;
    (1..=n).rev().filter(|d| n % d == 0)
        .find(|&d| groups.checked_mul(d).is_some_and(|blocks| blocks <= EXL3_BLOCK_CAP) && fits(d))
        .or_else(|| (1..=n).filter(|d| n % d == 0).find(|&d| fits(d))).unwrap_or(n)
}

/// Whether a split of `per` tile rows fits the 64 KiB of LDS at `r` rows a chunk. Their activations alone take 64 B
/// each, so more than 1024 do not, whatever `lds_bytes` makes of them in 32 bits.
fn exl3_lds_fits(per: u32, r: u32) -> bool { per <= 1024 && abi::exl3_linear::lds_bytes(per, r) <= 65536 }

/// `exl3_linear`'s split for a [kts, nts] trellis, one per shape whatever the row count: a row's sums are added in the
/// split's order, so a row decoded alone and the same row in a batched round must see the same split. It is the
/// split of a single chunk (1-4 rows) with the LDS of the largest (4 rows); 5-8 rows run two chunks of it.
pub fn exl3_ksplit(kts: u32, nts: u32) -> u32 {
    use abi::exl3_linear::COLS;
    exl3_split(kts, nts.div_ceil(COLS), |d| exl3_lds_fits(kts / d, 4))
}

/// Floats `exl3_linear` needs in `part` for a [kts, nts] trellis at `rows` rows.
pub fn exl3_part_floats(kts: u32, nts: u32, rows: u32) -> usize {
    use abi::exl3_linear::COLS;
    let (r, chunks) = exl3_chunks(rows);
    scratch(&[nts.div_ceil(COLS), chunks, exl3_ksplit(kts, nts), r, COLS, 16])
}

/// Counters `exl3_linear` needs at `rows` rows: one per column group and chunk.
pub fn exl3_counters(nts: u32, rows: u32) -> usize {
    use abi::exl3_linear::COLS;
    scratch(&[nts.div_ceil(COLS), exl3_chunks(rows).1])
}

/// The decode GEMV (see `abi::exl3_linear`): 1..=8 rows of x `[rows][16·kts]` f32 into y `[rows][16·nts]`, K 2..=5
/// or 8.
pub fn exl3_linear(rows: u32, x: *const f32, trellis: *const u16, suh: *const f32, svh: *const f32, y: *mut f32,
                   part: *mut f32, counters: *mut u32, kts: u32, nts: u32, k: u32) -> Result<Dispatch, String> {
    exl3_linear_split(rows, x, trellis, suh, svh, y, part, counters, kts, nts, k, exl3_ksplit(kts, nts))
}

/// `exl3_linear` at a given split (a divisor of kts/8 whose LDS fits at R rows a chunk; `part` holds
/// `nts.div_ceil(COLS)·chunks·ksplit·R·COLS·16` floats): for a sweep that times every split.
pub fn exl3_linear_split(rows: u32, x: *const f32, trellis: *const u16, suh: *const f32, svh: *const f32, y: *mut f32,
                         part: *mut f32, counters: *mut u32, kts: u32, nts: u32, k: u32, ksplit: u32)
                         -> Result<Dispatch, String> {
    use abi::exl3_linear::{lds_bytes, BLOCK, COLS};
    // the rows checked before they are split (`exl3_chunks` divides by their chunks)
    if !(1..=8).contains(&rows) || !exl3_dense_rate(k) || kts % 8 != 0 || nts % 8 != 0 || ksplit == 0
        || (kts / 8) % ksplit != 0 || !exl3_lds_fits(kts / ksplit, exl3_chunks(rows).0) {
        return Err(format!("exl3_linear: {rows} rows, K={k}, {kts} x {nts} tiles, ksplit {ksplit} (rows 1..=8, \
                            K 2..=5 or 8, both multiples of 8, ksplit dividing kts/8 within 64 KiB of LDS)"));
    }
    let (r, chunks) = exl3_chunks(rows);
    let geom = Geom { grid: [nts.div_ceil(COLS) * chunks, ksplit, 1], block: BLOCK, lds: lds_bytes(kts / ksplit, r) };
    if k == 8 {
        let id = [KernelId::exl3_linear8_r1, KernelId::exl3_linear8_r2, KernelId::exl3_linear8_r3,
                  KernelId::exl3_linear8_r4][r as usize - 1];
        let args = k::exl3_linear8::Args { x: In(x), trellis: In(trellis), suh: In(suh), svh: In(svh), y: Out(y),
                                           part: InOut(part), counters: InOut(counters), kts, nts, rows };
        return Dispatch::new(id, geom, &args, "exl3_linear8");
    }
    let id = [KernelId::exl3_linear_r1, KernelId::exl3_linear_r2, KernelId::exl3_linear_r3, KernelId::exl3_linear_r4]
        [r as usize - 1];
    let args = k::exl3_linear::Args { x: In(x), trellis: In(trellis), suh: In(suh), svh: In(svh), y: Out(y),
                                      part: InOut(part), counters: InOut(counters), kts, nts, k, rows };
    Dispatch::new(id, geom, &args, "exl3_linear")
}

/// The slot count `exl3_ksplit_ids` sizes its split for: one token's experts.
pub const EXL3_IDS_SLOTS: u32 = 8;

/// `exl3_linear_ids`'s split for a [kts, nts] expert trellis, one per shape whatever the slot count (as `exl3_ksplit`):
/// the split of `EXL3_IDS_SLOTS` slots.
pub fn exl3_ksplit_ids(kts: u32, nts: u32) -> u32 {
    use abi::exl3_linear::COLS;
    exl3_split(kts, nts.div_ceil(COLS) * EXL3_IDS_SLOTS, |d| exl3_lds_fits(kts / d, 1))
}

/// Floats `exl3_linear_ids` needs in `part`.
pub fn exl3_part_floats_ids(kts: u32, nts: u32, slots: u32) -> usize {
    use abi::exl3_linear::COLS;
    scratch(&[slots, nts.div_ceil(COLS), exl3_ksplit_ids(kts, nts), COLS, 16])
}

/// The expert GEMV (see `abi::exl3_linear_ids`).
pub fn exl3_linear_ids(slots: u32, x: *const f32, trellis: *const u16, suh: *const f32, svh: *const f32, y: *mut f32,
                       part: *mut f32, counters: *mut u32, ids: *const i32, kts: u32, nts: u32, k: u32, x_div: u32)
                       -> Result<Dispatch, String> {
    use abi::exl3_linear::{lds_bytes, BLOCK, COLS};
    // no tile rows, no split: `kts / ksplit` below
    if !(2..=5).contains(&k) || kts == 0 || kts % 8 != 0 || nts % 8 != 0 || x_div == 0 || slots % x_div != 0 {
        return Err(format!("exl3_linear_ids: K={k}, {kts} x {nts} tiles, {slots} slots by {x_div}"));
    }
    let ksplit = exl3_ksplit_ids(kts, nts);
    let geom = Geom { grid: [nts.div_ceil(COLS), ksplit, slots], block: BLOCK, lds: lds_bytes(kts / ksplit, 1) };
    let args = k::exl3_linear_ids::Args { x: In(x), trellis: In(trellis), suh: In(suh), svh: In(svh), y: Out(y),
                                          part: InOut(part), counters: InOut(counters), ids: In(ids), kts, nts, k,
                                          x_div };
    Dispatch::new(KernelId::exl3_linear_ids, geom, &args, "exl3_linear_ids")
}

/// The table of `exl3_linear_shared` for the experts of `slots` slots (see `abi::exl3_share`): `[slots][PLACE]` i32.
pub fn exl3_share(slots: u32, ids: *const i32, table: *mut i32) -> Result<Dispatch, String> {
    use abi::exl3_share::{BLOCK, LDS_BYTES, MAX_SLOTS};
    if !(1..=MAX_SLOTS).contains(&slots) { return Err(format!("exl3_share: {slots} slots of 1 to {MAX_SLOTS}")); }
    let geom = Geom { grid: [1, 1, 1], block: BLOCK, lds: LDS_BYTES };
    let args = k::exl3_share::Args { ids: In(ids), table: Out(table), slots };
    Dispatch::new(KernelId::exl3_share, geom, &args, "exl3_share")
}

/// The LDS of a block of `exl3_linear_shared` for experts of [kts, nts] tiles, at `exl3_linear_ids`' split. Err where
/// it has no launch: for tiles that are no whole 128-blocks, and for more than 512 tile rows a block, whose activations
/// of two slots do not fit 64 KiB. No allocation but the Err's.
pub fn exl3_shared_lds(kts: u32, nts: u32) -> Result<u32, String> {
    if kts == 0 || kts % 8 != 0 || nts == 0 || nts % 8 != 0 {
        return Err(format!("{kts} x {nts} tiles: not whole blocks of 8"));
    }
    let ksplit = exl3_ksplit_ids(kts, nts);
    let lds = abi::exl3_linear_shared::lds_bytes(kts / ksplit);
    if lds > 65536 { return Err(format!("{kts} tile rows in {ksplit} parts take {lds} B of LDS, over 64 KiB")); }
    Ok(lds)
}

/// The expert GEMV that decodes an expert once for two slots (see `abi::exl3_linear_shared`): `table` from `exl3_share`
/// for the same `slots`, all else as `exl3_linear_ids`.
pub fn exl3_linear_shared(slots: u32, x: *const f32, trellis: *const u16, suh: *const f32, svh: *const f32,
                          y: *mut f32, part: *mut f32, counters: *mut u32, table: *const i32, kts: u32, nts: u32,
                          k: u32, x_div: u32) -> Result<Dispatch, String> {
    use abi::exl3_linear::{BLOCK, COLS};
    if !(2..=5).contains(&k) || x_div == 0 || slots % x_div != 0 {
        return Err(format!("exl3_linear_shared: K={k}, {kts} x {nts} tiles, {slots} slots by {x_div}"));
    }
    let lds = exl3_shared_lds(kts, nts).map_err(|e| format!("exl3_linear_shared: {e}"))?;
    // the split is `exl3_linear_ids`', on which a slot's bits depend
    let geom = Geom { grid: [nts.div_ceil(COLS), exl3_ksplit_ids(kts, nts), slots], block: BLOCK, lds };
    let args = k::exl3_linear_shared::Args { x: In(x), trellis: In(trellis), suh: In(suh), svh: In(svh), y: Out(y),
                                             part: InOut(part), counters: InOut(counters), table: In(table), kts, nts,
                                             k, x_div };
    Dispatch::new(KernelId::exl3_linear_shared, geom, &args, "exl3_linear_shared")
}

/// The KDA scan per lane (kernels-rs/gpu/src/kda.rs; `abi::kda_scan` for the layout): `entries` descriptor rows are
/// launched (idle ones return at once). `v_stride` is v's element step from one row to the next (the model's v is a
/// view into q|k|v). `variant` 0 is the port; another launches `kda_scan_mutant`, the scan with one site changed: a
/// control for the per-operation tests.
#[allow(clippy::too_many_arguments)]
pub fn kda_scan(q: *const f32, k: *const f32, v: *const f32, g: *const f32, beta: *const f32, state: *mut f32,
                planes: *mut f32, scores: *mut f32, desc: *const i32, entries: u32, n_head: u32, lane_stride: u32,
                scale: f32, v_stride: u32, variant: u32) -> Result<Dispatch, String> {
    use abi::kda_scan::{grid, BLOCK, ENTRIES, LDS_BYTES};
    if entries == 0 || entries as usize > ENTRIES { return Err(format!("kda_scan: {entries} entries, 1..={ENTRIES}")); }
    let what = "hipModuleLaunchKernel(kda_scan)";
    let (gx, gy, gz) = grid(entries, n_head);
    let geom = Geom { grid: [gx, gy, gz], block: BLOCK, lds: LDS_BYTES };
    let (q, k, v, g, beta, desc) = (In(q), In(k), In(v), In(g), In(beta), In(desc));
    let (state, planes, scores) = (InOut(state), Out(planes), Out(scores));
    // the port and the mutant are two entries: the mutant takes the variant as its last argument
    if variant == 0 {
        let args = k::kda_scan::Args { q, k, v, g, beta, state, planes, scores, desc, n_head, lane_stride, scale,
                                       v_stride };
        Dispatch::new(KernelId::kda_scan, geom, &args, what)
    } else {
        let args = k::kda_scan_mutant::Args { q, k, v, g, beta, state, planes, scores, desc, n_head, lane_stride, scale,
                                              v_stride, variant };
        Dispatch::new(KernelId::kda_scan_mutant, geom, &args, what)
    }
}

/// The convolution's input for `rows` rows of `chans` channels (`abi::kda_win`).
#[allow(clippy::too_many_arguments)]
pub fn kda_win(conv_in: *mut f32, qkv: *const f32, win: *const f32, desc: *const i32, rows: u32, chans: u32,
               d_conv: u32, entries: u32) -> Result<Dispatch, String> {
    use abi::kda_win::{grid, BLOCK, LDS_BYTES};
    if entries == 0 || entries as usize > abi::kda_scan::ENTRIES || d_conv < 2 { return Err(format!("kda_win: {entries} entries, d_conv {d_conv}")); }
    count("kda_win", &[rows, chans])?;
    let geom = Geom { grid: [grid(rows, chans), 1, 1], block: BLOCK, lds: LDS_BYTES };
    let args = k::kda_win::Args { conv_in: Out(conv_in.cast()), qkv: In(qkv.cast()), win: In(win.cast()),
                                  desc: In(desc), rows, chans, d_conv, entries };
    Dispatch::new(KernelId::kda_win, geom, &args, "hipModuleLaunchKernel(kda_win)")
}

/// What each entry's lane keeps (`abi::kda_put`): its window, and with `restore` its state from a plane.
#[allow(clippy::too_many_arguments)]
pub fn kda_put(win: *mut f32, state: *mut f32, planes: *const f32, conv_in: *const f32, desc: *const i32, entries: u32,
               chans: u32, d_conv: u32, state_len: u32, restore: bool) -> Result<Dispatch, String> {
    use abi::kda_put::{grid, BLOCK, LDS_BYTES};
    if entries == 0 || entries as usize > abi::kda_scan::ENTRIES || d_conv < 2 { return Err(format!("kda_put: {entries} entries, d_conv {d_conv}")); }
    let geom = Geom { grid: [grid(entries, chans, state_len, restore), 1, 1], block: BLOCK, lds: LDS_BYTES };
    let args = k::kda_put::Args { win: Out(win.cast()), state: Out(state.cast()), planes: In(planes.cast()),
                                  conv_in: In(conv_in.cast()), desc: In(desc), chans, d_conv, state_len,
                                  restore: restore as u32 };
    Dispatch::new(KernelId::kda_put, geom, &args, "hipModuleLaunchKernel(kda_put)")
}

/// The fused sparse attention of the DSA layers (kernels-rs/gpu/src/sparse_attn.rs): one block per token, geometry and
/// LDS from the abi crate; no tokens, no launch. `n_head` must be abi's 64.
pub fn sparse_attn(out: *mut f32, q: *const f32, kv: *const u16, cells: *const i32, mask: *const f32, n_sel: i32,
                   n_head: i32, n_tok: i32, scale: f32) -> Result<Dispatches<1>, String> {
    use abi::sparse_attn::{BLOCK, HEADS, LDS_BYTES};
    if n_head as usize != HEADS { return Err(format!("sparse_attn: {n_head} heads, built for {HEADS}")); }
    if n_tok <= 0 { return Ok(Dispatches::new()); }
    let geom = Geom { grid: [n_tok as u32, 1, 1], block: BLOCK, lds: LDS_BYTES };
    let args = k::sparse_attn::Args { out: Out(out), q: In(q), kv: In(kv), cells: In(cells), mask: In(mask), n_sel,
                                      n_head, n_tok, scale };
    Dispatches::one(KernelId::sparse_attn, geom, &args, "hipModuleLaunchKernel(sparse_attn)")
}

/// The sparse attention on the tensor cores (kernels-rs/gpu/src/wmma.rs): `q16` is
/// the query already rounded to f16; 64 heads only. Not bitwise against `sparse_attn`.
pub fn sparse_attn_wmma(out: *mut f32, q16: *const u16, kv: *const u16, cells: *const i32, mask: *const f32, n_sel: i32,
                        n_tok: i32, scale: f32) -> Result<Dispatches<1>, String> {
    use abi::sparse_attn_wmma::{BLOCK, LDS_BYTES};
    if n_tok <= 0 || n_sel <= 0 { return Ok(Dispatches::new()); }
    let geom = Geom { grid: [n_tok as u32, 1, 1], block: BLOCK, lds: LDS_BYTES };
    let args = k::sparse_attn_wmma::Args { out: Out(out), q16: In(q16), kv: In(kv), cells: In(cells), mask: In(mask),
                                           n_sel, scale };
    Dispatches::one(KernelId::sparse_attn_wmma, geom, &args, "hipModuleLaunchKernel")
}

/// Floats `sparse_attn_split` needs in `part`.
pub fn sparse_attn_part_floats(n_sel: u32, n_tok: u32) -> usize {
    use abi::sparse_attn_part::{PART, PIECE};
    scratch(&[n_tok, n_sel.div_ceil(PIECE as u32), PART as u32])
}

/// The sparse attention of a few tokens, each token's cells split over several blocks: the pieces' sums to `part`, then
/// those put together, out [LATENT, n_tok, HEADS] (see `abi::sparse_attn_part` and `abi::sparse_attn_fold`).
#[allow(clippy::too_many_arguments)]
pub fn sparse_attn_split(q: *const f32, kv: *const u16, cells: *const i32, mask: *const f32, part: *mut f32,
                         out: *mut f32, n_sel: u32, n_tok: u32, scale: f32) -> Result<Dispatches<2>, String> {
    use abi::sparse_attn_part::{BLOCK, HEADS, LDS_BYTES, PARTS, PIECE};
    if n_sel == 0 || n_tok == 0 { return Err(format!("sparse_attn_split: {n_tok} tokens over {n_sel} cells")); }
    let pieces = n_sel.div_ceil(PIECE as u32);
    let geom = Geom { grid: [pieces, n_tok, 1], block: BLOCK, lds: LDS_BYTES };
    let args = k::sparse_attn_part::Args { q: In(q), kv: In(kv.cast()), cells: In(cells), mask: In(mask),
                                           part: Out(part), n_sel, pieces, scale };
    let mut ds = Dispatches::new();
    ds.add(KernelId::sparse_attn_part, geom, &args, "sparse_attn_part")?;
    let fold = abi::sparse_attn_fold::BLOCK;
    // a wave for each head and part of the latent values
    let geom = Geom { grid: [(HEADS * PARTS * 32) as u32 / fold, n_tok, 1], block: fold,
                      lds: abi::sparse_attn_fold::LDS_BYTES };
    let args = k::sparse_attn_fold::Args { part: In(part), out: Out(out), pieces, n_tok };
    ds.add(KernelId::sparse_attn_fold, geom, &args, "sparse_attn_fold")?;
    Ok(ds)
}

/// How many ways the fused indexer splits a query's scan: enough blocks to fill the GPU (~80) when the
/// queries alone do not, each split keeping 2,048 pools or more; prefill chunks take one.
pub fn indexer_splits(p: i64, t: i64) -> u32 {
    if p <= abi::lid_select::MAX_P_BITONIC as i64 { return 1; }
    ((80 + t - 1) / t).min(p / 2048).clamp(1, abi::topk_select::MAX_SPLITS as i64) as u32
}

/// `topk_select`'s checks, both arms' (`legacy::topk_select` launches the streaming one): k, the splits and `cand`,
/// the dispatch grid. False for no queries, nothing to launch.
pub fn topk_checks(p: u32, t: u32, k: u32, splits: u32, cand: *mut u64) -> Result<bool, String> {
    use abi::topk_select::{bitonic, stream as st, MAX_K, MAX_SPLITS};
    if k == 0 || k > MAX_K || k > p { return Err(format!("topk_select: k {k} for {p} pools (1..={MAX_K}, <= p)")); }
    if splits == 0 || splits > MAX_SPLITS || (splits > 1 && cand.is_null()) { return Err(format!("topk_select: {splits} splits")); }
    if t == 0 { return Ok(false); }
    if t.checked_mul(splits).and_then(|g| g.checked_mul(st::BLOCK.max(bitonic::BLOCK))).is_none() {
        return Err(format!("topk_select: {t} queries x {splits} splits overflow the dispatch grid"));
    }
    Ok(true)
}

/// The indexer's selection: the top k of each of `t` queries' `p` pool scores (rows of [p, t]) into
/// sel [k, t] — ggml's `argsort_top_k` bit for bit — by ggml's network, up to 1,024 pools. Past them,
/// and with `force_rank` (the per-operation tests' control: rocPRIM's order where ggml's network decides ties), the
/// streaming top k, LEGACY's: `legacy::topk_select` launches it, so this refuses it.
pub fn topk_select(scores: *const f32, p: u32, t: u32, k: u32, splits: u32, sel: *mut i32, cand: *mut u64,
                   force_rank: bool) -> Result<Dispatches<1>, String> {
    use abi::topk_select::bitonic;
    if !topk_checks(p, t, k, splits, cand)? { return Ok(Dispatches::new()); }
    if p > bitonic::MAX_P || force_rank {
        return Err(format!("topk_select: {p} pools (force_rank {force_rank}) take the streaming top k, LEGACY's \
                            (legacy::topk_select)"));
    }
    let geom = Geom { grid: [t, 1, 1], block: bitonic::BLOCK, lds: bitonic::LDS_BYTES };
    let args = k::topk_bitonic::Args { scores: In(scores), p, k, sel: Out(sel) };
    Dispatches::one(KernelId::topk_bitonic, geom, &args, "hipModuleLaunchKernel")
}

/// The merge of each of `t` queries' `splits` top-k candidate lists in `cand` (t × splits × k u64) into sel [k, t]:
/// `lid_select`'s second launch, and the streaming top k's (`legacy::topk_select`).
pub fn topk_merge(cand: *const u64, t: u32, splits: u32, k: u32, sel: *mut i32) -> Result<Dispatch, String> {
    use abi::topk_select::merge;
    let geom = Geom { grid: [t, 1, 1], block: merge::BLOCK, lds: merge::LDS_BYTES };
    let args = k::topk_merge::Args { cand: In(cand), splits, k, sel: Out(sel) };
    Dispatch::new(KernelId::topk_merge, geom, &args, "hipModuleLaunchKernel")
}

/// The indexer's scores: the score plane [p, t] of ggml's indexer chain (`variant` 0) from the f16
/// pool cache and the queries' positions, or one of the per-operation tests' controls (1 dot unfused, 2 score
/// unfused, 3 tree reversed). `pbase` `[t]`: each query's first pool row in `cache`.
pub fn lid_scores(q: *const f32, cache: *const u16, w: *const f32, pos: *const f32, out: *mut f32, p: u32, t: u32,
                  variant: u32, pbase: *const u32) -> Result<Dispatches<1>, String> {
    use abi::lid_scores::{blocks, BLOCK, LDS_BYTES};
    if p == 0 || t == 0 { return Ok(Dispatches::new()); }
    // the HSA packet's grid is a u32 of work-items: 256K at chunk 4096 is 4x below it, 1M context is not
    let grid = blocks(p).checked_mul(t).filter(|g| g.checked_mul(BLOCK).is_some())
        .ok_or_else(|| format!("lid_scores: {p} pools x {t} queries overflow the dispatch grid"))?;
    let geom = Geom { grid: [grid, 1, 1], block: BLOCK, lds: LDS_BYTES };
    let args = k::lid_scores::Args { q: In(q), cache: In(cache), w: In(w), pos: In(pos), out: Out(out), p, variant,
                                     pbase: In(pbase) };
    Dispatches::one(KernelId::lid_scores, geom, &args, "hipModuleLaunchKernel")
}

/// The indexer in one kernel: the fused score + top-k — sel [k_sel, t] of ggml's indexer chain, without
/// the score plane. Up to 1,024 pools one split (the row is sorted whole by ggml's network); past them
/// `splits` blocks a query, merged by `topk_merge` through `cand` (t × splits × k_sel u64): two
/// launches. `force_rank`: the per-operation tests' control (rocPRIM's order where ggml's network decides ties).
pub fn lid_select(q: *const f32, cache: *const u16, w: *const f32, pos: *const f32, p: u32, t: u32, k_sel: u32,
                  splits: u32, sel: *mut i32, cand: *mut u64, force_rank: bool) -> Result<Dispatches<2>, String> {
    use abi::lid_select::{BLOCK, LDS_BYTES, MAX_P_BITONIC};
    use abi::topk_select::{MAX_K, MAX_SPLITS};
    if k_sel == 0 || k_sel > MAX_K || k_sel > p { return Err(format!("lid_select: k {k_sel} for {p} pools")); }
    let splits = if p <= MAX_P_BITONIC && !force_rank { 1 } else { splits };
    if splits == 0 || splits > MAX_SPLITS || (splits > 1 && cand.is_null()) { return Err(format!("lid_select: {splits} splits")); }
    let mut ds = Dispatches::new();
    if t == 0 { return Ok(ds); }
    let grid = t.checked_mul(splits).filter(|g| g.checked_mul(BLOCK).is_some())
        .ok_or_else(|| format!("lid_select: {t} queries x {splits} splits overflow the dispatch grid"))?;
    let geom = Geom { grid: [grid, 1, 1], block: BLOCK, lds: LDS_BYTES };
    // `cand` is null at one split: the kernel writes `sel` then
    let args = k::lid_select::Args { q: In(q), cache: In(cache), w: In(w), pos: In(pos), p, k_sel, splits,
                                     force_rank: force_rank as u32, sel: Out(sel), cand: MaybeOut(cand) };
    ds.add(KernelId::lid_select, geom, &args, "hipModuleLaunchKernel")?;
    if splits > 1 { ds.push(topk_merge(cand, t, splits, k_sel, sel))?; }
    Ok(ds)
}

/// The indexer's selection at decode: the top k of each of `t` rows of p scores [p, t] for the decode plans'
/// few rows — ggml's network up to 1,024 pools, the radix select past them.
pub fn topk_rows(scores: *const f32, pos: *const f32, p: u32, t: u32, k: u32, sel: *mut i32)
                 -> Result<Dispatches<1>, String> {
    if p <= abi::topk_select::bitonic::MAX_P {
        return topk_select(scores, p, t, k, 1, sel, null_mut(), false);
    }
    topk_radix("topk_rows", scores, pos, p, t, k, sel)
}

/// The radix select of each of `t` rows of p scores [p, t], for any p (see `abi::topk_radix`): of equal scores the
/// lower index comes first, where ggml's network has an order of its own. The caller's name is `what`.
fn topk_radix(what: &str, scores: *const f32, pos: *const f32, p: u32, t: u32, k: u32, sel: *mut i32)
              -> Result<Dispatches<1>, String> {
    use abi::topk_radix::{BLOCK, KEEP, LDS_BYTES};
    if k == 0 || k > KEEP || k > p { return Err(format!("{what}: k {k} for {p} pools")); }
    if t == 0 { return Ok(Dispatches::new()); }
    let geom = Geom { grid: [t, 1, 1], block: BLOCK, lds: LDS_BYTES };
    let args = k::topk_radix::Args { scores: In(scores), pos: In(pos), p, k, sel: Out(sel) };
    Dispatches::one(KernelId::topk_radix, geom, &args, "hipModuleLaunchKernel")
}

/// The tensor-core indexer (the inexact form of `lid_select`): per slab of at most SLAB queries, its score plane (`abi::lid_wmma`;
/// groups of NQ queries sharing pbase at prefill, `grouped`, else one query a block) into `plane` (p × min(t, SLAB)
/// f32), then `topk_rows` into the slab's rows of sel [k, t]. Two launches a slab and t / SLAB slabs, a count with no
/// static bound (t is the chunk's rows): each slab's launches are made from the arguments as the slabs are taken.
pub fn lid_wmma_select(q: *const f32, cache: *const u16, w: *const f32, pos: *const f32, p: u32, t: u32, k: u32,
                       plane: *mut f32, sel: *mut i32, pbase: *const u32, grouped: bool)
                       -> impl Iterator<Item = Result<Dispatches<2>, String>> {
    use abi::lid_wmma::{HEADS, HEAD_DIM, NQ, SLAB};
    let nq = if grouped { NQ } else { 1 };
    (0..t).step_by(SLAB as usize).map(move |s0| {
        let (ts, s) = (SLAB.min(t - s0), s0 as usize);
        let mut ds = Dispatches::new();
        ds.push(lid_wmma_plane(q.wrapping_add(s * HEADS * HEAD_DIM), cache, w.wrapping_add(s * HEADS),
                                pos.wrapping_add(s), plane, p, ts, pbase.wrapping_add(s), nq))?;
        ds.push(topk_rows(plane, pos.wrapping_add(s), p, ts, k, sel.wrapping_add(s * k as usize)))?;
        Ok(ds)
    })
}

/// The tensor-core score plane (see `abi::lid_wmma`): out `[t][p]` f32 for t queries in groups of nq (NQ or 1).
pub fn lid_wmma_plane(q: *const f32, cache: *const u16, w: *const f32, pos: *const f32, out: *mut f32, p: u32, t: u32,
                      pbase: *const u32, nq: u32) -> Result<Dispatches<1>, String> {
    use abi::lid_wmma::{BLOCK, LDS_BYTES, NQ, TILE};
    if nq != NQ && nq != 1 { return Err(format!("lid_wmma: groups of {nq} (NQ or 1)")); }
    if t == 0 { return Ok(Dispatches::new()); }
    let geom = Geom { grid: [p.div_ceil(TILE), t.div_ceil(nq), 1], block: BLOCK, lds: LDS_BYTES };
    let args = k::lid_wmma::Args { q: In(q), cache: In(cache), w: In(w), pos: In(pos), out: Out(out), p, t,
                                   pbase: In(pbase), nq };
    Dispatches::one(KernelId::lid_wmma, geom, &args, "lid_wmma")
}

/// The decode plans' indexer — the score plane by the parallel kernel (`lid_scores`) into `scores` (p × t f32 of
/// scratch: at most 1 MiB for t <= 4 at 256K), then `topk_rows`: two launches.
pub fn lid_decode(q: *const f32, cache: *const u16, w: *const f32, pos: *const f32, p: u32, t: u32, k_sel: u32,
                  scores: *mut f32, sel: *mut i32, pbase: *const u32) -> Result<Dispatches<2>, String> {
    let mut ds = Dispatches::new();
    ds.push(lid_scores(q, cache, w, pos, scores, p, t, 0, pbase))?;
    ds.push(topk_rows(scores, pos, p, t, k_sel, sel))?;
    Ok(ds)
}

/// The grouped expert GEMM (see `abi::exl3_moe_gemm`), three launches: the route kernel groups the slots of
/// ids `[slots]` by expert into `meta` (`meta_ints(slots, experts)` i32), the gather writes each slot's input rotated
/// by its expert's suh and H128 in that order as fp16 into `a16` (slots·16·kts halves; x is `[slots / x_div][16·kts]`),
/// then y `[slots][16·nts]` = H(a · W_hat)/√128 ⊙ svh of each slot's expert, the trellis stack
/// `[experts][kts][nts][16K]` decoded inside the GEMM.
pub fn exl3_moe_gemm(x: *const f32, trellis: *const u16, ids: *const i32, suh: *const f32, svh: *const f32,
                     meta: *mut i32, a16: *mut u16, y: *mut f32, slots: u32, experts: u32, kts: u32, nts: u32, k: u32,
                     x_div: u32, v2: bool) -> Result<Dispatches<3>, String> {
    let v2 = v2 && k <= 3; // exl3_moe_gemm2 takes the experts' K, 2 and 3
    moe_check("exl3_moe_gemm", slots, experts, kts, nts, k, x_div, v2)?;
    let mut ds = Dispatches::new();
    moe_route(&mut ds, ids, meta, slots, experts, v2)?;
    moe_gather(&mut ds, x, ids, meta, suh, a16, slots, experts, kts, x_div)?;
    moe_gemm(&mut ds, a16, trellis, meta, svh, y, slots, experts, kts, nts, k, v2, false)?;
    Ok(ds)
}

/// The routed FFN's first half, five launches: one route (into `meta`), then gate and up each gathered from
/// x `[slots / x_div][16·kts]` (into `a16`, slots·16·kts halves) and through `exl3_moe_gemm2` in expert order, gate's
/// rows then up's into `gu` `[2·slots][16·nts]` f32. K 2 or 3, the same for both.
pub fn exl3_moe_gu(x: *const f32, ids: *const i32, trellis: [*const u16; 2], suh: [*const f32; 2], svh: [*const f32; 2],
                   meta: *mut i32, a16: *mut u16, gu: *mut f32, slots: u32, experts: u32, kts: u32, nts: u32, k: u32,
                   x_div: u32) -> Result<Dispatches<5>, String> {
    moe_check("exl3_moe_gu", slots, experts, kts, nts, k, x_div, true)?;
    if k > 3 { return Err(format!("exl3_moe_gu: K={k}, exl3_moe_gemm2 takes 2 and 3")); }
    let mut ds = Dispatches::new();
    moe_route(&mut ds, ids, meta, slots, experts, true)?;
    for p in 0..2 {
        moe_gather(&mut ds, x, ids, meta, suh[p], a16, slots, experts, kts, x_div)?;
        let gu = gu.wrapping_add(p * scratch(&[slots, 16, nts]));
        moe_gemm(&mut ds, a16, trellis[p], meta, svh[p], gu, slots, experts, kts, nts, k, true, true)?;
    }
    Ok(ds)
}

/// The routed FFN's second half, after `exl3_moe_gu` with its `meta` and `a16`, two launches: `exl3_moe_act` takes gu
/// `[2·slots][16·kts]` through the clamped SwiGLU (`limit`) and down's input transform into `a16` (slots·16·kts halves,
/// of its own kts), then the down GEMM writes y `[slots][16·nts]` in slot order. y may be gu (the act reads it all
/// before the GEMM writes).
pub fn exl3_moe_down(gu: *const f32, ids: *const i32, trellis: *const u16, suh: *const f32, svh: *const f32,
                     meta: *const i32, a16: *mut u16, y: *mut f32, slots: u32, experts: u32, kts: u32, nts: u32, k: u32,
                     limit: f32) -> Result<Dispatches<2>, String> {
    use abi::exl3_moe_gemm::{GATHER_BLOCK, GATHER_LDS_BYTES};
    moe_check("exl3_moe_down", slots, experts, kts, nts, k, 1, true)?;
    if k > 3 { return Err(format!("exl3_moe_down: K={k}, exl3_moe_gemm2 takes 2 and 3")); }
    let geom = Geom { grid: [slots, 1, 1], block: GATHER_BLOCK, lds: GATHER_LDS_BYTES };
    let args = k::exl3_moe_act::Args { gu: In(gu), ids: In(ids), meta: In(meta), suh: In(suh), a: Out(a16.cast()),
                                       experts, inter: 16 * kts, slots, limit };
    let mut ds = Dispatches::new();
    ds.add(KernelId::exl3_moe_act, geom, &args, "exl3_moe_act")?;
    moe_gemm(&mut ds, a16, trellis, meta, svh, y, slots, experts, kts, nts, k, true, false)?;
    Ok(ds)
}

fn moe_check(what: &str, slots: u32, experts: u32, kts: u32, nts: u32, k: u32, x_div: u32, v2: bool) -> Result<(), String> {
    use abi::exl3_moe_gemm::{KS, MAX_EXPERTS, MAX_INF, NT, NT2};
    let nt = if v2 { NT2 } else { NT };
    if !(2..=5).contains(&k) || kts % KS != 0 || nts % (nt / 16) != 0 || experts == 0 || experts > MAX_EXPERTS || slots == 0
        || slots >= 1 << 16 || kts > MAX_INF / 16 || x_div == 0 || slots % x_div != 0 {
        return Err(format!("{what}: K={k}, {kts} x {nts} tiles, {experts} experts, {slots} slots by {x_div}"));
    }
    Ok(())
}

/// After `ds`, the slots grouped by expert into `meta`, tiles of MT2 rows for `exl3_moe_gemm2`, else MT.
fn moe_route<const N: usize>(ds: &mut Dispatches<N>, ids: *const i32, meta: *mut i32, slots: u32, experts: u32,
                             v2: bool) -> Result<(), String> {
    use abi::exl3_moe_gemm::{MT, MT2, ROUTE_BLOCK, ROUTE_LDS_BYTES};
    let geom = Geom { grid: [1, 1, 1], block: ROUTE_BLOCK, lds: ROUTE_LDS_BYTES };
    let args = k::exl3_moe_route::Args { ids: In(ids), slots, experts, meta: Out(meta), mt: if v2 { MT2 } else { MT } };
    ds.add(KernelId::exl3_moe_route, geom, &args, "exl3_moe_route")
}

/// After `ds`, each slot's input rotated by its expert's suh and H128, as fp16 rows in expert order into `a16`.
fn moe_gather<const N: usize>(ds: &mut Dispatches<N>, x: *const f32, ids: *const i32, meta: *const i32,
                              suh: *const f32, a16: *mut u16, slots: u32, experts: u32, kts: u32, x_div: u32)
                              -> Result<(), String> {
    use abi::exl3_moe_gemm::{GATHER_BLOCK, GATHER_LDS_BYTES};
    let geom = Geom { grid: [slots, 1, 1], block: GATHER_BLOCK, lds: GATHER_LDS_BYTES };
    let args = k::exl3_moe_gather::Args { x: In(x), ids: In(ids), meta: In(meta), suh: In(suh), a: Out(a16.cast()),
                                          experts, inf: 16 * kts, x_div };
    ds.add(KernelId::exl3_moe_gather, geom, &args, "exl3_moe_gather")
}

/// After `ds`, the grouped GEMM over the gathered rows: `exl3_moe_gemm2` (after Kyojin's mpw2; K 2 or 3; rows
/// of y in expert order if asked) or `exl3_moe_gemm` (slot order), the same sums in the same order.
fn moe_gemm<const N: usize>(ds: &mut Dispatches<N>, a16: *const u16, trellis: *const u16, meta: *const i32,
                            svh: *const f32, y: *mut f32, slots: u32, experts: u32, kts: u32, nts: u32, k: u32,
                            v2: bool, expert_order: bool) -> Result<(), String> {
    use abi::exl3_moe_gemm::{max_tiles, BLOCK, LDS_BYTES, LDS_BYTES2, NT, NT2};
    let (lds, nt) = if v2 { (LDS_BYTES2, NT2) } else { (LDS_BYTES, NT) };
    let geom = Geom { grid: [nts / (nt / 16), max_tiles(slots, experts), 1], block: BLOCK, lds };
    let (a, trellis, meta, svh, y) = (In(a16.cast()), In(trellis), In(meta), In(svh), Out(y));
    // two entries: only exl3_moe_gemm2 takes the row order
    if v2 {
        let args = k::exl3_moe_gemm2::Args { a, trellis, meta, svh, y, slots, experts, kts, nts, k,
                                             expert_order: expert_order as u32 };
        ds.add(KernelId::exl3_moe_gemm2, geom, &args, "exl3_moe_gemm")
    } else {
        let args = k::exl3_moe_gemm::Args { a, trellis, meta, svh, y, slots, experts, kts, nts, k };
        ds.add(KernelId::exl3_moe_gemm, geom, &args, "exl3_moe_gemm")
    }
}

/// An mHC site's input side (see `abi::hc_mix`) for nt tokens of d.
pub fn hc_mix(x: *const f32, fnw: *const u16, scale: *const f32, base: *const f32, dst: *mut f32, nt: u32, d: u32,
              rms_eps: f32, eps: f32, iters: u32) -> Result<Dispatch, String> {
    use abi::hc_mix::{BLOCK, HC, LDS_BYTES, TOKENS};
    if nt == 0 || iters == 0 || count("hc_mix", &[HC, d])? % (16 * (BLOCK / 32)) != 0 {
        return Err(format!("hc_mix: {nt} tokens of {d}, {iters} iterations"));
    }
    let geom = Geom { grid: [nt.div_ceil(TOKENS), 1, 1], block: BLOCK, lds: LDS_BYTES };
    let args = k::hc_mix::Args { x: In(x), fnw: In(fnw.cast()), scale: In(scale), base: In(base), dst: Out(dst), nt, d,
                                 rms_eps, eps, iters };
    Dispatch::new(KernelId::hc_mix, geom, &args, "hc_mix")
}

/// `hc_mix`'s decode variant (see `abi::hc_mix::NAME_PART`) for nt ≤ DEC_ROWS tokens of d, the split-K pass into
/// part `[SLICES][nt][MIX + 1]`.
pub fn hc_mix_part(x: *const f32, fnw: *const u16, part: *mut f32, nt: u32, d: u32) -> Result<Dispatch, String> {
    use abi::hc_mix::{BLOCK, DEC_ROWS, HC, LDS_PART, SLICES};
    if nt == 0 || nt > DEC_ROWS || count("hc_mix_part", &[HC, d])? % (SLICES * 16 * (BLOCK / 32)) != 0 {
        return Err(format!("hc_mix_part: {nt} tokens of {d}"));
    }
    let geom = Geom { grid: [SLICES, 1, 1], block: BLOCK, lds: LDS_PART };
    let args = k::hc_mix_part::Args { x: In(x), fnw: In(fnw.cast()), part: Out(part), nt, d };
    Dispatch::new(KernelId::hc_mix_part, geom, &args, "hc_mix_part")
}

/// `hc_mix`'s decode variant, the finish (see `abi::hc_mix::NAME_FIN`), from `hc_mix_part`'s partials.
pub fn hc_mix_fin(x: *const f32, part: *const f32, scale: *const f32, base: *const f32, dst: *mut f32, nt: u32, d: u32,
                  rms_eps: f32, eps: f32, iters: u32) -> Result<Dispatch, String> {
    use abi::hc_mix::{BLOCK, DEC_ROWS, LDS_FIN};
    if nt == 0 || nt > DEC_ROWS || iters == 0 { return Err(format!("hc_mix_fin: {nt} tokens, {iters} iterations")); }
    let geom = Geom { grid: [nt, 1, 1], block: BLOCK, lds: LDS_FIN };
    let args = k::hc_mix_fin::Args { x: In(x), part: In(part), scale: In(scale), base: In(base), dst: Out(dst), nt, d,
                                     rms_eps, eps, iters };
    Dispatch::new(KernelId::hc_mix_fin, geom, &args, "hc_mix_fin")
}

/// A dense EXL3 linear's weight in its original basis (see `abi::exl3_fold`), w fp16
/// [16·kts, 16·nts].
pub fn exl3_fold2(trellis: *const u16, suh: *const f32, svh: *const f32, w: *mut u16, kts: u32, nts: u32, k: u32)
                  -> Result<Dispatch, String> {
    use abi::exl3_fold::{BLOCK, LDS_BYTES};
    if !exl3_dense_rate(k) || kts % 8 != 0 || nts % 8 != 0 || kts == 0 || nts == 0 {
        return Err(format!("exl3_fold2: K={k}, {kts} x {nts} tiles (K 2..=5 or 8, both multiples of 8)"));
    }
    let geom = Geom { grid: [kts / 8, nts / 8, 1], block: BLOCK, lds: LDS_BYTES };
    if k == 8 {
        let args = k::exl3_fold8::Args { trellis: In(trellis), suh: In(suh), svh: In(svh), w: Out(w.cast()), kts, nts };
        return Dispatch::new(KernelId::exl3_fold8, geom, &args, "exl3_fold8");
    }
    let args = k::exl3_fold::Args { trellis: In(trellis), suh: In(suh), svh: In(svh), w: Out(w.cast()), kts, nts, k };
    Dispatch::new(KernelId::exl3_fold2, geom, &args, "exl3_fold2")
}

/// `exl3_fold2`'s weight stored transposed (see `abi::exl3_fold_t`), w `[in][out]` fp16.
pub fn exl3_fold2t(trellis: *const u16, suh: *const f32, svh: *const f32, w: *mut u16, kts: u32, nts: u32, k: u32)
                   -> Result<Dispatch, String> {
    use abi::exl3_fold_t::{BLOCK, LDS_BYTES};
    if !exl3_dense_rate(k) || kts % 8 != 0 || nts % 8 != 0 || kts == 0 || nts == 0 {
        return Err(format!("exl3_fold2t: K={k}, {kts} x {nts} tiles (K 2..=5 or 8, both multiples of 8)"));
    }
    let geom = Geom { grid: [nts / 8, kts / 8, 1], block: BLOCK, lds: LDS_BYTES };
    if k == 8 {
        let args = k::exl3_fold8::Args { trellis: In(trellis), suh: In(suh), svh: In(svh), w: Out(w.cast()), kts, nts };
        return Dispatch::new(KernelId::exl3_fold8t, geom, &args, "exl3_fold8t");
    }
    let args = k::exl3_fold::Args { trellis: In(trellis), suh: In(suh), svh: In(svh), w: Out(w.cast()), kts, nts, k };
    Dispatch::new(KernelId::exl3_fold2t, geom, &args, "exl3_fold2t")
}

/// rms_norm·w (see `abi::rms_norm`): `rows` rows of x, `stride` floats apart, into y `[rows][ncols]`; a non-null
/// `gate` `[rows][ncols]` multiplies by its sigmoid (KDA's output gate).
#[allow(clippy::too_many_arguments)]
pub fn rms_norm(x: *const f32, w: *const f32, gate: *const f32, y: *mut f32, rows: u32, ncols: u32, stride: u32,
                eps: f32) -> Result<Dispatch, String> {
    use abi::rms_norm::{block, LDS_BYTES};
    if rows == 0 || ncols == 0 || stride < ncols { return Err(format!("rms_norm: {rows} rows of {ncols} at stride {stride}")); }
    let geom = Geom { grid: [rows, 1, 1], block: block(ncols), lds: LDS_BYTES };
    let narrow = block(ncols) == 256;
    // a null gate is the plain entry, which has none
    if gate.is_null() {
        let id = if narrow { KernelId::rms_norm_256 } else { KernelId::rms_norm_1024 };
        let args = k::rms_norm::Args { x: In(x), w: In(w), y: Out(y), ncols, stride, eps };
        Dispatch::new(id, geom, &args, "rms_norm")
    } else {
        let id = if narrow { KernelId::rms_norm_gate_256 } else { KernelId::rms_norm_gate_1024 };
        let args = k::rms_norm_gate::Args { x: In(x), w: In(w), g: In(gate), y: Out(y), ncols, stride, eps };
        Dispatch::new(id, geom, &args, "rms_norm")
    }
}

/// KDA's gates (see `abi::kda_gate`): the decay gate `y[..n]` from `x[n]` (d_inner channels per row, head_dim per
/// head), then beta y[n..n + nb] from b's rows (n_head each, `b_stride` floats apart).
#[allow(clippy::too_many_arguments)]
pub fn kda_gate(x: *const f32, dt_bias: *const f32, a: *const f32, y: *mut f32, n: u32, d_inner: u32, head_dim: u32,
                lower: f32, b: *const f32, b_stride: u32, n_head: u32) -> Result<Dispatch, String> {
    use abi::kda_gate::{grid, BLOCK, LDS_BYTES};
    if n == 0 || d_inner == 0 || head_dim == 0 || n % d_inner != 0 || d_inner % head_dim != 0 || n_head != d_inner / head_dim
        || b_stride < n_head {
        return Err(format!("kda_gate: {n} elements, {d_inner} channels, heads of {head_dim}, beta {n_head} at stride {b_stride}"));
    }
    let nb = n / d_inner * n_head;
    let all = n.checked_add(nb).ok_or_else(|| format!("kda_gate: {n} and {nb} elements: more than a u32 holds"))?;
    let geom = Geom { grid: [grid(all), 1, 1], block: BLOCK, lds: LDS_BYTES };
    let args = k::kda_gate::Args { x: In(x), dt_bias: In(dt_bias), a: In(a), y: Out(y), n, d_inner, head_dim, lower,
                                   b: In(b), b_stride, n_head, nb };
    Dispatch::new(KernelId::kda_gate, geom, &args, "kda_gate")
}

/// Gated DeltaNet's gates (see `abi::gdn_gate`): the decay gate of `rows` rows of `heads` heads, each value for
/// `head_dim` channels, then beta; x's and b's rows `strides` floats apart.
#[allow(clippy::too_many_arguments)]
pub fn gdn_gate(x: *const f32, dt_bias: *const f32, a: *const f32, b: *const f32, y: *mut f32, heads: u32, rows: u32,
                head_dim: u32, strides: [u32; 2]) -> Result<Dispatch, String> {
    use abi::gdn_gate::{grid, BLOCK, LDS_BYTES};
    let [x_stride, b_stride] = strides;
    if heads == 0 || rows == 0 || head_dim == 0 || x_stride < heads || b_stride < heads {
        return Err(format!("gdn_gate: {rows} rows of {heads} heads of {head_dim}, at {x_stride} and {b_stride}"));
    }
    // the gate's channels, then one beta: `head_dim + 1` floats a head of a row
    let all = head_dim.checked_add(1).and_then(|n| n.checked_mul(heads)).and_then(|n| n.checked_mul(rows));
    let all = all.ok_or_else(|| {
        format!("gdn_gate: {rows} rows of {heads} heads of {head_dim}: more elements than a u32 holds")
    })?;
    let geom = Geom { grid: [grid(all), 1, 1], block: BLOCK, lds: LDS_BYTES };
    let args = k::gdn_gate::Args { x: In(x), dt_bias: In(dt_bias), a: In(a), b: In(b), y: Out(y), heads, rows, head_dim,
                                   x_stride, b_stride };
    Dispatch::new(KernelId::gdn_gate, geom, &args, "gdn_gate")
}

/// LayerNorm (see `abi::layer_norm`): rows × channels × samples rows of `ncols` at x's strides (floats).
#[allow(clippy::too_many_arguments)]
pub fn layer_norm(x: *const f32, w: *const f32, b: *const f32, y: *mut f32, ncols: u32, nrows: u32, nchannels: u32,
                  nsamples: u32, strides: [u32; 3], eps: f32) -> Result<Dispatch, String> {
    use abi::layer_norm::{BLOCK, LDS_BYTES, MAX_COLS};
    if ncols == 0 || ncols > MAX_COLS || nrows == 0 || nchannels == 0 || nsamples == 0 {
        return Err(format!("layer_norm: {nrows} x {nchannels} x {nsamples} rows of {ncols} (at most {MAX_COLS} columns)"));
    }
    let [s_row, s_channel, s_sample] = strides;
    let geom = Geom { grid: [nrows, nchannels, nsamples], block: BLOCK, lds: LDS_BYTES };
    let args = k::layer_norm::Args { x: In(x), w: In(w), b: In(b), y: Out(y), ncols, nrows, nchannels, s_row, s_channel,
                                     s_sample, eps };
    Dispatch::new(KernelId::layer_norm, geom, &args, "layer_norm")
}

/// l2_norm (see `abi::l2_norm`): rows × channels × samples rows of `ncols`, at x's strides (in floats).
#[allow(clippy::too_many_arguments)]
pub fn l2_norm(x: *const f32, y: *mut f32, ncols: u32, nrows: u32, nchannels: u32, nsamples: u32, strides: [u32; 3],
               eps: f32) -> Result<Dispatch, String> {
    l2_norm_as(KernelId::l2_norm, "l2_norm", x, y, [ncols, nrows, nchannels, nsamples], strides, eps)
}

/// `l2_norm` with eps added to the sum of the squares (`abi::l2_norm`'s NAME_ADD_EPS), at the same arguments.
#[allow(clippy::too_many_arguments)]
pub fn l2_norm_add_eps(x: *const f32, y: *mut f32, ncols: u32, nrows: u32, nchannels: u32, nsamples: u32,
                       strides: [u32; 3], eps: f32) -> Result<Dispatch, String> {
    l2_norm_as(KernelId::l2_norm_add_eps, "l2_norm_add_eps", x, y, [ncols, nrows, nchannels, nsamples], strides, eps)
}

/// Either form of l2_norm, `id`, named `what`.
fn l2_norm_as(id: KernelId, what: &'static str, x: *const f32, y: *mut f32, dims: [u32; 4], strides: [u32; 3], eps: f32)
              -> Result<Dispatch, String> {
    use abi::l2_norm::{BLOCK, LDS_BYTES, MAX_COLS};
    let [ncols, nrows, nchannels, nsamples] = dims;
    if ncols == 0 || ncols > MAX_COLS || nrows == 0 || nchannels == 0 || nsamples == 0 {
        return Err(format!("{what}: {nrows} x {nchannels} x {nsamples} rows of {ncols} (at most {MAX_COLS} columns)"));
    }
    let [s_row, s_channel, s_sample] = strides;
    let geom = Geom { grid: [nrows, nchannels, nsamples], block: BLOCK, lds: LDS_BYTES };
    let args = k::l2_norm::Args { x: In(x), y: Out(y), ncols, nrows, nchannels, s_row, s_channel, s_sample, eps };
    Dispatch::new(id, geom, &args, what)
}

/// The pair norm (see `abi::rms_norm`, PAIR_NAMES): `rows` rows of y [2 · ncols] from x0 and x1 (rows `s0` and `s1`
/// floats apart).
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_pair(x0: *const f32, w0: *const f32, x1: *const f32, w1: *const f32, y: *mut f32, rows: u32, ncols: u32,
                     s0: u32, s1: u32, eps: f32) -> Result<Dispatch, String> {
    use abi::rms_norm::{block, LDS_BYTES};
    if rows == 0 || ncols == 0 || s0 < ncols || s1 < ncols { return Err(format!("rms_norm_pair: {rows} rows of {ncols} at {s0} and {s1}")); }
    let id = if block(ncols) == 256 { KernelId::rms_norm_pair_256 } else { KernelId::rms_norm_pair_1024 };
    let geom = Geom { grid: [rows, 2, 1], block: block(ncols), lds: LDS_BYTES };
    let args = k::rms_norm_pair::Args { x0: In(x0), w0: In(w0), x1: In(x1), w1: In(w1), y: Out(y), ncols, s0, s1, eps };
    Dispatch::new(id, geom, &args, "rms_norm_pair")
}

/// The embedding gather (see `abi::embed_q8`): `rows` ids into y [d, copies, rows].
pub fn embed_q8(table: *const u8, row_bytes: u32, ids: *const i32, y: *mut f32, rows: u32, d: u32, copies: u32)
                -> Result<Dispatch, String> {
    use abi::embed_q8::{BLOCK, LDS_BYTES};
    if rows == 0 || d == 0 || d % 32 != 0 || copies == 0 || row_bytes != d / 32 * 34 {
        return Err(format!("embed_q8: {rows} rows of {d} ({row_bytes} bytes a row), {copies} copies"));
    }
    let geom = Geom { grid: [d.div_ceil(BLOCK), rows, 1], block: BLOCK, lds: LDS_BYTES };
    let args = k::embed_q8::Args { table: In(table), row_bytes, ids: In(ids), y: Out(y), d, copies };
    Dispatch::new(KernelId::embed_q8, geom, &args, "embed_q8")
}

/// The mean over the mHC streams (see `abi::hc_mean`): y [d, rows] from x [d, hc, rows].
pub fn hc_mean(x: *const f32, y: *mut f32, d: u32, hc: u32, rows: u32) -> Result<Dispatch, String> {
    use abi::hc_mean::{grid, BLOCK, LDS_BYTES};
    let n = count("hc_mean", &[d, rows])?;
    if n == 0 || hc == 0 { return Err(format!("hc_mean: {rows} rows of {d}, {hc} streams")); }
    let geom = Geom { grid: [grid(n), 1, 1], block: BLOCK, lds: LDS_BYTES };
    let args = k::hc_mean::Args { x: In(x), y: Out(y), d, hc, n, inv: 1.0 / hc as f32 };
    Dispatch::new(KernelId::hc_mean, geom, &args, "hc_mean")
}

/// The f32 add (see `abi::add_f32`): y = a + b over n floats.
pub fn add_f32(a: *const f32, b: *const f32, y: *mut f32, n: u32) -> Result<Dispatch, String> {
    use abi::add_f32::{grid, BLOCK, LDS_BYTES};
    if n == 0 { return Err("add_f32: no elements".into()); }
    let geom = Geom { grid: [grid(n), 1, 1], block: BLOCK, lds: LDS_BYTES };
    Dispatch::new(KernelId::add_f32, geom, &k::add_f32::Args { a: In(a), b: In(b), y: Out(y), n }, "add_f32")
}

/// Grid y's limit: a launch over more rows than this is several, each on its own rows.
const GRID_Y: u32 = 65535;

/// The f32 row gather (see `abi::gather_rows`): y `[d, rows]` from x's rows `idx[r]`, `stride` floats apart. A row is a
/// block on grid y, so past `GRID_Y` rows (the portable attention's gather is rows x selected cells) the rows go in
/// launches of at most `GRID_Y`, each on its slice of idx and y: the same copies, and up to `GRID_Y` the same launch.
/// Their count, rows / `GRID_Y`, has no static bound: each launch is made from the arguments as they are taken.
pub fn gather_rows(x: *const c_void, idx: *const i32, y: *mut f32, d: u32, rows: u32, stride: u32, f16: bool)
                   -> Result<impl Iterator<Item = Result<Dispatch, String>>, String> {
    use abi::gather_rows::{BLOCK, LDS_BYTES};
    if d == 0 || rows == 0 || stride < d { return Err(format!("gather_rows: {rows} rows of {d} at stride {stride}")); }
    Ok((0..rows).step_by(GRID_Y as usize).map(move |r0| {
        let n = (rows - r0).min(GRID_Y);
        let (idx, y) = (In(idx.wrapping_add(r0 as usize)), Out(y.wrapping_add(r0 as usize * d as usize)));
        let geom = Geom { grid: [d.div_ceil(BLOCK), n, 1], block: BLOCK, lds: LDS_BYTES };
        // the f16 source is its own entry
        if f16 {
            let args = k::gather_rows_f16::Args { x: In(x.cast()), idx, y, d, stride };
            Dispatch::new(KernelId::gather_rows_f16, geom, &args, "gather_rows")
        } else {
            let args = k::gather_rows::Args { x: In(x.cast()), idx, y, d, stride };
            Dispatch::new(KernelId::gather_rows, geom, &args, "gather_rows")
        }
    }))
}

/// The sparse selection's expansion (see `abi::sel_expand`): `mode` 0 the cells, 1 the mask, 2 visible, into out
/// [select_k · kpool + kpool − 1, queries].
#[allow(clippy::too_many_arguments)]
pub fn sel_expand(mode: usize, sel: *const i32, pc_i: *const i32, cbase: *const f32, pc_f: *const f32,
                  tail_i: *const i32, tail_f: *const f32, pos: *const f32, out: *mut u32, select_k: u32, kpool: u32,
                  queries: u32) -> Result<Dispatch, String> {
    use abi::sel_expand::{BLOCK, LDS_BYTES};
    if mode > 2 || kpool == 0 || queries == 0 { return Err(format!("sel_expand: mode {mode}, {queries} queries, kpool {kpool}")); }
    let slots = count("sel_expand", &[select_k, kpool])?.checked_add(kpool - 1)
        .ok_or_else(|| format!("sel_expand: {select_k} pools of {kpool}: more cells than a u32 holds"))?;
    let id = [KernelId::sel_expand_cells, KernelId::sel_expand_mask, KernelId::sel_expand_valid][mode];
    let geom = Geom { grid: [slots.div_ceil(BLOCK), queries, 1], block: BLOCK, lds: LDS_BYTES };
    // `cbase` is null where the queries have no slot bases
    let args = k::sel_expand::Args { sel: In(sel), pc_i: In(pc_i), cbase: Maybe(cbase), pc_f: In(pc_f),
                                     tail_i: In(tail_i), tail_f: In(tail_f), pos: In(pos), out: Out(out), select_k,
                                     kpool };
    Dispatch::new(id, geom, &args, "sel_expand")
}

/// KDA's prefill scan (see `abi::gdn_scan`): ggml's packed output for `rows` rows of `heads` heads; `strides` in floats
/// are q's (and k's) head and row, v's head and row, the gate's and beta's head and row (beta's units).
#[allow(clippy::too_many_arguments)]
pub fn gdn_scan(q: *const f32, k: *const f32, v: *const f32, g: *const f32, beta: *const f32, state: *const f32,
                out: *mut f32, heads: u32, rows: u32, strides: [u32; 6], scale: f32, kslots: u32)
                -> Result<Dispatch, String> {
    use abi::gdn_scan::{blocks_per_head, BLOCK, LDS_BYTES};
    if heads == 0 || rows == 0 || kslots == 0 { return Err(format!("gdn_scan: {rows} rows, {heads} heads, {kslots} slots")); }
    let [sq1, sq2, sv1, sv2, sb1, sb2] = strides;
    let geom = Geom { grid: [heads, blocks_per_head(), 1], block: BLOCK, lds: LDS_BYTES };
    let args = k::gdn_scan::Args { q: In(q), k: In(k), v: In(v), g: In(g), beta: In(beta), state: In(state),
                                   out: Out(out), heads, rows, sq1, sq2, sv1, sv2, sb1, sb2, scale, kslots };
    Dispatch::new(KernelId::gdn_scan, geom, &args, "gdn_scan")
}

/// The indexer's key pooling (see `abi::indexer_pool`): y [hd, pools] from the f16 caches at `cells`.
#[allow(clippy::too_many_arguments)]
pub fn indexer_pool(key: *const u16, gate: *const u16, row: u32, ape: *const f32, cells: *const i32, y: *mut f32,
                    hd: u32, pools: u32) -> Result<Dispatch, String> {
    use abi::indexer_pool::{grid, BLOCK, LDS_BYTES};
    let n = count("indexer_pool", &[hd, pools])?;
    if n == 0 || row < hd { return Err(format!("indexer_pool: {pools} pools of {hd}, cache rows {row} apart")); }
    let geom = Geom { grid: [grid(n), 1, 1], block: BLOCK, lds: LDS_BYTES };
    let args = k::indexer_pool::Args { key: In(key.cast()), gate: In(gate.cast()), row, ape: In(ape), cells: In(cells),
                                       y: Out(y), hd, n };
    Dispatch::new(KernelId::indexer_pool, geom, &args, "indexer_pool")
}

/// KDA's convolution (see `abi::kda_conv`): y [ch, rows] from the state [3, ch] and q|k|v [ch, rows] (f16 when `x16`).
pub fn kda_conv(qkv: *const c_void, state: *const f32, w: *const f32, y: *mut f32, ch: u32, rows: u32, x16: bool)
                -> Result<Dispatch, String> {
    use abi::kda_conv::{BLOCK, LDS_BYTES};
    if ch == 0 || rows == 0 { return Err(format!("kda_conv: {rows} rows of {ch}")); }
    let geom = Geom { grid: [ch.div_ceil(BLOCK), rows, 1], block: BLOCK, lds: LDS_BYTES };
    let (state, w, y) = (In(state), In(w), Out(y));
    // an f16 q|k|v is its own entry
    if x16 {
        let args = k::kda_conv_f16::Args { qkv: In(qkv.cast()), state, w, y, ch };
        Dispatch::new(KernelId::kda_conv_f16, geom, &args, "kda_conv")
    } else {
        let args = k::kda_conv_f32::Args { qkv: In(qkv.cast()), state, w, y, ch };
        Dispatch::new(KernelId::kda_conv_f32, geom, &args, "kda_conv")
    }
}

/// The convolution over gathered windows (see `abi::kda_conv::NAME_WIN`): win [4, ch, rows] into y [ch, rows].
pub fn kda_conv_win(win: *const f32, w: *const f32, y: *mut f32, ch: u32, rows: u32) -> Result<Dispatch, String> {
    use abi::kda_conv::{BLOCK, LDS_BYTES};
    if ch == 0 || rows == 0 { return Err(format!("kda_conv_win: {rows} rows of {ch}")); }
    let geom = Geom { grid: [ch.div_ceil(BLOCK), rows, 1], block: BLOCK, lds: LDS_BYTES };
    let args = k::kda_conv_win::Args { win: In(win), w: In(w), y: Out(y), ch };
    Dispatch::new(KernelId::kda_conv_win, geom, &args, "kda_conv_win")
}

/// KDA's conv state to store (see `abi::kda_conv`): y [3, ch], the window's positions from `end`.
pub fn kda_keep(qkv: *const c_void, state: *const f32, y: *mut f32, ch: u32, end: u32, x16: bool)
                -> Result<Dispatch, String> {
    use abi::kda_conv::{BLOCK, LDS_BYTES};
    if ch == 0 { return Err("kda_keep: no channels".into()); }
    let geom = Geom { grid: [ch.div_ceil(BLOCK), 1, 1], block: BLOCK, lds: LDS_BYTES };
    let (state, y) = (In(state), Out(y));
    if x16 {
        let args = k::kda_keep_f16::Args { qkv: In(qkv.cast()), state, y, ch, end };
        Dispatch::new(KernelId::kda_keep_f16, geom, &args, "kda_keep")
    } else {
        let args = k::kda_keep_f32::Args { qkv: In(qkv.cast()), state, y, ch, end };
        Dispatch::new(KernelId::kda_keep_f32, geom, &args, "kda_keep")
    }
}

/// The mHC post (see `abi::hc_post`): y [d, hc, rows]; `strides` in floats are x's row, res's stream and row, post's
/// stream and row, comb's dst stream, src stream and row; x in f16 when `x16`.
#[allow(clippy::too_many_arguments)]
pub fn hc_post(x: *const c_void, res: *const f32, post: *const f32, comb: *const f32, y: *mut f32, d: u32, hc: u32,
               rows: u32, strides: [u32; 8], x16: bool) -> Result<Dispatch, String> {
    use abi::hc_post::{grid, BLOCK, LDS_BYTES};
    let n = count("hc_post", &[d, hc, rows])?;
    if n == 0 { return Err(format!("hc_post: {rows} rows of {d}, {hc} streams")); }
    let [sx1, sr1, sr2, sp0, sp1, sc0, sc1, sc2] = strides;
    let geom = Geom { grid: [grid(n), 1, 1], block: BLOCK, lds: LDS_BYTES };
    let (res, post, comb, y) = (In(res), In(post), In(comb), Out(y));
    if x16 {
        let args = k::hc_post_f16::Args { x: In(x.cast()), sx1, res, sr1, sr2, post, sp0, sp1, comb, sc0, sc1, sc2,
                                          y, d, hc, n };
        Dispatch::new(KernelId::hc_post_f16, geom, &args, "hc_post")
    } else {
        let args = k::hc_post_f32::Args { x: In(x.cast()), sx1, res, sr1, sr2, post, sp0, sp1, comb, sc0, sc1, sc2,
                                          y, d, hc, n };
        Dispatch::new(KernelId::hc_post_f32, geom, &args, "hc_post")
    }
}

/// The gated residual's norm and its products with `down` and `inject`, which may be null (see `abi::gated_residual`):
/// a packed row into y for each of `nt` tokens. For one token a kernel of its own, with the same bits.
#[allow(clippy::too_many_arguments)]
pub fn gated_residual_down(x: *const f32, norm: *const u16, down: *const u16, inject: *const u16, y: *mut f32, d: u32,
                           rank: u32, nt: u32, eps: f32) -> Result<Dispatch, String> {
    use abi::gated_residual::{CHUNK, DOWN_BLOCK, DOWN_ROWS, LDS_BYTES, ROWS};
    if d == 0 || rank == 0 || nt == 0 || d % CHUNK != 0 || rank % CHUNK != 0 {
        return Err(format!("gated_residual_down: {nt} tokens of {d}, rank {rank}"));
    }
    let (id, rows) = match nt {
        1 => (KernelId::gated_residual_down_r1, 1),
        _ => (KernelId::gated_residual_down_r8, ROWS),
    };
    let groups = rank / DOWN_ROWS + if inject.is_null() { 0 } else { 1 };
    let geom = Geom { grid: [groups, nt.div_ceil(rows), 1], block: DOWN_BLOCK, lds: LDS_BYTES };
    let args = k::gated_residual_down::Args { x: In(x), norm: In(norm.cast()), down: In(down.cast()),
                                              inject: Maybe(inject.cast()), y: Out(y), d, rank, nt, eps };
    Dispatch::new(id, geom, &args, "gated_residual_down")
}

/// The input of a gated residual's block, y [d, nt], from `gated_residual_down`'s packed rows `low`, of `row` floats
/// (see `abi::gated_residual`). For one token a kernel of its own, with the same bits.
#[allow(clippy::too_many_arguments)]
pub fn gated_residual_up(x: *const f32, norm: *const u16, up: *const u16, low: *const f32, y: *mut f32, d: u32,
                         rank: u32, nt: u32, row: u32) -> Result<Dispatch, String> {
    use abi::gated_residual::{lds_up, BRANCHES, CHUNK, ROWS, UP_BLOCK, UP_ROWS};
    let roots = row.checked_sub(rank).is_some_and(|n| n >= BRANCHES);
    if d == 0 || rank == 0 || nt == 0 || rank % CHUNK != 0 || !roots {
        return Err(format!("gated_residual_up: {nt} tokens of {d}, rank {rank} in rows of {row}"));
    }
    let (id, rows) = match nt {
        1 => (KernelId::gated_residual_up_r1, 1),
        _ => (KernelId::gated_residual_up_r8, ROWS),
    };
    let geom = Geom { grid: [d.div_ceil(UP_ROWS), nt.div_ceil(rows), 1], block: UP_BLOCK, lds: lds_up(rows) };
    let args = k::gated_residual_up::Args { x: In(x), norm: In(norm.cast()), up: In(up.cast()), low: In(low), y: Out(y),
                                            d, rank, nt, row };
    Dispatch::new(id, geom, &args, "gated_residual_up")
}

/// The stream after a block, y [d, BRANCHES, nt]: x and in each branch `out` [d, nt] times its scale, the last values
/// of `reads`' rows of `row` floats (see `abi::gated_residual`).
#[allow(clippy::too_many_arguments)]
pub fn gated_residual_write(x: *const f32, reads: *const f32, out: *const f32, y: *mut f32, d: u32, nt: u32, row: u32)
                            -> Result<Dispatch, String> {
    use abi::gated_residual::{BRANCHES, LDS_BYTES, WRITE_BLOCK};
    if d == 0 || nt == 0 || row < 2 * BRANCHES {
        return Err(format!("gated_residual_write: {nt} tokens of {d}, rows of {row}"));
    }
    let geom = Geom { grid: [d.div_ceil(WRITE_BLOCK), BRANCHES, nt], block: WRITE_BLOCK, lds: LDS_BYTES };
    let args = k::gated_residual_write::Args { x: In(x), reads: In(reads), out: In(out), y: Out(y), d, row };
    Dispatch::new(KernelId::gated_residual_write, geom, &args, "gated_residual_write")
}

/// What `gated_residual_down` gives beside its products with `down`, for `nt` tokens: y a row for each, the branches'
/// roots and scales (see `abi::gated_residual`), with the same bits. It is the kernel for one token at rank 0.
pub fn gated_residual_scales(x: *const f32, norm: *const u16, inject: *const u16, y: *mut f32, d: u32, nt: u32,
                             eps: f32) -> Result<Dispatch, String> {
    use abi::gated_residual::{CHUNK, DOWN_BLOCK, LDS_BYTES};
    if d == 0 || nt == 0 || d % CHUNK != 0 { return Err(format!("gated_residual_scales: {nt} tokens of {d}")); }
    let geom = Geom { grid: [1, nt, 1], block: DOWN_BLOCK, lds: LDS_BYTES };
    // of rank 0 no row of down is read: any pointer does, and this one is refused if it is null
    let args = k::gated_residual_down::Args { x: In(x), norm: In(norm.cast()), down: In(inject.cast()),
                                              inject: Maybe(inject.cast()), y: Out(y), d, rank: 0, nt, eps };
    Dispatch::new(KernelId::gated_residual_down_r1, geom, &args, "gated_residual_scales")
}

/// A gated residual's normed stream in f16, y [d, BRANCHES, nt], for a library's product with `down`; the roots from
/// `reads`' rows of `row` floats (see `abi::gated_residual`).
pub fn gated_residual_wide(x: *const f32, norm: *const u16, reads: *const f32, y: *mut u16, d: u32, nt: u32, row: u32)
                           -> Result<Dispatch, String> {
    use abi::gated_residual::{BRANCHES, LDS_BYTES, WRITE_BLOCK};
    if d == 0 || nt == 0 || row < BRANCHES {
        return Err(format!("gated_residual_wide: {nt} tokens of {d}, rows of {row}"));
    }
    let geom = Geom { grid: [d.div_ceil(WRITE_BLOCK), BRANCHES, nt], block: WRITE_BLOCK, lds: LDS_BYTES };
    let args = k::gated_residual_wide::Args { x: In(x), norm: In(norm.cast()), reads: In(reads), y: Out(y.cast()), d,
                                              row };
    Dispatch::new(KernelId::gated_residual_wide, geom, &args, "gated_residual_wide")
}

/// What a library's product with `up` takes, y [rank, nt] in f16, from x, that with `down` (see `abi::gated_residual`).
pub fn gated_residual_low(x: *const f32, y: *mut u16, rank: u32, nt: u32) -> Result<Dispatch, String> {
    use abi::gated_residual::{LDS_BYTES, WRITE_BLOCK};
    if rank == 0 || nt == 0 { return Err(format!("gated_residual_low: {nt} tokens, rank {rank}")); }
    let geom = Geom { grid: [rank.div_ceil(WRITE_BLOCK), nt, 1], block: WRITE_BLOCK, lds: LDS_BYTES };
    let args = k::gated_residual_low::Args { x: In(x), y: Out(y.cast()), rank };
    Dispatch::new(KernelId::gated_residual_low, geom, &args, "gated_residual_low")
}

/// The input of a gated residual's block, y [d, nt], from `gates`, a library's product with `up` [d, BRANCHES, nt]; the
/// roots from `reads`' rows of `row` floats (see `abi::gated_residual`).
#[allow(clippy::too_many_arguments)]
pub fn gated_residual_gates(x: *const f32, norm: *const u16, gates: *const f32, reads: *const f32, y: *mut f32, d: u32,
                            nt: u32, row: u32) -> Result<Dispatch, String> {
    use abi::gated_residual::{BRANCHES, LDS_BYTES, WRITE_BLOCK};
    if d == 0 || nt == 0 || row < BRANCHES {
        return Err(format!("gated_residual_gates: {nt} tokens of {d}, rows of {row}"));
    }
    let geom = Geom { grid: [d.div_ceil(WRITE_BLOCK), nt, 1], block: WRITE_BLOCK, lds: LDS_BYTES };
    let args = k::gated_residual_gates::Args { x: In(x), norm: In(norm.cast()), gates: In(gates), reads: In(reads),
                                               y: Out(y), d, row };
    Dispatch::new(KernelId::gated_residual_gates, geom, &args, "gated_residual_gates")
}

/// The n-gram embedding's gates, `norms` the query's and the key's: y a packed row for each of `nt` tokens (see
/// `abi::ngram_embedding`). `strides`, in floats, are from a token's key to the next and from a token's value to the
/// next.
#[allow(clippy::too_many_arguments)]
pub fn ngram_gates(x: *const f32, key: *const f32, value: *const f32, norms: [*const f32; 2], y: *mut f32, d: u32,
                   nt: u32, strides: [u32; 2], eps: f32) -> Result<Dispatch, String> {
    use abi::ngram_embedding::{BRANCHES, CHUNK, GATES_BLOCK, LDS_BYTES};
    if d == 0 || nt == 0 || d % CHUNK != 0 { return Err(format!("ngram_gates: {nt} tokens of {d}")); }
    let geom = Geom { grid: [BRANCHES, nt, 1], block: GATES_BLOCK, lds: LDS_BYTES };
    let ([query_norm, key_norm], [s_key, s_value]) = (norms, strides);
    let args = k::ngram_gates::Args { x: In(x), key: In(key), value: In(value), query_norm: In(query_norm),
                                      key_norm: In(key_norm), y: Out(y), d, s_key, s_value, eps };
    Dispatch::new(KernelId::ngram_gates, geom, &args, "ngram_gates")
}

/// The stream after the n-gram embedding, y [d, BRANCHES, nt], from the stream x and the tokens' windows of packed rows
/// (see `abi::ngram_embedding`). `strides`, in floats, are win's from a position to the next, from a value to the next
/// and from a token to the next.
#[allow(clippy::too_many_arguments)]
pub fn ngram_conv(x: *const f32, win: *const f32, conv: *const u16, norm: *const f32, y: *mut f32, d: u32, nt: u32,
                  strides: [u32; 3]) -> Result<Dispatch, String> {
    use abi::ngram_embedding::{BRANCHES, CONV_BLOCK, LDS_BYTES};
    if d == 0 || nt == 0 { return Err(format!("ngram_conv: {nt} tokens of {d}")); }
    let geom = Geom { grid: [d.div_ceil(CONV_BLOCK), BRANCHES, nt], block: CONV_BLOCK, lds: LDS_BYTES };
    let [s_position, s_value, s_token] = strides;
    let args = k::ngram_conv::Args { x: In(x), win: In(win), conv: In(conv.cast()), norm: In(norm), y: Out(y), d,
                                     s_position, s_value, s_token };
    Dispatch::new(KernelId::ngram_conv, geom, &args, "ngram_conv")
}

/// Each of `heads` heads' vectors of `rows` rows, y [ncols, heads, rows], normed and its first 2 · pairs values rotated
/// at the row's position (see `abi::rms_norm_rope`). `strides`, in floats, are x's from a head to the next and from a
/// row to the next.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_rope(x: *const f32, w: *const f32, rates: *const f32, pos: *const f32, y: *mut f32, ncols: u32,
                     heads: u32, rows: u32, pairs: u32, strides: [u32; 2], eps: f32) -> Result<Dispatch, String> {
    use abi::rms_norm_rope::{BLOCK, LDS_BYTES};
    if ncols == 0 || heads == 0 || rows == 0 || pairs > ncols / 2 {
        return Err(format!("rms_norm_rope: {rows} rows of {heads} heads of {ncols}, {pairs} pairs"));
    }
    let geom = Geom { grid: [heads, rows, 1], block: BLOCK, lds: LDS_BYTES };
    let [s_head, s_row] = strides;
    let args = k::rms_norm_rope::Args { x: In(x), w: In(w), rates: In(rates), pos: In(pos), y: Out(y), ncols,
                                        nheads: heads, pairs, s_head, s_row, eps };
    Dispatch::new(KernelId::rms_norm_rope, geom, &args, "rms_norm_rope")
}

/// The mean of each four rows of x, f16 and `row` halves apart, that `cells` names: y [ncols, pools] (see
/// `abi::rows_mean`).
pub fn rows_mean(x: *const u16, cells: *const i32, y: *mut f32, row: u32, ncols: u32, pools: u32)
                 -> Result<Dispatch, String> {
    use abi::rows_mean::{grid, BLOCK, LDS_BYTES};
    let n = count("rows_mean", &[ncols, pools])?;
    if n == 0 || row < ncols { return Err(format!("rows_mean: {pools} pools of {ncols}, rows {row} apart")); }
    let geom = Geom { grid: [grid(n), 1, 1], block: BLOCK, lds: LDS_BYTES };
    let args = k::rows_mean::Args { x: In(x.cast()), cells: In(cells), y: Out(y), row, ncols, n };
    Dispatch::new(KernelId::rows_mean, geom, &args, "rows_mean")
}

/// The choice of Qwen4's indexer: for each of `t` queries [HEAD_DIM, HEADS, t] the k best of p blocks, sel [k, t], the
/// best first and of equal scores the lower block. As `lid_wmma_select`, in slabs of at most SLAB queries: the slab's
/// scores (`abi::block_scores`) into `plane` (p × min(t, SLAB) f32), then the radix select, for every p.
#[allow(clippy::too_many_arguments)]
pub fn block_choice(q: *const f32, cache: *const u16, pos: *const f32, p: u32, t: u32, k: u32, plane: *mut f32,
                    sel: *mut i32, pbase: *const u32, grouped: bool)
                    -> impl Iterator<Item = Result<Dispatches<2>, String>> {
    use abi::block_scores::{HEADS, HEAD_DIM, NQ, SLAB};
    let nq = if grouped { NQ } else { 1 };
    (0..t).step_by(SLAB as usize).map(move |s0| {
        let (ts, s) = (SLAB.min(t - s0), s0 as usize);
        let pos = pos.wrapping_add(s);
        let mut ds = Dispatches::new();
        let (q, pbase) = (q.wrapping_add(s * HEADS * HEAD_DIM), pbase.wrapping_add(s));
        ds.push(block_scores(q, cache, pos, plane, p, ts, pbase, nq))?;
        ds.push(topk_radix("block_choice", plane, pos, p, ts, k, sel.wrapping_add(s * k as usize)))?;
        Ok(ds)
    })
}

/// The scores of p blocks for each of `t` queries, out [p, t], in groups of nq, NQ or 1 (see `abi::block_scores`).
#[allow(clippy::too_many_arguments)]
pub fn block_scores(q: *const f32, cache: *const u16, pos: *const f32, out: *mut f32, p: u32, t: u32, pbase: *const u32,
                    nq: u32) -> Result<Dispatch, String> {
    use abi::block_scores::{BLOCK, LDS_BYTES, NQ, TILE};
    if p == 0 || t == 0 || (nq != NQ && nq != 1) {
        return Err(format!("block_scores: {p} blocks, {t} queries in groups of {nq} (NQ or 1)"));
    }
    let geom = Geom { grid: [p.div_ceil(TILE), t.div_ceil(nq), 1], block: BLOCK, lds: LDS_BYTES };
    let args = k::block_scores::Args { q: In(q), cache: In(cache), pos: In(pos), out: Out(out), p, t, pbase: In(pbase),
                                       nq };
    Dispatch::new(KernelId::block_scores, geom, &args, "block_scores")
}

/// Qwen4's attention over the chosen cells, out [HEAD_DIM, HEADS, n_tok], the output gate in it (see
/// `abi::sparse_attn_kv`). `strides`, in floats, are the gate's from a head to the next and from a token to the next.
#[allow(clippy::too_many_arguments)]
pub fn sparse_attn_kv(q: *const f32, gate: *const f32, k: *const u16, v: *const u16, cells: *const i32,
                      mask: *const f32, out: *mut f32, n_sel: u32, n_tok: u32, strides: [u32; 2])
                      -> Result<Dispatch, String> {
    use abi::sparse_attn_kv::{BLOCK, LDS_BYTES};
    if n_sel == 0 || n_tok == 0 { return Err(format!("sparse_attn_kv: {n_tok} tokens over {n_sel} cells")); }
    let geom = Geom { grid: [n_tok, 1, 1], block: BLOCK, lds: LDS_BYTES };
    let [s_head, s_row] = strides;
    let args = k::sparse_attn_kv::Args { q: In(q), gate: In(gate), k: In(k.cast()), v: In(v.cast()), cells: In(cells),
                                         mask: In(mask), out: Out(out), n_sel, s_head, s_row };
    Dispatch::new(KernelId::sparse_attn_kv, geom, &args, "sparse_attn_kv")
}

/// Floats `sparse_attn_kv_split` needs in `part`.
pub fn sparse_attn_kv_part_floats(n_sel: u32, n_tok: u32) -> usize {
    use abi::sparse_attn_kv_part::{PART, PIECE};
    scratch(&[n_tok, n_sel.div_ceil(PIECE as u32), PART as u32])
}

/// `sparse_attn_kv` for a few tokens, each token's cells split over several blocks: the pieces' sums to `part`, then
/// those put together (see `abi::sparse_attn_kv_part` and `abi::sparse_attn_kv_fold`). `strides` are as there.
#[allow(clippy::too_many_arguments)]
pub fn sparse_attn_kv_split(q: *const f32, gate: *const f32, k: *const u16, v: *const u16, cells: *const i32,
                            mask: *const f32, part: *mut f32, out: *mut f32, n_sel: u32, n_tok: u32,
                            strides: [u32; 2]) -> Result<Dispatches<2>, String> {
    use abi::sparse_attn_kv_part::{BLOCK, LDS_BYTES, PIECE};
    if n_sel == 0 || n_tok == 0 { return Err(format!("sparse_attn_kv_split: {n_tok} tokens over {n_sel} cells")); }
    let pieces = n_sel.div_ceil(PIECE as u32);
    let geom = Geom { grid: [pieces, n_tok, 1], block: BLOCK, lds: LDS_BYTES };
    let args = k::sparse_attn_kv_part::Args { q: In(q), k: In(k.cast()), v: In(v.cast()), cells: In(cells),
                                              mask: In(mask), part: Out(part), n_sel, pieces };
    let mut ds = Dispatches::new();
    ds.add(KernelId::sparse_attn_kv_part, geom, &args, "sparse_attn_kv_part")?;
    let geom = Geom { grid: [abi::sparse_attn_kv::HEADS as u32, n_tok, 1], block: abi::sparse_attn_kv_fold::BLOCK,
                      lds: abi::sparse_attn_kv_fold::LDS_BYTES };
    let [s_head, s_row] = strides;
    let args = k::sparse_attn_kv_fold::Args { part: In(part), gate: In(gate), out: Out(out), pieces, s_head, s_row };
    ds.add(KernelId::sparse_attn_kv_fold, geom, &args, "sparse_attn_kv_fold")?;
    Ok(ds)
}

/// The masked softmax (see `abi::softmax_rows`): `rows` rows of `ncols`, row r with mask row r / per_mask.
#[allow(clippy::too_many_arguments)]
pub fn softmax_rows(x: *const f32, mask: *const f32, y: *mut f32, rows: u32, ncols: u32, per_mask: u32,
                    mask_stride: u32, scale: f32) -> Result<Dispatch, String> {
    use abi::softmax_rows::{BLOCK, LDS_BYTES, MAX_COLS};
    if rows == 0 || ncols == 0 || ncols > MAX_COLS || per_mask == 0 || mask_stride < ncols {
        return Err(format!("softmax_rows: {rows} rows of {ncols} (at most {MAX_COLS}), {per_mask} a mask row {mask_stride} apart"));
    }
    let geom = Geom { grid: [rows, 1, 1], block: BLOCK, lds: LDS_BYTES };
    let args = k::softmax_rows::Args { x: In(x), mask: In(mask), y: Out(y), ncols, per_mask, mask_stride, scale };
    Dispatch::new(KernelId::softmax_rows, geom, &args, "softmax_rows")
}

/// A copy in another order (see `abi::permute3`): y [n0, n1, n2] from x at strides (floats).
pub fn permute3(x: *const f32, y: *mut f32, n: [u32; 3], s: [u32; 3]) -> Result<Dispatch, String> {
    use abi::permute3::{BLOCK, LDS_BYTES};
    if n.contains(&0) { return Err(format!("permute3: shape {n:?}")); }
    let [s0, s1, s2] = s;
    let geom = Geom { grid: [n[0].div_ceil(BLOCK), n[1], n[2]], block: BLOCK, lds: LDS_BYTES };
    let args = k::permute3::Args { x: In(x), y: Out(y), n0: n[0], n1: n[1], s0, s1, s2 };
    Dispatch::new(KernelId::permute3, geom, &args, "permute3")
}

/// ggml's cpy between f32 and f16 tensors at any strides (see `abi::copy`): x's elements in x's shape to y's in
/// y's (the same count); shapes and strides in elements.
#[allow(clippy::too_many_arguments)]
pub fn copy(x: *const c_void, xh: bool, nx: [u32; 4], sx: [u32; 4], y: *mut c_void, yh: bool, ny: [u32; 4],
            sy: [u32; 4]) -> Result<Dispatch, String> {
    use abi::copy::{BLOCK, LDS_BYTES};
    let n = count("copy", &nx)?;
    if n == 0 || n != count("copy", &ny)? { return Err(format!("copy: {nx:?} into {ny:?}")); }
    let id = [KernelId::copy_ff, KernelId::copy_fh, KernelId::copy_hf, KernelId::copy_hh]
        [xh as usize * 2 + yh as usize];
    let geom = Geom { grid: [n.div_ceil(BLOCK), 1, 1], block: BLOCK, lds: LDS_BYTES };
    let ([nx0, nx1, nx2, nx3], [sx0, sx1, sx2, sx3], [ny0, ny1, ny2, ny3], [sy0, sy1, sy2, sy3]) = (nx, sx, ny, sy);
    let args = k::copy::Args { x: In(x.cast()), y: Out(y.cast()), nx0, nx1, nx2, nx3, sx0, sx1, sx2, sx3, ny0, ny1, ny2,
                               ny3, sy0, sy1, sy2, sy3 };
    Dispatch::new(id, geom, &args, "copy")
}

/// ggml's set_rows (see `abi::copy`): f32 rows x [n0, n1, n2, n3] (rows contiguous, strides sx for dims 1-3) into y
/// (f32 or f16, row strides sy for dims 1-3) at rows idx (i32 or i64, [ni0 = n1, ni1, ni2] at strides si).
#[allow(clippy::too_many_arguments)]
pub fn set_rows(x: *const f32, idx: *const c_void, i64: bool, y: *mut c_void, yh: bool, n: [u32; 4], sx: [u32; 3],
                ni: [u32; 2], si: [u32; 3], sy: [u32; 3]) -> Result<Dispatch, String> {
    use abi::copy::{BLOCK, LDS_BYTES};
    let total = count("set_rows", &n)?;
    if total == 0 || ni.contains(&0) { return Err(format!("set_rows: {n:?} rows, index broadcast {ni:?}")); }
    let id = [KernelId::set_rows_f_i32, KernelId::set_rows_f_i64, KernelId::set_rows_h_i32, KernelId::set_rows_h_i64]
        [yh as usize * 2 + i64 as usize];
    let geom = Geom { grid: [total.div_ceil(BLOCK), 1, 1], block: BLOCK, lds: LDS_BYTES };
    // the list's names are the kernel's: x's strides of dims 1-3, the index's broadcast over y's dims 2 and 3
    let ([n0, n1, n2, n3], [sx1, sx2, sx3], [ni1, ni2], [si0, si1, si2], [sy1, sy2, sy3]) = (n, sx, ni, si, sy);
    let args = k::set_rows::Args { x: In(x), idx: In(idx.cast()), y: Out(y.cast()), n0, n1, n2, n3, sx1, sx2, sx3, ni1,
                                   ni2, si0, si1, si2, sy1, sy2, sy3 };
    Dispatch::new(id, geom, &args, "set_rows")
}

/// ggml's scale, y = fma(s, x, b) over n contiguous floats.
pub fn scale(x: *const f32, y: *mut f32, s: f32, b: f32, n: u32) -> Result<Dispatch, String> {
    use abi::copy::{BLOCK, LDS_BYTES};
    if n == 0 { return Err("scale: nothing to scale".into()); }
    let geom = Geom { grid: [n.div_ceil(BLOCK), 1, 1], block: BLOCK, lds: LDS_BYTES };
    Dispatch::new(KernelId::scale, geom, &k::scale::Args { x: In(x), y: Out(y), s, b, n }, "scale")
}

/// ggml's block size for `mul_mat_vec_f` (mmvf.cu `launch_mul_mat_vec_f_cuda`, RDNA): the first of 64..=256 by 32 with
/// the fewest iterations over the row's pairs, 32 if none has fewer than 32 does.
pub fn mmv_block(k: u32) -> u32 {
    let iters = |b: u32| k.div_ceil(2 * b);
    let (mut best, mut fewest) = (32, iters(32));
    for b in (64..=abi::mmv::MAX_BLOCK).step_by(32) {
        if iters(b) < fewest { (best, fewest) = (b, iters(b)); }
    }
    best
}

/// ggml's `mul_mat_vec_f` for a small weight's decode product (see `abi::mmv`), f16 or f32 x. `strides` =
/// [row, column of y, column of dst, channel of x, channel of y, channel of dst], each in its operand's elements.
#[allow(clippy::too_many_arguments)]
pub fn mmv(f16: bool, x: *const c_void, y: *const f32, dst: *mut f32, k: u32, rows: u32, ncols: u32, channels: u32,
           strides: [u32; 6]) -> Result<Dispatch, String> {
    use abi::mmv::{LDS_BYTES, MAX_COLS};
    if k % 2 != 0 || ncols == 0 || ncols > MAX_COLS || rows == 0 || channels == 0 { return Err(format!("mmv: k {k}, {rows} rows, {ncols} columns")); }
    let [stride_row, stride_col_y, stride_col_dst, stride_ch_x, stride_ch_y, stride_ch_dst] = strides;
    let geom = Geom { grid: [rows, channels, 1], block: mmv_block(k), lds: LDS_BYTES };
    let (y, dst) = (In(y), Out(dst));
    // an f16 weight is its own entry
    if f16 {
        let args = k::mmv_f16::Args { x: In(x.cast()), y, dst, k, ncols, stride_row, stride_col_y, stride_col_dst,
                                      stride_ch_x, stride_ch_y, stride_ch_dst };
        Dispatch::new(KernelId::mmv_f16, geom, &args, "mmv")
    } else {
        let args = k::mmv_f32::Args { x: In(x.cast()), y, dst, k, ncols, stride_row, stride_col_y, stride_col_dst,
                                      stride_ch_x, stride_ch_y, stride_ch_dst };
        Dispatch::new(KernelId::mmv_f32, geom, &args, "mmv")
    }
}

/// `permute3` into f16 (see `abi::permute3_h`), y [n0, n1, n2] contiguous.
pub fn permute3_h(x: *const f32, y: *mut u16, n: [u32; 3], s: [u32; 3]) -> Result<Dispatch, String> {
    use abi::permute3_h::{BLOCK, LDS_BYTES};
    if n.contains(&0) { return Err(format!("permute3_h: shape {n:?}")); }
    let [s0, s1, s2] = s;
    let geom = Geom { grid: [n[0].div_ceil(BLOCK), n[1], n[2]], block: BLOCK, lds: LDS_BYTES };
    let args = k::permute3_h::Args { x: In(x), y: Out(y.cast()), n0: n[0], n1: n[1], s0, s1, s2 };
    Dispatch::new(KernelId::permute3_h, geom, &args, "permute3_h")
}

/// n f16 into f32 (see `abi::permute3_h::NAME_WIDEN`).
pub fn widen_h(x: *const u16, y: *mut f32, n: u32) -> Result<Dispatch, String> {
    use abi::permute3_h::{BLOCK, LDS_BYTES};
    if n == 0 { return Err("widen_h: nothing to widen".into()); }
    let geom = Geom { grid: [n.div_ceil(BLOCK), 1, 1], block: BLOCK, lds: LDS_BYTES };
    Dispatch::new(KernelId::widen_h, geom, &k::widen_h::Args { x: In(x.cast()), y: Out(y), n }, "widen_h")
}

/// A transpose per batch (see `abi::transpose`): x [a, b, batch] contiguous into y [b, a, batch].
pub fn transpose(x: *const f32, y: *mut f32, a: u32, b: u32, batch: u32) -> Result<Dispatch, String> {
    use abi::transpose::{BLOCK, LDS_BYTES, TILE};
    if a == 0 || b == 0 || batch == 0 { return Err(format!("transpose: [{a}, {b}, {batch}]")); }
    let geom = Geom { grid: [b.div_ceil(TILE), a.div_ceil(TILE), batch], block: BLOCK, lds: LDS_BYTES };
    Dispatch::new(KernelId::transpose, geom, &k::transpose::Args { x: In(x), y: Out(y), a, b }, "transpose")
}

/// MoE's router (see `abi::moe_router`): `rows` tokens' logits `[EXPERTS]` into their n_used experts (`ids`) or
/// weights, written as 32-bit words.
#[allow(clippy::too_many_arguments)]
pub fn moe_router(logits: *const f32, bias: *const f32, out: *mut u32, rows: u32, n_used: u32, clamp: f32, scale: f32,
                  ids: bool) -> Result<Dispatch, String> {
    use abi::moe_router::{BLOCK, LDS_BYTES};
    if rows == 0 || n_used == 0 || n_used > 32 { return Err(format!("moe_router: {rows} rows, {n_used} experts used (1 to 32)")); }
    let id = if ids { KernelId::moe_router_ids } else { KernelId::moe_router_w };
    let geom = Geom { grid: [rows, 1, 1], block: BLOCK, lds: LDS_BYTES };
    let args = k::moe_router::Args { logits: In(logits), bias: In(bias), out: Out(out), n_used, clamp, scale };
    Dispatch::new(id, geom, &args, "moe_router")
}

/// MoE's combine (see `abi::moe_combine`): y [n_embd, rows] from d [n_embd, n_used, rows], w [n_used, rows] and s
/// [n_embd, rows] (null: no shared expert).
pub fn moe_combine(d: *const f32, w: *const f32, s: *const f32, y: *mut f32, n_embd: u32, n_used: u32, rows: u32)
                   -> Result<Dispatch, String> {
    use abi::moe_combine::{grid, BLOCK, LDS_BYTES};
    let n = count("moe_combine", &[n_embd, rows])?;
    if n == 0 || n_used == 0 { return Err(format!("moe_combine: {rows} rows of {n_embd}, {n_used} experts")); }
    let geom = Geom { grid: [grid(n), 1, 1], block: BLOCK, lds: LDS_BYTES };
    let args = k::moe_combine::Args { d: In(d), w: In(w), s: Maybe(s), y: Out(y), n_embd, n_used, n };
    Dispatch::new(KernelId::moe_combine, geom, &args, "moe_combine")
}

/// Qwen4's choice of experts (see `abi::softmax_router`): of each of `rows` tokens' logits, `row` floats apart, the
/// n_used largest, their ids and their weights, both [n_used, rows].
pub fn softmax_router(logits: *const f32, ids: *mut i32, w: *mut f32, rows: u32, row: u32, n_used: u32)
                      -> Result<Dispatch, String> {
    use abi::softmax_router::{BLOCK, LDS_BYTES, MAX_USED};
    if rows == 0 || n_used == 0 || n_used > MAX_USED {
        return Err(format!("softmax_router: {rows} rows, {n_used} experts used (1 to {MAX_USED})"));
    }
    let geom = Geom { grid: [rows, 1, 1], block: BLOCK, lds: LDS_BYTES };
    let args = k::softmax_router::Args { logits: In(logits), ids: Out(ids), w: Out(w), row, n_used };
    Dispatch::new(KernelId::softmax_router, geom, &args, "softmax_router")
}

/// The combine with a gate on the shared expert (see `abi::moe_combine_gated`): y [n_embd, rows] from d [n_embd,
/// n_used, rows], w [n_used, rows], s [n_embd, rows] and a gate for each row, `row` floats apart.
#[allow(clippy::too_many_arguments)]
pub fn moe_combine_gated(d: *const f32, w: *const f32, s: *const f32, gate: *const f32, y: *mut f32, n_embd: u32,
                         n_used: u32, rows: u32, row: u32) -> Result<Dispatch, String> {
    use abi::moe_combine_gated::{grid, BLOCK, LDS_BYTES};
    let n = count("moe_combine_gated", &[n_embd, rows])?;
    if n == 0 || n_used == 0 { return Err(format!("moe_combine_gated: {rows} rows of {n_embd}, {n_used} experts")); }
    let geom = Geom { grid: [grid(n), 1, 1], block: BLOCK, lds: LDS_BYTES };
    let args = k::moe_combine_gated::Args { d: In(d), w: In(w), s: In(s), gate: In(gate), y: Out(y), n_embd, n_used, n,
                                            row };
    Dispatch::new(KernelId::moe_combine_gated, geom, &args, "moe_combine_gated")
}

/// swiglu_clamp (see `abi::swiglu`): `y[n]` from `g[n]` and `u[n]`, f16 (all three) or f32.
pub fn swiglu(g: *const c_void, u: *const c_void, y: *mut c_void, n: u32, limit: f32, f16: bool)
              -> Result<Dispatch, String> {
    use abi::swiglu::{grid, BLOCK, LDS_BYTES};
    if n == 0 { return Err("swiglu: no elements".into()); }
    let geom = Geom { grid: [grid(n), 1, 1], block: BLOCK, lds: LDS_BYTES };
    // f16 and f32 are two entries
    if f16 {
        let args = k::swiglu_f16::Args { g: In(g.cast()), u: In(u.cast()), y: Out(y.cast()), n, limit };
        Dispatch::new(KernelId::swiglu_f16, geom, &args, "swiglu")
    } else {
        let args = k::swiglu_f32::Args { g: In(g.cast()), u: In(u.cast()), y: Out(y.cast()), n, limit };
        Dispatch::new(KernelId::swiglu_f32, geom, &args, "swiglu")
    }
}

/// The dense EXL3 linears' Hadamards (see `abi::exl3_rot`): y `[rows][d]` = H(x ⊙ pre)/√128 ⊙ post, a null scale
/// meaning none; with `y16` non-null the output goes there in fp16 instead.
pub fn exl3_rot(x: *const f32, pre: *const f32, post: *const f32, y: *mut f32, y16: *mut u16, d: u32, rows: u32)
                -> Result<Dispatch, String> {
    use abi::exl3_rot::{BLOCK, CHUNK, LDS_BYTES};
    if d == 0 || d % 128 != 0 || rows == 0 { return Err(format!("exl3_rot: {rows} rows of {d}")); }
    let geom = Geom { grid: [d.div_ceil(CHUNK), rows, 1], block: BLOCK, lds: LDS_BYTES };
    // a null scale is none, and one of y and y16 is null
    let args = k::exl3_rot::Args { x: In(x), pre: Maybe(pre), post: Maybe(post), y: MaybeOut(y),
                                   y16: MaybeOut(y16.cast()), d };
    Dispatch::new(KernelId::exl3_rot, geom, &args, "exl3_rot")
}
