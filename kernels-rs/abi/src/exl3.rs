// Follows the EXL3 kernels of ExLlamaV3 and Kyojin (MIT); see kernels-rs/ORIGINS.md and kernels-rs/licenses/.
//! The EXL3 kernels (list.rs's EXL3 family): the dequant for the reference arm, the decode GEMVs, the dense linears'
//! Hadamards and their folded weights, and the experts' grouped GEMM.

/// `exl3_dequant_t(trellis, w, kts, nts, k)`: the dequant transposed, for the reference arm's `mul_mat` — w is ggml
/// [16·kts, 16·nts, n] (the input dimension fastest) for n stacked trellises, K in 2..=5; launched as (kts/TILES, nts, n)
/// blocks of BLOCK, TILES dividing kts. A block writes TILES tiles of one tile column, as 16 runs of 16·TILES halves.
pub mod exl3_dequant_t {
    pub const NAME: &[u8] = b"exl3_dequant_t\0";
    pub const BLOCK: u32 = 256;
    pub const TILES: u32 = 32;
    pub const LDS_BYTES: u32 = 0;
}

/// `exl3_linear_r{1,2,3,4}(x, trellis, suh, svh, y, part, counters, kts, nts, k, rows)`: the decode GEMV for `rows`
/// (1..=8) rows in chunks of R, y = H(H(x ⊙ suh)/√128 · W_hat)/√128 ⊙ svh. x f32 `[rows][16·kts]`, y f32
/// `[rows][16·nts]`, trellis [kts, nts, 16K] with K in 2..=5, suh/svh f32. Launched as (ceil(nts/COLS)·chunks, ksplit)
/// blocks of BLOCK with `lds_bytes(kts/ksplit, R)`, chunks = ceil(rows/R) and block x = column group · chunks + chunk;
/// ksplit divides kts into whole 128-blocks (kts/ksplit a multiple of 8) and nts is a multiple of 8. `part` holds
/// ceil(nts/COLS)·chunks·ksplit·R·COLS·16 floats; `counters` one u32 per column group and chunk, zero before the first
/// launch, and every launch leaves them zero (the last block of a group resets its counter).
///
/// `exl3_linear8_r{1,2,3,4}` are the same at K = 8, with this geometry and the same arguments but `k`. They are kernels
/// of their own because a kernel's registers are fixed for all its rates, and K = 8 needs more of them.
///
/// `exl3_linear_r*` do not check `k`: any value but 2, 3 and 4 runs as 5. So a launcher must refuse a `k` that is not
/// in 2..=5.
pub mod exl3_linear {
    pub const NAMES: [&[u8]; 4] = [b"exl3_linear_r1\0", b"exl3_linear_r2\0", b"exl3_linear_r3\0", b"exl3_linear_r4\0"];
    pub const WAVES: u32 = 4;
    pub const BLOCK: u32 = 32 * WAVES;
    /// tile columns per block: a lane each
    pub const COLS: u32 = 32;
    /// the f32 work area: the prologue's activations, the waves' sums, the epilogue's outputs, and a flag word
    pub const fn work_floats(per: u32, r: u32) -> u32 {
        let a = per * 16 * r;
        let b = WAVES * r * 16 * 32;
        let c = r * COLS * 16;
        let m = if a > b { a } else { b };
        (if m > c { m } else { c }) + 1
    }
    pub const fn lds_bytes(per: u32, r: u32) -> u32 { (work_floats(per, r) * 4 + per * 16 * r * 2 + 15) / 16 * 16 }
}

/// `exl3_linear_ids(x, trellis, suh, svh, y, part, counters, ids, kts, nts, k, x_div)`: the expert GEMV — for every
/// slot z of a launch (blockIdx.z), `exl3_linear` at one row through expert `ids[z]` of a stack: trellis
/// `[E][kts, nts, 16K]`, suh f32 `[E][16·kts]`, svh f32 `[E][16·nts]`. x f32 is `[slots / x_div][16·kts]` (x_div = the
/// slots per token when the experts share their token's input), y f32 `[slots][16·nts]`. Launched as (ceil(nts/COLS),
/// ksplit, slots) blocks with `exl3_linear::lds_bytes(kts/ksplit, 1)`; `part` holds slots·ceil(nts/COLS)·ksplit·COLS·16
/// floats, `counters` slots·ceil(nts/COLS) u32, zero before and after. The rule for `k` is that of `exl3_linear_r*`:
/// 2..=5, which the launcher must check. There is no such kernel at K = 8.
pub mod exl3_linear_ids {
    pub const NAME: &[u8] = b"exl3_linear_ids\0";
}

/// `exl3_share(ids, table, slots)`: the slots of a launch by their experts, for `exl3_linear_shared`. `ids` i32
/// `[slots]`, 1 to MAX_SLOTS of them, has each slot's expert, 0 or more. `table` i32 `[slots][PLACE]` gets a place for
/// every PER slots that name an expert, and for the rest of them: `[expert, n, slot 0 .. slot n − 1, −1 ..]`, n from 1
/// to PER. The places stand in the order of their first slots, and the slots of an expert in theirs; each slot is in
/// one place. The places that are left are `[−1, 0, −1 ..]`. Launched as one block of BLOCK with LDS_BYTES.
pub mod exl3_share {
    pub const NAME: &[u8] = b"exl3_share\0";
    pub const BLOCK: u32 = 64;
    pub const MAX_SLOTS: u32 = 256;
    /// the most slots of a place: with 4, launches whose rows share few experts took longer than by `exl3_linear_ids`
    pub const PER: u32 = 2;
    /// the ints of a place
    pub const PLACE: u32 = 2 + PER;
    /// three numbers for each slot
    pub const LDS_BYTES: u32 = MAX_SLOTS * 3 * 4;
}

/// `exl3_linear_shared(x, trellis, suh, svh, y, part, counters, table, kts, nts, k, x_div)`: `exl3_linear_ids` with the
/// weights of an expert decoded once for the slots of a place of `table`, which is `exl3_share`'s, in place of `ids`.
/// All other arguments are `exl3_linear_ids`', of the same sizes, and so is y, bit for bit: a slot's sums are the same
/// products in the same order. Launched as (ceil(nts/COLS), ksplit, slots) blocks, one for each place of the table, of
/// which those without an expert return at once, with `lds_bytes(kts/ksplit)`.
pub mod exl3_linear_shared {
    use super::{exl3_linear, exl3_share::PER};
    pub const NAME: &[u8] = b"exl3_linear_shared\0";
    /// At least what `exl3_linear_ids` takes, though up to 85 tile rows need less: the LDS of a block decides how many
    /// of them run at once, and with the 8 KiB that 64 tile rows need some launches took 7 % longer on gfx1151.
    /// The need: a slot's activations in f32, then those of all PER in fp16; after the product the same bytes hold the
    /// waves' sums of one slot and then its outputs, which `exl3_linear_ids`' has room for.
    pub const fn lds_bytes(per: u32) -> u32 {
        let (need, ids) = (per * 16 * 4 + PER * per * 16 * 2, exl3_linear::lds_bytes(per, 1));
        if need > ids { need } else { ids }
    }
}

/// `exl3_rot(x, pre, post, y, y16, d)`: the dense EXL3 linears' Hadamards at prefill, one pass each side:
/// y `[rows][d]` = H(x ⊙ pre)/√128 ⊙ post, H per 128-block of a row, `pre`/`post` f32 `[d]` or null (no scale); y16
/// non-null takes the output in fp16 instead of y. d a multiple of 128. Launched as (ceil(d / CHUNK), rows) blocks of
/// BLOCK with LDS_BYTES.
pub mod exl3_rot {
    pub const NAME: &[u8] = b"exl3_rot\0";
    pub const BLOCK: u32 = 256;
    pub const CHUNK: u32 = 2048;
    pub const LDS_BYTES: u32 = CHUNK * 4;
}

/// `exl3_fold(trellis, suh, svh, w, kts, nts, k)`: a dense EXL3 linear's weight in its original basis, the rotations
/// folded in: w = diag(suh) · H Ŵ H · diag(svh) / 128 (H per 128-block, both sides), fp16 in ggml's [16·kts, 16·nts]
/// (the input fastest), so the GEMM takes x as it is. The kernel is `exl3_fold2` (the first fold kernel was removed),
/// after Kyojin's reconstruct_had: the block in fp16 in LDS, the Hadamards in registers and lane exchanges. Launched
/// inputs first, as (kts / 8, nts / 8) blocks of BLOCK, one per 128 × 128 block of the weight, with LDS_BYTES. K is in
/// 2..=5 here, and the launcher must check it: any value but 2, 3 and 4 runs as 5. `exl3_fold8(trellis, suh, svh, w,
/// kts, nts)` is the same at K = 8.
pub mod exl3_fold {
    pub const NAME: &[u8] = b"exl3_fold2\0";
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 128 * 128 * 2;
}

/// `exl3_fold2t(trellis, suh, svh, w, kts, nts, k)`: `exl3_fold`'s weight stored transposed, w `[in][out]` fp16 with
/// the outputs contiguous (an NN GEMM's layout), the same values bit for bit. Launched outputs first, as
/// (nts / 8, kts / 8) blocks of BLOCK with LDS_BYTES. The rule for `k` is
/// that of `exl3_fold`. `exl3_fold8t` is the same at K = 8, without `k`.
pub mod exl3_fold_t {
    pub const NAME: &[u8] = b"exl3_fold2t\0";
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 128 * 128 * 2;
}

/// The grouped expert GEMM for prefill, in three launches over one `meta` scratch (i32), with the experts'
/// Hadamards and scales inside:
/// `exl3_moe_route(ids, slots, experts, meta)`, one block of ROUTE_BLOCK: the slots (ids I32 `[slots]`, each an expert
/// below `experts` <= MAX_EXPERTS) grouped by expert -- meta = offsets `[experts + 1]` | order `[slots]` (slot indices,
/// expert by expert; the order inside an expert is free: a row's result depends on that row alone) | ntiles `[1]` |
/// tiles `[max_tiles]` (expert << 16 | row tile of MT);
/// `exl3_moe_gather(x, ids, meta, suh, a, experts, inf, x_div)`: a `[slots][inf]` fp16 in that order, row i =
/// H(`x[order[i] / x_div]` ⊙ `suh[ids[order[i]]]`)/√128 (H per 128-block; x f32 `[slots / x_div][inf]`, suh f32
/// `[experts][inf]`, inf <= MAX_INF), one block of GATHER_BLOCK with GATHER_LDS_BYTES a row;
/// `exl3_moe_gemm(a, trellis, meta, svh, y, slots, experts, kts, nts, k)`: y `[slots][16·nts]` f32 =
/// H(a · `W_hat[ids[slot]]`)/√128 ⊙ `svh[ids[slot]]`, the trellis stack `[experts][kts][nts][16K]` decoded inside the
/// GEMM (into LDS, in v_wmma B-fragment order) and multiplied in f16 with f32 sums, the output Hadamard over each
/// block's 128 columns in its epilogue. Launched as (nts / 8, max_tiles) blocks of BLOCK with LDS_BYTES; blocks past
/// ntiles return. kts is a multiple of KS. K is in 2..=5, which the launcher must check: any value but 2, 3 and 4 runs
/// as 5. Together: y = W x for every slot through its own expert, as the graph
/// builder's reference arm for mm_id.
pub mod exl3_moe_gemm {
    pub const NAME_ROUTE: &[u8] = b"exl3_moe_route\0";
    pub const NAME: &[u8] = b"exl3_moe_gemm\0";
    pub const NAME_GATHER: &[u8] = b"exl3_moe_gather\0";
    pub const GATHER_BLOCK: u32 = 256;
    pub const MAX_INF: u32 = 4096;
    pub const GATHER_LDS_BYTES: u32 = MAX_INF * 4;
    pub const ROUTE_BLOCK: u32 = 1024;
    pub const MAX_EXPERTS: u32 = 1024;
    /// rows (slots of one expert) per tile, output columns per block (one Hadamard block), threads per block (8 waves: 2
    /// row halves × 4 column quarters, 32 × 32 each), 16-input tile rows per main-loop step
    pub const MT: u32 = 64;
    pub const NT: u32 = 128;
    pub const BLOCK: u32 = 256;
    pub const KS: u32 = 4;
    /// fp16 rows in LDS: a step's 16·KS inputs plus 16 of padding (a row a multiple of 32 bytes: the fragments load as
    /// 32-byte vectors)
    pub const ROW: u32 = 16 * KS + 16;
    pub const fn max_tiles(slots: u32, experts: u32) -> u32 { slots.div_ceil(MT) + experts }
    pub const fn meta_ints(slots: u32, experts: u32) -> u32 { experts + 1 + slots + 1 + max_tiles(slots, experts) }
    /// the main loop's A (MT rows) and B (NT columns) in fp16, or the epilogue's MT × NT f32 product
    pub const LDS_BYTES: u32 = if (MT + NT) * ROW * 2 > MT * NT * 4 { (MT + NT) * ROW * 2 } else { MT * NT * 4 };
    pub const ROUTE_LDS_BYTES: u32 = 2 * MAX_EXPERTS * 4;
    /// A second GEMM (`NAME2`, after Kyojin's mpw2; the experts' K 2 and 3): tiles of MT2 rows (an expert below 129
    /// rows in one tile, its weights decoded once), NT2 columns a block (wave w the 32 of tile columns 2w, 2w + 1: an A
    /// fragment feeds two WMMAs), KS2 16-input tile rows a step. LDS unpadded: A double-buffered [2][MT2][16·KS2] fp16
    /// and each wave's B `[2·KS2 tiles][256]` fp16, then the epilogue's 32 × NT2 f32 a pass.
    pub const NAME2: &[u8] = b"exl3_moe_gemm2\0";
    /// `exl3_moe_act(gu, ids, meta, suh, a, experts, inter, slots, limit)`: a block of GATHER_BLOCK a row (in
    /// expert order) with GATHER_LDS_BYTES: gate and up rows of `gu` through the clamped SwiGLU and down's input transform
    /// into the down GEMM's fp16 A.
    pub const NAME_ACT: &[u8] = b"exl3_moe_act\0";
    pub const MT2: u32 = 128;
    pub const NT2: u32 = 256;
    pub const KS2: u32 = 2;
    pub const LDS_BYTES2: u32 = (2 * MT2 * 16 * KS2 + 8 * 2 * KS2 * 256) * 2;
}
