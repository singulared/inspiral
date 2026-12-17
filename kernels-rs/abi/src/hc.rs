//! The mHC kernels (list.rs's mHC family): an mHC site's mix, whole or in decode's two passes, and its post.

/// `hc_mix(x, fn, scale, base, dst, nt, d, rms_eps, eps, iters)`: an mHC site's input side. x `[nt][HC][d]` f32
/// (the streams), fn `[MIX][HC·d]` f16, scale `[3]`, base `[MIX]`; dst `[nt][d + HC + HC·HC]` f32, ggml's packed row
/// `[collapsed | post | comb]`. Launched as ceil(nt / TOKENS) blocks of BLOCK with LDS_BYTES; HC·d a multiple of
/// 16·(BLOCK / 32).
pub mod hc_mix {
    pub const NAME: &[u8] = b"hc_mix\0";
    pub const BLOCK: u32 = 256;
    pub const TOKENS: u32 = 32;
    pub const HC: u32 = 4;
    pub const MIX: u32 = (2 + HC) * HC;
    /// the waves' partial products `[8][TOKENS][32]` and sums of squares, then per token the mix, pre and comb
    pub const LDS_BYTES: u32 = (8 * TOKENS * 32 + 8 * TOKENS + TOKENS * MIX + TOKENS * HC + TOKENS * HC * HC) * 4;
    /// The decode variant, for nt ≤ DEC_ROWS (one block above would hold one CU for the whole fn): `hc_mix_part(x, fn,
    /// part, nt, d)` as SLICES blocks of BLOCK with LDS_PART, block s the inputs (HC·d / SLICES)·s.. of every token, its
    /// partial mix and sum of squares into part `[SLICES][nt][MIX + 1]` (HC·d a multiple of SLICES·16·(BLOCK / 32));
    /// then `hc_mix_fin(x, part, scale, base, dst, nt, d, rms_eps, eps, iters)` as nt blocks of BLOCK with LDS_FIN, the
    /// slices summed in order and finished as `hc_mix` does.
    pub const NAME_PART: &[u8] = b"hc_mix_part\0";
    pub const NAME_FIN: &[u8] = b"hc_mix_fin\0";
    pub const DEC_ROWS: u32 = 8;
    pub const SLICES: u32 = 64;
    pub const LDS_PART: u32 = (8 * 16 * 32 + 8 * 16) * 4;
    pub const LDS_FIN: u32 = ((MIX + 1) + MIX + BLOCK / 16 * HC + BLOCK / 16 * HC * HC) * 4;
}

/// `hc_post_f32` / `hc_post_f16(x, sx1, res, sr1, sr2, post, sp0, sp1, comb, sc0, sc1, sc2, y, d, hc, n)`: ggml's mHC
/// post bit for bit: y [d, hc, rows] = x · post + Σ_r res_r · comb_r per stream (strides in floats; x's and res's rows
/// contiguous). `_f16` reads x in f16, a dense GEMM's output before ggml's cast. n = d · hc · rows, one element per
/// thread.
pub mod hc_post {
    pub const NAMES: [&[u8]; 2] = [b"hc_post_f32\0", b"hc_post_f16\0"];
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 0;
    pub const fn grid(n: u32) -> u32 { n.div_ceil(BLOCK) }
}
