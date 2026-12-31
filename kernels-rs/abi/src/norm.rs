//! The norms (list.rs's norms family): rms_norm, gated and paired too, layer_norm, and l2_norm in its two forms.

/// `rms_norm_256` / `rms_norm_1024(x, w, y, ncols, stride, eps)`: ggml's rms_norm fused with its weight, bit for bit:
/// y `[rows][ncols]` (contiguous) = `x[row · stride ..]` · rsqrt(mean square + eps) ⊙ w. One block per row, of ggml's
/// size (`block(ncols)`), with LDS_BYTES for the wave sums. `rms_norm_gate_*(x, w, g, y, ...)`: the same ⊙ sigmoid(g),
/// g `[rows][ncols]` contiguous (KDA's output gate, ggml's fused sigmoid·mul).
pub mod rms_norm {
    pub const NAMES: [&[u8]; 2] = [b"rms_norm_256\0", b"rms_norm_1024\0"];
    pub const GATE_NAMES: [&[u8]; 2] = [b"rms_norm_gate_256\0", b"rms_norm_gate_1024\0"];
    /// `rms_norm_pair_*(x0, w0, x1, w1, y, ncols, s0, s1, eps)`, grid (rows, 2): row r of y [2 · ncols] holds
    /// rms_norm(`x0[r]`)·w0 then rms_norm(`x1[r]`)·w1 (NextN's two norms and their concat).
    pub const PAIR_NAMES: [&[u8]; 2] = [b"rms_norm_pair_256\0", b"rms_norm_pair_1024\0"];
    pub const LDS_BYTES: u32 = 32 * 4;
    pub const fn block(ncols: u32) -> u32 { if ncols < 1024 { 256 } else { 1024 } }
}

/// `layer_norm(x, w, b, y, ncols, nrows, nchannels, s_row, s_channel, s_sample, eps)`: ggml's norm (`norm_f32<32>`,
/// fewer than 1024 columns) then its mul by w and add of b, bit for bit: y = ((x − mean) · rsqrt(var + eps)) · w + b
/// per row, each step rounded as ggml's three kernels round it. The grid and strides as `l2_norm`'s.
pub mod layer_norm {
    pub const NAME: &[u8] = b"layer_norm\0";
    pub const BLOCK: u32 = 32;
    pub const LDS_BYTES: u32 = 0;
    pub const MAX_COLS: u32 = 1023;
}

/// `l2_norm(x, y, ncols, nrows, nchannels, s_row, s_channel, s_sample, eps)`: ggml's l2_norm bit for bit below 1024
/// columns: y = x · rsqrt(max(Σx², eps²)) per row, launched as ggml's grid (rows, channels, samples) of one wave each,
/// x's three strides in floats, y contiguous.
/// `l2_norm_add_eps`, with the same arguments and launch: y = x · rsqrt(Σx² + eps), the norm of Gated DeltaNet's
/// queries and keys, not held bit for bit to another kernel. In both forms a stride of 0 writes the same row again: a
/// key head for each of its value heads.
pub mod l2_norm {
    pub const NAME: &[u8] = b"l2_norm\0";
    pub const NAME_ADD_EPS: &[u8] = b"l2_norm_add_eps\0";
    pub const BLOCK: u32 = 32;
    pub const LDS_BYTES: u32 = 0;
    pub const MAX_COLS: u32 = 1023;
}
