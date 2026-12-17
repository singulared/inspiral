//! The elementwise kernels, copies and gathers: list.rs's family of that name, which also holds mmv, a small weight's
//! decode product.

/// `kda_gate(x, dt_bias, a, y, n, d_inner, head_dim, lower, b, b_stride, n_head, nb)`: KDA's two gates as one kernel,
/// ggml's ops bit for bit. y[0..n] is the decay gate, ggml's add, mul, scale(−1), sigmoid and
/// scale(lower): `y[i]` = lower · sigmoid(−(−(`x[i]` + `dt_bias[c]`) · `a[c / head_dim]`)), c = i mod d_inner, x
/// contiguous; y[n..n + nb] is beta, sigmoid(b[r · b_stride + h]) for the nb = rows · n_head entries in row order (b a
/// strided view, so no copy). One element per thread, over n + nb.
pub mod kda_gate {
    pub const NAME: &[u8] = b"kda_gate\0";
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 0;
    pub const fn grid(n: u32) -> u32 { n.div_ceil(BLOCK) }
}

/// `embed_q8(table, row_bytes, ids, y, d, copies)`: ggml's get_rows on a Q8_0 table then its repeat into `copies`
/// streams, bit for bit: y [d, copies, rows] f32. Grid (ceil(d / BLOCK), rows).
pub mod embed_q8 {
    pub const NAME: &[u8] = b"embed_q8\0";
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 0;
}

/// `hc_mean(x, y, d, hc, n, inv)`: the mean over the mHC streams that ends the model, ggml's add chain over the
/// stream views then its scale by `inv`: y [d, rows] from x [d, hc, rows]; n = d · rows, one element per thread.
pub mod hc_mean {
    pub const NAME: &[u8] = b"hc_mean\0";
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 0;
    pub const fn grid(n: u32) -> u32 { n.div_ceil(BLOCK) }
}

/// `add_f32(a, b, y, n)`: ggml's add of two contiguous f32 tensors of one shape.
pub mod add_f32 {
    pub const NAME: &[u8] = b"add_f32\0";
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 0;
    pub const fn grid(n: u32) -> u32 { n.div_ceil(BLOCK) }
}

/// `gather_rows` / `gather_rows_f16(x, idx, y, d, stride)`: ggml's get_rows into f32: y [d, rows] from x's rows
/// `idx[r]`, `stride` elements apart, f32 or f16 (converted exactly). Grid (ceil(d / BLOCK), rows).
pub mod gather_rows {
    pub const NAME: &[u8] = b"gather_rows\0";
    pub const NAME_F16: &[u8] = b"gather_rows_f16\0";
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 0;
}

/// `softmax_rows(x, mask, y, ncols, per_mask, mask_stride, scale)`: ggml's soft_max_ext (scale, an f32 mask, no ALiBi,
/// no sinks) bit for bit for rows of more than 512 and at most MAX_COLS columns (its block of 1024): a row per block;
/// row r takes mask row r / per_mask. LDS: two sets of 32 wave partials.
pub mod softmax_rows {
    pub const NAME: &[u8] = b"softmax_rows\0";
    pub const BLOCK: u32 = 1024;
    pub const MAX_COLS: u32 = 4096;
    pub const LDS_BYTES: u32 = 2 * 32 * 4;
}

/// `transpose(x, y, a, b)`: x [a, b, batch] contiguous into y [b, a, batch] through TILE x TILE LDS tiles (padded a word a
/// row). Grid (ceil(b / TILE), ceil(a / TILE), batch).
pub mod transpose {
    pub const NAME: &[u8] = b"transpose\0";
    pub const TILE: u32 = 32;
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = TILE * (TILE + 1) * 4;
}

/// `permute3(x, y, n0, n1, s0, s1, s2)`: a copy in another order, y [n0, n1, n2] contiguous from x at strides (floats).
/// Grid (ceil(n0 / BLOCK), n1, n2).
pub mod permute3 {
    pub const NAME: &[u8] = b"permute3\0";
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 0;
}

/// `permute3_h(x, y, n0, n1, s0, s1, s2)`: `permute3` into f16 (round to nearest even, ggml's `convert_nc` for a
/// product's f32 operand), the same grid. `widen_h(x, y, n)`: n f16 into f32, exactly; ceil(n / BLOCK) blocks.
pub mod permute3_h {
    pub const NAME: &[u8] = b"permute3_h\0";
    pub const NAME_WIDEN: &[u8] = b"widen_h\0";
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 0;
}

/// ggml's copies as Rust kernels, bit for bit by construction (each element converted alone; f32 to f16 rounded to
/// nearest even, as cpy.cu and set-rows.cu do):
/// `copy_XY(x, y, nx0..nx3, sx0..sx3, ny0..ny3, sy0..sy3)` (X, Y in f/h: f32 or f16): element i of x in x's shape (dim 0
/// fastest) to element i of y in y's shape, strides in elements, ceil(n / BLOCK) blocks (ggml's cpy, cont and cast);
/// `set_rows_Y_I(x, idx, y, n0..n3, sx1..sx3, ni1, ni2, si0..si2, sy1..sy3)` (Y f/h, I i32/i64): x's element (i0, i1, i2,
/// i3), x's rows contiguous, to row idx[i1, i2 % ni1, i3 % ni2] of y at (i2, i3), ceil(n / BLOCK) blocks;
/// `scale(x, y, s, b, n)`: y = fma(s, x, b) over n contiguous floats (scale.cu's `v_fma_f32`).
pub mod copy {
    pub const NAMES: [&[u8]; 4] = [b"copy_ff\0", b"copy_fh\0", b"copy_hf\0", b"copy_hh\0"];
    pub const SET_ROWS: [&[u8]; 4] = [b"set_rows_f_i32\0", b"set_rows_f_i64\0", b"set_rows_h_i32\0", b"set_rows_h_i64\0"];
    pub const SCALE: &[u8] = b"scale\0";
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 0;
}

/// `swiglu_f32` / `swiglu_f16(g, u, y, n, limit)`: ggml's swiglu_clamp over n elements (g, u and y contiguous, all of
/// one type): y = silu(min(g, L)) · clamp(u, −L, L). One element per thread. The f16 one reads the dense GEMMs' outputs
/// and writes the next GEMM's input, ggml's two casts included.
pub mod swiglu {
    pub const NAMES: [&[u8]; 2] = [b"swiglu_f32\0", b"swiglu_f16\0"];
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 0;
    pub const fn grid(n: u32) -> u32 { n.div_ceil(BLOCK) }
}

/// `mmv_f16` / `mmv_f32(x, y, dst, k, ncols, stride_row, stride_col_y, stride_col_dst, stride_ch_x, stride_ch_y,
/// stride_ch_dst)`: ggml's `mul_mat_vec_f` for a small weight's decode product, bit for bit. Grid (rows,
/// channels); block (row, channel) dots weight row `row` (x + channel·stride_ch_x + row·stride_row, k values) with each of
/// the ncols ≤ MAX_COLS columns of y (column j at y + channel·stride_ch_y + j·stride_col_y) into dst + channel·stride_ch_dst
/// + j·stride_col_dst + row. The block size is ggml's choice from k alone (the runtime's
/// `kernels::mmv_block`), up to MAX_BLOCK, with LDS_BYTES; strides in elements of each operand's type, k even.
pub mod mmv {
    pub const NAME_F16: &[u8] = b"mmv_f16\0";
    pub const NAME_F32: &[u8] = b"mmv_f32\0";
    pub const MAX_COLS: u32 = 8;
    pub const MAX_BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 32 * 4;
}
