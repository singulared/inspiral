//! The gated residual's kernels (list.rs's family of that name): what a block of Qwen4 reads from the stream between
//! the layers, and what it adds to it.

/// The stream is `[nt][BRANCHES][d]` f32, a vector of d for each branch of each token. A site has a `norm`
/// `[BRANCHES·d]`, a `down` `[rank][BRANCHES·d]`, an `up` `[BRANCHES·d][rank]` and, where a block adds to the stream,
/// an `inject` `[BRANCHES][BRANCHES·d]`, all f16 (crates/qwen4's gated_residual.rs has the formulas). Every sum is in
/// f32. A token's results do not depend on how many tokens a launch has, nor on the kernel's R: each lane adds the same
/// products in the same order.
///
/// `gated_residual_down_r<R>(x, norm, down, inject, y, d, rank, nt, eps)`: the norm and the products with `down` and
/// `inject`, in one pass over the stream. y is a packed row for each token, `[low (rank) | roots (BRANCHES) |
/// scales (BRANCHES)]`: `low = silu(down · n / BRANCHES)`, each branch's `1 / sqrt(mean square + eps)`, and `scales =
/// 2 · sigmoid(inject · n / BRANCHES)`; without an `inject` (null) the row ends after the roots (`row`). Block (g, b),
/// one wave, has the DOWN_ROWS rows from DOWN_ROWS·g on of `down`, those of `inject` after the last of them, for the
/// tokens from R·b on. d and rank multiples of CHUNK.
///
/// `gated_residual_up_r<R>(x, norm, up, low, y, d, rank, nt, row)`: the block's input, `[nt][d]`, from `down`'s packed
/// rows of `row` floats: the mean over the branches of `sigmoid(up · low) · n`. Block (g, b) has the UP_ROWS
/// outputs from UP_ROWS·g on for the tokens from R·b on, a wave 32 of the rows of `up` for these. rank a multiple of
/// CHUNK, row at least rank + BRANCHES.
///
/// `gated_residual_write(x, reads, out, y, d, row)`: the stream after the block, y = x + scale · out for each branch,
/// the scales from `reads`, `down`'s packed rows; the product is rounded before the sum. Block (g, b, t) has the values
/// from WRITE_BLOCK·g on of branch b of token t.
///
/// For many tokens a BLAS library makes the products with `down` and `up`, from f16 into f32. `down_r1` at rank 0 then
/// gives the rows without `low`, `[roots | scales]`, for any nt: block (0, t) has token t. It needs an `inject` there,
/// as its one block is that of `inject`'s rows. Three kernels do the rest:
///
/// `gated_residual_wide(x, norm, reads, y, d, row)`: `n = x · root · (1 + norm)` in f16, `[nt][BRANCHES·d]`, the roots
/// from the start of `reads`' rows of `row` floats; each product rounded to f32. x · root is at most sqrt(d), however
/// large x is, so that n fits an f16 unless 1 + norm is very large. Block (g, b, t) as `write`'s.
///
/// `gated_residual_low(x, y, rank)`: `silu(x / BRANCHES)` in f16, `[nt][rank]`, x the product with `down`; a value past
/// an f16's is an infinity. Block (g, t) has the values from WRITE_BLOCK·g on of token t.
///
/// `gated_residual_gates(x, norm, gates, reads, y, d, row)`: the block's input, `[nt][d]`, as `up` gives it, from
/// `gates`, the product with `up`, `[nt][BRANCHES·d]`; n is in f32, from x. Block (g, t) has the outputs from
/// WRITE_BLOCK·g on of token t.
pub mod gated_residual {
    pub const NAMES_DOWN: [&[u8]; 2] = [b"gated_residual_down_r1\0", b"gated_residual_down_r8\0"];
    pub const NAMES_UP: [&[u8]; 2] = [b"gated_residual_up_r1\0", b"gated_residual_up_r8\0"];
    pub const NAME_WRITE: &[u8] = b"gated_residual_write\0";
    pub const NAME_WIDE: &[u8] = b"gated_residual_wide\0";
    pub const NAME_LOW: &[u8] = b"gated_residual_low\0";
    pub const NAME_GATES: &[u8] = b"gated_residual_gates\0";
    pub const BRANCHES: u32 = 4;
    /// the tokens a block of the batched kernels has
    pub const ROWS: u32 = 8;
    /// the values that a lane takes at once from a row of weights
    pub const CHUNK: u32 = 8;
    pub const DOWN_BLOCK: u32 = 32;
    pub const DOWN_ROWS: u32 = 4;
    pub const UP_BLOCK: u32 = 256;
    /// the outputs of a block of `up`
    pub const UP_ROWS: u32 = 64;
    /// that of `write`, `wide`, `low` and `gates`, a value for each thread
    pub const WRITE_BLOCK: u32 = 256;
    /// all but `up`: none
    pub const LDS_BYTES: u32 = 0;
    /// `up`: a sum for each branch, output and token
    pub const fn lds_up(rows: u32) -> u32 { BRANCHES * UP_ROWS * rows * 4 }
    /// the floats of a packed row, with the scales or without
    pub const fn row(rank: u32, scales: bool) -> u32 { rank + if scales { 2 * BRANCHES } else { BRANCHES } }
    // `inject` is one block's rows; a wave has 32 of `up`'s, and a lane writes a packed value of `down`
    const _: () = assert!(DOWN_ROWS == BRANCHES && UP_BLOCK == BRANCHES * UP_ROWS && DOWN_ROWS * ROWS == DOWN_BLOCK);
}
