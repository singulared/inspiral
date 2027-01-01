//! The n-gram embedding's kernels (list.rs's family of that name): what Qwen4's layer of that name adds to the stream
//! between the layers.

/// The stream is `[nt][BRANCHES][d]` f32, as the gated residual's. For each token the layer has a key `[BRANCHES·d]`
/// and a value `[d]`, its two matrices' products with the token's embedding, and it adds to the branches `gate · value
/// + silu(c)`, c a convolution over the tokens (crates/qwen4's ngram_embedding.rs has the formulas). Every sum is in
/// f32. A token's results depend neither on how many tokens a launch has nor on which of the two layouts below its
/// window has: the kernels add the same products in the same order.
///
/// `ngram_gates(x, key, value, query_norm, key_norm, y, d, s_key, s_value, eps)`: the gates. y is a packed row for each
/// token, `[value (d) | scales (BRANCHES) | gates (BRANCHES)]` (`row`): `gate = sigmoid(sign(p) · sqrt(|p|))`, p the
/// product of the normed stream and the normed key over the branch, divided by sqrt(d); and `scale = gate / sqrt(gate²
/// · mean(value²) + eps)`, so that `scale · value` is the normed `gate · value`, which the convolution reads. That
/// makes a token's share of the window one row of d and not one for each branch. The norms are f32 `[BRANCHES·d]`, and
/// 1 is added to them here; the tokens' keys lie `s_key` floats apart and their values `s_value`. Block (b, t), one
/// wave, has branch b of token t, and that of branch 0 copies the value. d a multiple of CHUNK.
///
/// `ngram_conv(x, win, conv, norm, y, d, s_position, s_value, s_token)`: the stream after the layer. The convolution
/// reads the token's own row and those STEP, 2·STEP … tokens before it, TAPS in all; conv f16 `[BRANCHES·d][TAPS]` has
/// the token's own tap last, and norm is f32 `[BRANCHES·d]`, to which 1 is added here too. win has for each token the
/// WINDOW rows that end with its own, the oldest first: value v of position p of token t lies at `t · s_token + v ·
/// s_value + p · s_position`. So one kernel takes the rows of a whole text, WINDOW − 1 rows of before it first (1 for
/// the values, and for both others the length of a row), and the windows that `kda_win` gathers for the rows of several
/// lanes, d_conv = WINDOW, its channels a row's values (1 for the positions, WINDOW for the values, and WINDOW rows for
/// the tokens). A row of zeros, as before the first token, adds nothing. Block (g, b, t) has the values from
/// CONV_BLOCK·g on of branch b of token t.
pub mod ngram_embedding {
    pub const NAME_GATES: &[u8] = b"ngram_gates\0";
    pub const NAME_CONV: &[u8] = b"ngram_conv\0";
    pub const BRANCHES: u32 = crate::gated_residual::BRANCHES;
    /// the values that a lane takes at once
    pub const CHUNK: u32 = 8;
    pub const TAPS: u32 = 4;
    /// the tokens from a tap to the next, the largest size of an n-gram
    pub const STEP: u32 = 3;
    /// the rows that a token's convolution spans, the token's own with them
    pub const WINDOW: u32 = (TAPS - 1) * STEP + 1;
    pub const GATES_BLOCK: u32 = 32;
    /// a value for each thread
    pub const CONV_BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 0;
    /// the floats of a packed row
    pub const fn row(d: u32) -> u32 { d + 2 * BRANCHES }
}
