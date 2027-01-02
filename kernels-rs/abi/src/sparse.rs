//! The kernels of Qwen4's sparse attention and its indexer (list.rs's family of that name). The choice of the blocks
//! and its expansion into cells are `topk_radix`'s and `sel_expand`'s, which are not of this family.

/// `rms_norm_rope(x, w, rates, pos, y, ncols, nheads, pairs, s_head, s_row, eps)`: each head's vector of each row
/// divided by `sqrt(mean of squares + eps)`, times w `[ncols]`, and its first 2 · pairs values rotated: value i and
/// value pairs + i are the pair (a, b) that the angle `pos[row] · rates[i]`, a product in f32, turns to (a cos − b sin,
/// b cos + a sin). x at the strides `s_head` and `s_row`, in floats; y `[rows][nheads][ncols]`. The sine and the cosine
/// are good to 2e-7 up to an angle of 2^20; from there the error grows, to 5e-5 at 2^23 and 3e-2 at 2^25, and past that
/// they are not those of the angle. One wave for a vector, block (head, row).
pub mod rms_norm_rope {
    pub const NAME: &[u8] = b"rms_norm_rope\0";
    pub const BLOCK: u32 = 32;
    pub const LDS_BYTES: u32 = 0;
}

/// `rows_mean(x, cells, y, row, ncols, n)`: the mean of each ROWS rows of x, f16 and `row` halves apart, that `cells`
/// `[pools][ROWS]` names: y `[pools][ncols]` f32, `n` values in all, each summed in the order of the rows and then
/// divided. One element for each thread.
pub mod rows_mean {
    pub const NAME: &[u8] = b"rows_mean\0";
    pub const ROWS: u32 = 4;
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 0;
    pub const fn grid(n: u32) -> u32 { n.div_ceil(BLOCK) }
}

/// `block_scores(q, cache, pos, out, p, t, pbase, nq)`: `lid_wmma`'s score plane for HEADS heads without weights: out
/// `[t][p]` f32, block i of query j = Σ_h max(0, k_i · q_jh), the heads in order, −inf past the blocks that the query
/// sees. k_i is the row `pbase[j]` + i of the f16 cache, q goes to f16 and the sums are in f32. The launch and the
/// groups of queries are `lid_wmma`'s, and so is the promise that a query's scores are the same bits in a group and
/// alone. The cache begins at a multiple of KEY_ALIGN bytes.
pub mod block_scores {
    use crate::lid::lid_wmma;

    pub const NAME: &[u8] = b"block_scores\0";
    pub const HEAD_DIM: usize = lid_wmma::HEAD_DIM;
    pub const HEADS: usize = 4;
    pub const BLOCK: u32 = lid_wmma::BLOCK;
    pub const TILE: u32 = lid_wmma::TILE;
    pub const NQ: u32 = lid_wmma::NQ;
    pub const SLAB: u32 = lid_wmma::SLAB;
    /// a key's values are read 16 at once
    pub const KEY_ALIGN: usize = 32;
    /// the two buffers of a head's queries, and no weights after them
    pub const LDS_BYTES: u32 = lid_wmma::W_OFF as u32;
}

/// `sparse_attn_kv(q, gate, k, v, cells, mask, out, n_sel, s_head, s_row)`: each token's HEADS query heads over
/// the cells chosen for it, the output gate with it: out `[n_tok][HEADS][HEAD_DIM]` f32 = sigmoid(gate) · Σ_c p_c ·
/// v_c, p the softmax over the cells of `q · k_c · SCALE + mask`. q `[n_tok][HEADS][HEAD_DIM]` f32, gate the same at
/// the strides `s_head` and `s_row`, in floats; k and v are f16 caches `[cells][KEY_HEADS][HEAD_DIM]`, and query head h
/// reads key head h / OF_KEY. cells and mask `[n_tok][n_sel]`; a cell whose mask is −inf is not read. A token without a
/// cell gets 0.
///
/// One block for a token. Each key head has half of its waves: these PARTS waves share the cells, STEP at a time in
/// turn, and each keeps a softmax and sums of its own for its OF_KEY query heads. At the end they are put together
/// through LDS, one query head of each key head at a time.
pub mod sparse_attn_kv {
    pub const NAME: &[u8] = b"sparse_attn_kv\0";
    pub const HEADS: usize = 16;
    pub const KEY_HEADS: usize = 2;
    pub const HEAD_DIM: usize = 256;
    /// 1 / sqrt(HEAD_DIM)
    pub const SCALE: f32 = 0.0625;
    /// the query heads of a key head
    pub const OF_KEY: usize = HEADS / KEY_HEADS;
    pub const BLOCK: u32 = 1024;
    pub const WAVES: usize = BLOCK as usize / 32;
    pub const PARTS: usize = WAVES / KEY_HEADS;
    /// the cells that a wave takes at once
    pub const STEP: usize = 2;
    pub const SUMS_OFF: usize = 0; // f32 sums[WAVES][HEAD_DIM]
    pub const MAX_OFF: usize = SUMS_OFF + WAVES * HEAD_DIM * 4; // f32 max[WAVES][OF_KEY]
    pub const MASS_OFF: usize = MAX_OFF + WAVES * OF_KEY * 4; // f32 mass[WAVES][OF_KEY]
    pub const LDS_BYTES: u32 = (MASS_OFF + WAVES * OF_KEY * 4) as u32;
    // a key head has a thread for each value of a head
    const _: () = assert!(HEAD_DIM <= PARTS * 32 && LDS_BYTES <= 65_536);
}

/// `sparse_attn_kv_part(q, k, v, cells, mask, part, n_sel, pieces)`: a piece of a token's `sparse_attn_kv`, for few
/// tokens, where one block a token leaves most of the GPU idle. Block (p, t) has the cells p · PIECE .. + PIECE of
/// token t for all heads, in the same way as that kernel's block has all cells; q, k, v, cells and mask are as there,
/// and a cell whose mask is −inf is not read. `sparse_attn_kv_fold` puts the `pieces` parts of a token together.
///
/// The cut is part of the result's bits, and so is the STEP of the fold: another PIECE or STEP gives other bits from
/// the same inputs. Nothing else in a launch changes the bits of a token: they are the same alone and beside others.
///
/// A part is PART floats, `part[t][p]`: the sums of p_c · v_c, `[HEADS][HEAD_DIM]`, with p_c = exp(score − largest) for
/// the head's largest score in the piece, and then `[HEADS][2]`: that score, and the sum of the p_c. They are −inf and
/// 0 in a piece without a cell, whose sums are 0, and in one whose scores are all a NaN, whose sums are NaN too.
pub mod sparse_attn_kv_part {
    use crate::sparse::sparse_attn_kv::{self as whole, HEADS, HEAD_DIM};

    pub const NAME: &[u8] = b"sparse_attn_kv_part\0";
    pub const BLOCK: u32 = whole::BLOCK;
    pub const LDS_BYTES: u32 = whole::LDS_BYTES;
    /// the cells of a block: 10 pieces at the 2,051 cells of the model
    pub const PIECE: usize = 224;
    pub const PART: usize = HEADS * HEAD_DIM + HEADS * 2;
}

/// `sparse_attn_kv_fold(part, gate, out, pieces, s_head, s_row)`: the parts of `sparse_attn_kv_part` put together in
/// the order of the pieces, divided by the sum of their weights and times the sigmoid of the gate, which has the
/// strides of `sparse_attn_kv`'s: that kernel's out. Block (h, t) has head h of token t, and a thread one value of it.
pub mod sparse_attn_kv_fold {
    use crate::sparse::sparse_attn_kv::HEAD_DIM;

    pub const NAME: &[u8] = b"sparse_attn_kv_fold\0";
    pub const BLOCK: u32 = HEAD_DIM as u32;
    pub const LDS_BYTES: u32 = 0;
    /// the parts that a thread reads at once
    pub const STEP: usize = 4;
}
