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
