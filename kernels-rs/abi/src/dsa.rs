//! The DSA layers' kernels (list.rs's DSA family): the selection's expansion, the indexer's key pooling and the
//! sparse attention: plain, on the tensor cores, and with a token's cells split over several blocks.

/// `sel_expand_cells` / `_mask` / `_valid(sel, pc_i, cbase, pc_f, tail_i, tail_f, pos, out, select_k, kpool)`: the sparse
/// selection's expansion into slots (the chosen pools' members, then the query's kpool − 1 tail), ggml's gathers,
/// concats, sub, scale_bias, step and log bit for bit: the cells I32, the mask F32 (0 or −inf), or visible F32, each
/// `[select_k · kpool + kpool − 1, queries]`. cbase F32 `[queries]` or null. Grid (ceil(slots / BLOCK), queries).
pub mod sel_expand {
    pub const NAMES: [&[u8]; 3] = [b"sel_expand_cells\0", b"sel_expand_mask\0", b"sel_expand_valid\0"];
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 0;
}

/// `indexer_pool(key, gate, row, ape, cells, y, hd, n)`: the DSA indexer's key pooling, ggml's add, soft_max, mul and
/// sum_rows over a pool's KP cached rows bit for bit: y [hd, pools] (n = hd · pools) from the f16 key and gate caches
/// (rows `row` halves apart) at `cells` [KP · pools] and ape F32 [hd, KP]. One element per thread.
pub mod indexer_pool {
    pub const NAME: &[u8] = b"indexer_pool\0";
    pub const KP: u32 = 4;
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 0;
    pub const fn grid(n: u32) -> u32 { n.div_ceil(BLOCK) }
}

/// `sparse_attn(out, q, kv, cells, mask, n_sel, n_head, n_tok, scale)`: the fused gathered sparse
/// attention of GLM-5.3-Flash's DSA layers. The Rust implementation in `kernels-rs/gpu/src/sparse_attn.rs`
/// preserves the arithmetic of this project's HIP implementation.
/// One block per token, 512 threads, one latent element per thread, every head of the token.
pub mod sparse_attn {
    pub const NAME: &[u8] = b"sparse_attn\0";
    pub const HEADS: usize = 64;
    pub const LATENT: usize = 512;
    pub const TILE: usize = 32;
    pub const WAVE: u32 = 32;
    pub const BLOCK: u32 = 512;
    /// the op's four `__shared__` arrays, as offsets in the launch-sized region (bytes)
    pub const TILE_OFF: usize = 0; // f16 tile[TILE][LATENT]
    pub const SC_OFF: usize = TILE_OFF + TILE * LATENT * 2; // f32 sc[HEADS][TILE]
    pub const RUN_MAX_OFF: usize = SC_OFF + HEADS * TILE * 4; // f32 run_max[HEADS]
    pub const RUN_SUM_OFF: usize = RUN_MAX_OFF + HEADS * 4; // f32 run_sum[HEADS]
    pub const RESCALE_OFF: usize = RUN_SUM_OFF + HEADS * 4; // f32 rescale[HEADS]
    pub const LDS_BYTES: u32 = (RESCALE_OFF + HEADS * 4) as u32;
    // what hipcc gives the ggml op: the same arrays, the same total
    const _: () = assert!(LDS_BYTES == 41_728);
    const _: () = assert!(LATENT == BLOCK as usize);
}

/// `sparse_attn_wmma(out, q16, kv, cells, mask, n_sel, scale)`: the sparse attention on the tensor cores: one block
/// per token, eight waves, tiles of CELLS cells staged as `[cell][latent]` rows of KROW halves and `[latent][cell]`
/// rows of VROW halves; SX a wave's partial scores (32 lanes x 8 floats).
pub mod sparse_attn_wmma {
    pub const NAME: &[u8] = b"sparse_attn_wmma\0";
    pub const HEADS: usize = 64;
    pub const LATENT: usize = 512;
    pub const BLOCK: u32 = 256;
    pub const CELLS: usize = 16;
    pub const NTILES: usize = LATENT / 2 / 16;
    pub const KROW: usize = LATENT + 16;
    pub const VROW: usize = CELLS;
    pub const VT_OFF: usize = CELLS * KROW * 2;
    pub const SX_OFF: usize = VT_OFF + LATENT * VROW * 2;
    pub const LDS_BYTES: u32 = (SX_OFF + 8 * 32 * 32) as u32;
    const _: () = assert!(LDS_BYTES <= 65_536 && BLOCK == 256 && CELLS == 16 && VT_OFF % 16 == 0 && SX_OFF % 32 == 0);
}

/// `sparse_attn_part(q, kv, cells, mask, part, n_sel, pieces, scale)`: a piece of a token's sparse attention, for a
/// decode round of a few tokens, where `sparse_attn_wmma`, with one block a token, leaves most of the GPU idle. Block
/// (p, t) has the cells p · PIECE .. + PIECE of token t, and all its heads: q `[n_tok][HEADS][LATENT]` f32, rounded to
/// f16 here, kv `[n_ctx][LATENT]` f16, cells and mask `[n_tok][n_sel]`, the mask 0 or −inf. Where the mask is −inf, the
/// cell is not read: row 0 of kv is loaded in its place, and not used. `sparse_attn_fold` puts the `pieces` parts of a
/// token together.
///
/// The cut is part of the result's bits: with another PIECE, or another STEP of the fold, the same inputs give other
/// bits. So results that were kept from before such a change do not fit those made after it. Nothing else in a launch
/// changes the bits of a token: they are the same alone and beside others.
///
/// A part is PART floats, `part[t][p]`: the heads' sums over their latent values, as far as they are (not divided by
/// their mass), `[HEADS][LATENT]`, and then `[HEADS][2]`: a head's largest score and its mass, the sum of
/// exp(score − largest). A head's values stand in the order of the lanes that made them, 2i + h of each 16 at 8h + i.
pub mod sparse_attn_part {
    pub const NAME: &[u8] = b"sparse_attn_part\0";
    pub const HEADS: usize = 64;
    pub const LATENT: usize = 512;
    pub const BLOCK: u32 = 512;
    /// the cells of a tile
    pub const CELLS: usize = 16;
    /// The cells of a block, in whole tiles; a token's last block has the rest. Of 6 to 17 tiles, 13 were among the
    /// fastest for 2 to 4 tokens of 2,051 cells, with the steadiest times.
    pub const PIECE: usize = 13 * CELLS;
    /// a block's waves: HEADS / 16 head tiles times PARTS parts of the latent values
    pub const PARTS: usize = 4;
    pub const WIDTH: usize = LATENT / PARTS;
    pub const PART: usize = HEADS * LATENT + HEADS * 2;
    /// The tile's rows, f16 kt[CELLS][KROW], and in columns, f16 vt[2][VHALF]: latent value l of the cells c .. c + 8
    /// at l / 8 * VEIGHT + l % 8 * 8 of half c / 8. Both are so spaced that a wave's reads and writes go to all 32
    /// banks of the LDS.
    pub const KROW: usize = LATENT + 8;
    pub const VEIGHT: usize = 64 + 8;
    pub const VHALF: usize = LATENT / 8 * VEIGHT + 32;
    pub const VT_OFF: usize = CELLS * KROW * 2;
    pub const SX_OFF: usize = (VT_OFF + 2 * VHALF * 2).next_multiple_of(32); // f32 sx[PARTS * HEADS / 16][32][8]
    pub const CELL_OFF: usize = SX_OFF + BLOCK as usize * 32; // i32 cell[PIECE]
    pub const MASK_OFF: usize = CELL_OFF + PIECE * 4; // f32 mask[PIECE]
    pub const LDS_BYTES: u32 = (MASK_OFF + PIECE * 4) as u32;
    const _: () = assert!(LDS_BYTES <= 65_536 && SX_OFF % 32 == 0 && VT_OFF % 16 == 0 && CELL_OFF % 16 == 0);
    const _: () = assert!(HEADS / 16 * PARTS * 32 == BLOCK as usize && PIECE % CELLS == 0 && PIECE <= BLOCK as usize);
}

/// `sparse_attn_fold(part, out, pieces, n_tok)`: the parts of `sparse_attn_part` put together, in the order of the
/// pieces: out `[HEADS][n_tok][LATENT]` f32. A head without a cell gets 0. Block (b, t) has the heads 2b and 2b + 1 of
/// token t, and a thread four values of one.
pub mod sparse_attn_fold {
    pub const NAME: &[u8] = b"sparse_attn_fold\0";
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 0;
    /// the parts that a thread reads at once
    pub const STEP: usize = 4;
}
