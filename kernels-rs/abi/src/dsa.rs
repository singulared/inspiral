//! The DSA layers' kernels (list.rs's DSA family): the selection's expansion, the indexer's key pooling and the
//! sparse attention, plain and on the tensor cores.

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
/// attention of GLM-5.3-Flash's DSA layers — a port of this project's own HIP op in its ggml fork
/// (`ggml/src/ggml-cuda/sparse-attn.cu`), held bitwise to a frozen table of its outputs.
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
