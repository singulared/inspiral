//! The kernels on `LEGACY` (list.rs) but `topk_stream` (lid.rs's `topk_select::stream`): probes, controls and
//! test-only kernels, launched by name, with `shadow_cmp` (dead, kept until its kernel goes).

/// `vadd(a, b, c, n)`: c = a + b over n floats, one element per thread — the first kernel built this way,
/// here to prove the build pipeline, not to be used.
pub mod vadd {
    pub const NAME: &[u8] = b"vadd\0";
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 0;
    pub const fn grid(n: u32) -> u32 { n.div_ceil(BLOCK) }
}

/// `vadd_mutant`: vadd with the lowest bit of every sum flipped — one ulp, the smallest change a
/// bitwise test must see. A control for the per-operation tests, never real work; vadd's geometry.
pub mod vadd_mutant {
    pub const NAME: &[u8] = b"vadd_mutant\0";
}

/// `expf_probe(x, y, n)`: `y[i]` = expf(`x[i]`) with the precise exp the KDA scan uses (gpu::expf), one element
/// per thread; `expf_probe_fast` the same with `expf_fast`, its control. For the per-operation tests only.
pub mod expf_probe {
    pub const NAME: &[u8] = b"expf_probe\0";
    pub const NAME_FAST: &[u8] = b"expf_probe_fast\0";
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 0;
    pub const fn grid(n: u32) -> u32 { n.div_ceil(BLOCK) }
}

/// `wmma_probe_qk(q16, kv, cells, out, n_sel)`: the WMMA spike at the sparse attention's score shape. One block per
/// token, four waves of 16 heads; cells in tiles of CELLS, the latent staged KCHUNK at a time.
pub mod wmma_probe {
    pub const NAME_QK: &[u8] = b"wmma_probe_qk\0";
    pub const HEADS: usize = 64;
    pub const LATENT: usize = 512;
    pub const BLOCK: u32 = 128;
    pub const CELLS: usize = 64;
    pub const NT: usize = CELLS / 16;
    pub const KCHUNK: usize = 128;
    /// threads a staged cell: BLOCK / CELLS, each moving STAGE halves
    pub const SPLIT: usize = BLOCK as usize / CELLS;
    pub const STAGE: usize = KCHUNK / SPLIT;
    /// halves of padding a staged row: a row stride of KCHUNK halves (256 B) puts every lane's fragment read in the same
    /// LDS banks; ROW spreads them
    pub const PAD: usize = 8;
    pub const ROW: usize = KCHUNK + PAD;
    pub const LDS_BYTES: u32 = (CELLS * ROW * 2) as u32;
    const _: () = assert!(HEADS == 4 * 16 && STAGE % 8 == 0 && LDS_BYTES <= 65_536 && ROW % 8 == 0);

    /// `wmma_probe_pv(p16, kv, cells, out, n_sel)`: the value half's shape. Eight waves (four head tiles, two latent
    /// halves); CELLS cells a tile, staged transposed as `[latent][cell]` rows of ROW halves.
    pub mod pv {
        pub const NAME: &[u8] = b"wmma_probe_pv\0";
        pub const BLOCK: u32 = 256;
        pub const CELLS: usize = 32;
        pub const NTILES: usize = super::LATENT / 2 / 16;
        pub const PAD: usize = 8;
        pub const ROW: usize = CELLS + PAD;
        pub const LDS_BYTES: u32 = (super::LATENT * ROW * 2) as u32;
        const _: () = assert!(LDS_BYTES <= 65_536 && ROW % 8 == 0 && CELLS % 16 == 0);
    }
}

/// `lds_probe(out)`: exercises launch-sized LDS under the dispatch-packet guard. Thread t of
/// block b stores 3t + b in LDS, the block syncs, and it writes the value of thread (t + 1) mod
/// BLOCK — so the result needs the whole region. The block of 512 is sparse attention's.
pub mod lds_probe {
    pub const NAME: &[u8] = b"lds_probe\0";
    pub const BLOCK: u32 = 512;
    pub const LDS_BYTES: u32 = BLOCK * 4;
}

/// `lds_echo(out)`: unguarded; writes what the dispatch packet records for this launch —
/// `out[0]` the LDS bytes, `out[1]` the block size, `out[2]` the private (scratch) bytes. A diagnostic.
pub mod lds_echo {
    pub const NAME: &[u8] = b"lds_echo\0";
}

/// `topk_ggml_argsort(x, out, ncols)` and `topk_ggml_argsort_mutant`: a selection primitive of the Rust
/// indexer — ggml's bitonic argsort network, one block per row of x [ncols, nrows],
/// ncols <= 1024; the mutant swaps equal scores too (the control). The row is copied into LDS beside
/// the index slots: ggml's kernel reads it from global memory, the same values.
pub mod topk_argsort {
    pub const NAME: &[u8] = b"topk_ggml_argsort\0";
    pub const NAME_MUTANT: &[u8] = b"topk_ggml_argsort_mutant\0";
    pub const MAX_COLS: u32 = 1024;
    pub const BLOCK: u32 = 1024;
    pub const IDX_OFF: usize = 0; // u32 d[MAX_COLS]
    pub const ROW_OFF: usize = IDX_OFF + MAX_COLS as usize * 4; // f32 row[MAX_COLS]
    pub const LDS_BYTES: u32 = (ROW_OFF + MAX_COLS as usize * 4) as u32;
}

/// `topk_rank_sort(x, out, ncols)`: rows of x [ncols, nrows], ncols <= 1024, sorted by
/// rocPRIM's order through 64-bit ranks in LDS; one block per row.
pub mod topk_rank_sort {
    pub const NAME: &[u8] = b"topk_rank_sort\0";
    pub const MAX_COLS: u32 = 1024;
    pub const BLOCK: u32 = 1024;
    pub const LDS_BYTES: u32 = MAX_COLS * 8; // u64 ranks[MAX_COLS]
}

/// `topk_compact(x, thr, out, count, n)`: the indices of x above thr, compacted by wave ballots
/// into out[0..*count]; *count must start at 0.
pub mod topk_compact {
    pub const NAME: &[u8] = b"topk_compact\0";
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 0;
    pub const fn grid(n: u32) -> u32 { n.div_ceil(BLOCK) }
}

/// `exl3_gemv_spike{2,3}(trellis, x, part, kts, nts)`: the EXL3 decode GEMV spike. n stacked trellises [kts, nts, 16K],
/// x f16 `[n][16·kts]`, part f32 `[ksplit][n][16·nts]`; launched as (ceil(nts/32), ksplit, n) blocks of BLOCK, ksplit
/// dividing kts. Lane l of a block takes tile column 32·blockIdx.x + l; wave w the tile rows w, w + WAVES, ... of its
/// split. Partial sums only: the host adds the splits.
pub mod exl3_gemv_spike {
    pub const NAME2: &[u8] = b"exl3_gemv_spike2\0";
    pub const NAME3: &[u8] = b"exl3_gemv_spike3\0";
    pub const WAVES: u32 = 4;
    pub const BLOCK: u32 = 32 * WAVES;
    pub const LDS_BYTES: u32 = WAVES * 16 * 32 * 4;
}

/// `exl3_dequant(trellis, w, nts, k)`: the EXL3 dequant. trellis is
/// [kts, nts, 16k] u16, w the (16·kts × 16·nts) fp16 matrix it decodes to; launched as (nts, kts) blocks of BLOCK, one
/// per tile.
pub mod exl3_dequant {
    pub const NAME: &[u8] = b"exl3_dequant\0";
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 0;
}

/// `shadow_cmp(dst, a, b, n, counter)`: shadow mode's comparison. dst = a word for word, and
/// every 32-bit word where b differs adds one to *counter. a (ggml's output) flows on unchanged.
pub mod shadow_cmp {
    pub const NAME: &[u8] = b"shadow_cmp\0";
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 0;
    pub const fn grid(n: u32) -> u32 { n.div_ceil(BLOCK) }
}
