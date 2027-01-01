//! The lightning indexer's kernels and its top-k (list.rs's family): the score plane, plain and on the tensor
//! cores, the score and selection in one kernel, and the top-k kernels the indexer launches (`topk_select`
//! holds `topk_stream` too, which is on `LEGACY`).

/// `lid_scores(q, cache, w, pos, out, p, variant, pbase)`: the Rust indexer's score plane [p, t]
/// of ggml's chain (LIGHTNING_INDEXER + its 0/−inf mask), for the decode plans and the per-operation tests.
/// q `[HEAD_DIM, HEADS, t]` f32, cache `[HEAD_DIM, ≥ pbase + p]` f16 (the pool cache), w `[HEADS, t]` f32, pos `[t]`
/// f32 (visibility from the position), pbase `[t]` u32: query t's first pool row (a slot's base / kpool). ggml's
/// mapping: 8 waves of 8 pool keys, POOLS_PER_BLOCK pools a block; grid = blocks × t. `variant` 0 is ggml's arithmetic;
/// 1-3 are controls that the per-operation tests must catch (lid.rs).
pub mod lid_scores {
    pub const NAME: &[u8] = b"lid_scores\0";
    pub const HEAD_DIM: usize = 128;
    pub const HEADS: usize = 32;
    pub const BLOCK: u32 = 256;
    pub const POOLS_PER_BLOCK: u32 = 64;
    pub const Q_OFF: usize = 0; // f32 q[HEADS][HEAD_DIM] of the block's query
    pub const W_OFF: usize = Q_OFF + HEADS * HEAD_DIM * 4; // f32 w[HEADS]
    pub const DST_OFF: usize = W_OFF + HEADS * 4; // f32 dst[POOLS_PER_BLOCK]
    pub const LDS_BYTES: u32 = (DST_OFF + POOLS_PER_BLOCK as usize * 4) as u32;
    pub const fn blocks(p: u32) -> u32 { p.div_ceil(POOLS_PER_BLOCK) }
}

/// `lid_wmma(q, cache, w, pos, out, p, t, pbase, nq)`: the tensor-core indexer score plane, the inexact arm
/// of `lid_scores`: out `[t][p]` f32, pool i of query j = Σ_h relu(k_i · q_jh) w_jh over the 32
/// heads in order (fma), k_i the f16 pool cache's row `pbase[j]` + i, q in fp16 into v_wmma (f32 sums), −inf past the
/// pools the query sees. One block per (TILE pools, nq queries): nq = NQ (prefill; the group's queries share pbase) or
/// 1 (decode); a (pool, query) element is the same bits in either, so a query's selection does not depend on its plan.
/// Launched as (ceil(p / TILE), ceil(t / nq)) blocks of BLOCK with LDS_BYTES. q [HEAD_DIM, HEADS, t] f32, cache
/// `[HEAD_DIM, ...]` f16, w `[HEADS, t]` f32, pos `[t]` f32, pbase `[t]` u32.
pub mod lid_wmma {
    pub const NAME: &[u8] = b"lid_wmma\0";
    pub const HEAD_DIM: usize = 128;
    pub const HEADS: usize = 32;
    pub const BLOCK: u32 = 256;
    /// pools per block (8 waves × 16) and queries per prefill group (4 tiles of 16)
    pub const TILE: u32 = 128;
    pub const NQ: u32 = 64;
    /// fp16 per staged query row: 128 dims plus 16 of padding, a multiple of 32 bytes
    pub const ROW: usize = HEAD_DIM + 16;
    /// two head buffers of NQ query rows, then two of NQ weights
    pub const Q_OFF: usize = 0;
    pub const W_OFF: usize = Q_OFF + 2 * NQ as usize * ROW * 2;
    pub const LDS_BYTES: u32 = (W_OFF + 2 * NQ as usize * 4) as u32;
    /// prefill's queries a plane (the score scratch is p × SLAB f32)
    pub const SLAB: u32 = 256;
}

/// `lid_select(q, cache, w, pos, p, k_sel, splits, force_rank, sel, cand)`: the Rust indexer's score core (as in
/// `lid_scores`) and top-k (as in `topk_select`) in one kernel: the score plane never leaves the chip. One block
/// per query and split; a pass scores TILE pools (8 waves × 8 keys, ggml's mapping) into LDS, then
/// past MAX_P_BITONIC pools feeds them to the streaming top-k (KEEP kept ranks + CAP staging slots,
/// merged by one sort of KEEP + CAP), and up to it keeps the whole row and runs ggml's network at the
/// end (one split). q `[HEAD_DIM, HEADS, t]` f32, cache `[HEAD_DIM, p]` f16, w `[HEADS, t]` f32, pos `[t]` f32;
/// sel [k_sel, t]; cand [t, splits, k_sel] u64 with more than one split (then `topk_merge`).
pub mod lid_select {
    pub const NAME: &[u8] = b"lid_select\0";
    pub const HEAD_DIM: usize = 128;
    pub const HEADS: usize = 32;
    pub const BLOCK: u32 = 256;
    pub const TILE: u32 = 64;
    pub const KEEP: u32 = super::topk_select::MAX_K;
    pub const CAP: u32 = 512;
    pub const MAX_P_BITONIC: u32 = 1024;
    pub const Q_OFF: usize = 0; // f32 q[HEADS][HEAD_DIM]
    pub const W_OFF: usize = Q_OFF + HEADS * HEAD_DIM * 4; // f32 w[HEADS]
    pub const TILE_OFF: usize = W_OFF + HEADS * 4; // f32 the pass's scores[TILE]
    /// u64 `ranks[KEEP + CAP]` — or, up to MAX_P_BITONIC pools, f32 `row[1024]` then u32 `slots[1024]`
    pub const SEL_OFF: usize = TILE_OFF + TILE as usize * 4;
    pub const ROW_OFF: usize = SEL_OFF;
    pub const SLOTS_OFF: usize = SEL_OFF + MAX_P_BITONIC as usize * 4;
    pub const COUNT_OFF: usize = SEL_OFF + (KEEP + CAP) as usize * 8; // u32 staging count
    pub const LDS_BYTES: u32 = (COUNT_OFF + 4) as u32;
    const _: () = assert!((KEEP + CAP).is_power_of_two() && CAP >= 2 * TILE);
    const _: () = assert!(SLOTS_OFF + MAX_P_BITONIC as usize * 4 <= COUNT_OFF);
    const _: () = assert!(TILE == (BLOCK / 32) * 8);
}

/// The Rust indexer's top-k of each query's pool scores, ggml's selection bit for bit. Up to 1,024
/// pools `topk_bitonic` runs ggml's network (one block per query); past them `topk_stream` keeps an
/// exact top-k under `rank` while it scans its range of pools (one block per query and split), and
/// with more than one split `topk_merge` takes the top k of the splits' candidates. k <= MAX_K,
/// splits <= MAX_SPLITS.
pub mod topk_select {
    pub const MAX_K: u32 = 512;
    pub const MAX_SPLITS: u32 = 8;
    /// `topk_bitonic(scores, p, k, sel)`: grid = queries; the row and ggml's index slots in LDS
    pub mod bitonic {
        pub const NAME: &[u8] = b"topk_bitonic\0";
        pub const MAX_P: u32 = 1024;
        pub const BLOCK: u32 = 1024;
        pub const IDX_OFF: usize = 0; // u32 d[MAX_P]
        pub const ROW_OFF: usize = IDX_OFF + MAX_P as usize * 4; // f32 row[MAX_P]
        pub const LDS_BYTES: u32 = (ROW_OFF + MAX_P as usize * 4) as u32;
    }
    /// `topk_stream(scores, p, k, splits, sel, cand)`: grid = queries × splits, one pool per thread
    /// per tile. LDS: KEEP kept ranks (sorted, largest first) then CAP staging slots, merged by one
    /// sort of KEEP + CAP (a power of two) whenever the next tile might not fit; the staging count.
    pub mod stream {
        pub const NAME: &[u8] = b"topk_stream\0";
        pub const BLOCK: u32 = 512;
        pub const KEEP: u32 = super::MAX_K;
        pub const CAP: u32 = 1536;
        pub const RANKS_OFF: usize = 0; // u64 ranks[KEEP + CAP]
        pub const COUNT_OFF: usize = RANKS_OFF + (KEEP + CAP) as usize * 8; // u32 staging count
        pub const LDS_BYTES: u32 = (COUNT_OFF + 4) as u32;
        const _: () = assert!((KEEP + CAP).is_power_of_two() && CAP >= 2 * BLOCK);
    }
    /// `topk_merge(cand, splits, k, sel)`: grid = queries; the splits' k ranks each, sorted in LDS
    pub mod merge {
        pub const NAME: &[u8] = b"topk_merge\0";
        pub const BLOCK: u32 = 512;
        pub const LDS_BYTES: u32 = super::MAX_SPLITS * super::MAX_K * 8; // u64 ranks
    }
}

/// `topk_radix(scores, pos, p, k, sel)`: the Rust indexer's top k (<= MAX_K) of each row of scores [p, t], over the
/// pools the row's query sees (pos `[t]` f32): radix select on rocPRIM's key (8 bits a pass, histograms in LDS), the k
/// winners collected (ties at the k-th key by lowest index) and sorted. One block per row. It works for any p >= k: the
/// lightning indexer's decode plans take it past 1,024 pools, for their few rows, and Qwen4's indexer for every p, as
/// its equal scores go to the lower block.
pub mod topk_radix {
    pub const NAME: &[u8] = b"topk_radix\0";
    pub const BLOCK: u32 = 1024;
    pub const WAVES: usize = BLOCK as usize / 32;
    pub const KEEP: u32 = super::topk_select::MAX_K;
    pub const HIST_OFF: usize = 0; // u32 hist[256]
    pub const RANKS_OFF: usize = HIST_OFF + 256 * 4; // u64 ranks[KEEP]
    pub const WAVES_OFF: usize = RANKS_OFF + KEEP as usize * 8; // u32 ties per wave[WAVES]
    pub const STATE_OFF: usize = WAVES_OFF + WAVES * 4; // u32 [digit, remaining, collected]
    pub const LDS_BYTES: u32 = (STATE_OFF + 3 * 4) as u32;
}
