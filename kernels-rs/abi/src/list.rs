//! The kernel list: every kernel a launch reaches, once, in the one place both toolchains read, and the names outside
//! it.

/// Calls `$cb! { .. }` with the whole list: per entry `name [symbol, ..] { field: Type, .. }`, the fields in the device
/// parameters' order. An entry is one argument layout: symbols share one only where their signatures are identical. A
/// pointer's element is the device's (`F16` for `f16`); its kind is what the kernel's body may do through it, read from
/// the body (`Kind`), and `Maybe`/`MaybeOut` where a launcher's caller passes null (crates/runtime/src/ops.rs). Where a
/// value decides whether a pointer is touched at all, the entry says so. Field types are `$crate::`-qualified: every
/// consumer expands the list in its own crate.
#[macro_export]
macro_rules! for_each_kernel {
    ($cb:ident) => { $cb! {
    // ---- EXL3 ----
    exl3_dequant_t [exl3_dequant_t] {
        trellis: $crate::In<u16>, w: $crate::Out<$crate::F16>, kts: u32, nts: u32, k: u32 }
    // part: each block's partial sums, then the group's last block reads them all; counters: an atomic add, then reset
    exl3_linear [exl3_linear_r1, exl3_linear_r2, exl3_linear_r3, exl3_linear_r4] {
        x: $crate::In<f32>, trellis: $crate::In<u16>, suh: $crate::In<f32>, svh: $crate::In<f32>, y: $crate::Out<f32>,
        part: $crate::InOut<f32>, counters: $crate::InOut<u32>, kts: u32, nts: u32, k: u32, rows: u32 }
    exl3_linear_ids [exl3_linear_ids] {
        x: $crate::In<f32>, trellis: $crate::In<u16>, suh: $crate::In<f32>, svh: $crate::In<f32>, y: $crate::Out<f32>,
        part: $crate::InOut<f32>, counters: $crate::InOut<u32>, ids: $crate::In<i32>, kts: u32, nts: u32, k: u32,
        x_div: u32 }
    exl3_share [exl3_share] { ids: $crate::In<i32>, table: $crate::Out<i32>, slots: u32 }
    exl3_linear_shared [exl3_linear_shared] {
        x: $crate::In<f32>, trellis: $crate::In<u16>, suh: $crate::In<f32>, svh: $crate::In<f32>, y: $crate::Out<f32>,
        part: $crate::InOut<f32>, counters: $crate::InOut<u32>, table: $crate::In<i32>, kts: u32, nts: u32, k: u32,
        x_div: u32 }
    // pre and post read when not null; y written when y16 is null, y16 when it is not (the host passes one of them)
    exl3_rot [exl3_rot] {
        x: $crate::In<f32>, pre: $crate::Maybe<f32>, post: $crate::Maybe<f32>, y: $crate::MaybeOut<f32>,
        y16: $crate::MaybeOut<$crate::F16>, d: u32 }
    exl3_fold [exl3_fold2, exl3_fold2t] {
        trellis: $crate::In<u16>, suh: $crate::In<f32>, svh: $crate::In<f32>, w: $crate::Out<$crate::F16>, kts: u32,
        nts: u32, k: u32 }
    exl3_moe_route [exl3_moe_route] { ids: $crate::In<i32>, slots: u32, experts: u32, meta: $crate::Out<i32>, mt: u32 }
    exl3_moe_gather [exl3_moe_gather] {
        x: $crate::In<f32>, ids: $crate::In<i32>, meta: $crate::In<i32>, suh: $crate::In<f32>,
        a: $crate::Out<$crate::F16>, experts: u32, inf: u32, x_div: u32 }
    exl3_moe_gemm [exl3_moe_gemm] {
        a: $crate::In<$crate::F16>, trellis: $crate::In<u16>, meta: $crate::In<i32>, svh: $crate::In<f32>,
        y: $crate::Out<f32>, slots: u32, experts: u32, kts: u32, nts: u32, k: u32 }
    exl3_moe_gemm2 [exl3_moe_gemm2] {
        a: $crate::In<$crate::F16>, trellis: $crate::In<u16>, meta: $crate::In<i32>, svh: $crate::In<f32>,
        y: $crate::Out<f32>, slots: u32, experts: u32, kts: u32, nts: u32, k: u32, expert_order: u32 }
    exl3_moe_act [exl3_moe_act] {
        gu: $crate::In<f32>, ids: $crate::In<i32>, meta: $crate::In<i32>, suh: $crate::In<f32>,
        a: $crate::Out<$crate::F16>, experts: u32, inter: u32, slots: u32, limit: f32 }
    // exl3_linear and exl3_fold at K = 8 (exl3.rs): the same fields without k
    exl3_linear8 [exl3_linear8_r1, exl3_linear8_r2, exl3_linear8_r3, exl3_linear8_r4] {
        x: $crate::In<f32>, trellis: $crate::In<u16>, suh: $crate::In<f32>, svh: $crate::In<f32>, y: $crate::Out<f32>,
        part: $crate::InOut<f32>, counters: $crate::InOut<u32>, kts: u32, nts: u32, rows: u32 }
    exl3_fold8 [exl3_fold8, exl3_fold8t] {
        trellis: $crate::In<u16>, suh: $crate::In<f32>, svh: $crate::In<f32>, w: $crate::Out<$crate::F16>, kts: u32,
        nts: u32 }

    // ---- norms ----
    rms_norm [rms_norm_256, rms_norm_1024] {
        x: $crate::In<f32>, w: $crate::In<f32>, y: $crate::Out<f32>, ncols: u32, stride: u32, eps: f32 }
    rms_norm_gate [rms_norm_gate_256, rms_norm_gate_1024] {
        x: $crate::In<f32>, w: $crate::In<f32>, g: $crate::In<f32>, y: $crate::Out<f32>, ncols: u32, stride: u32,
        eps: f32 }
    rms_norm_pair [rms_norm_pair_256, rms_norm_pair_1024] {
        x0: $crate::In<f32>, w0: $crate::In<f32>, x1: $crate::In<f32>, w1: $crate::In<f32>, y: $crate::Out<f32>,
        ncols: u32, s0: u32, s1: u32, eps: f32 }
    layer_norm [layer_norm] {
        x: $crate::In<f32>, w: $crate::In<f32>, b: $crate::In<f32>, y: $crate::Out<f32>, ncols: u32, nrows: u32,
        nchannels: u32, s_row: u32, s_channel: u32, s_sample: u32, eps: f32 }
    // eps: l2_norm takes max(sum, eps²), l2_norm_add_eps sum + eps
    l2_norm [l2_norm, l2_norm_add_eps] {
        x: $crate::In<f32>, y: $crate::Out<f32>, ncols: u32, nrows: u32, nchannels: u32, s_row: u32, s_channel: u32,
        s_sample: u32, eps: f32 }

    // ---- elementwise, copies, gathers ----
    kda_gate [kda_gate] {
        x: $crate::In<f32>, dt_bias: $crate::In<f32>, a: $crate::In<f32>, y: $crate::Out<f32>, n: u32, d_inner: u32,
        head_dim: u32, lower: f32, b: $crate::In<f32>, b_stride: u32, n_head: u32, nb: u32 }
    embed_q8 [embed_q8] {
        table: $crate::In<u8>, row_bytes: u32, ids: $crate::In<i32>, y: $crate::Out<f32>, d: u32, copies: u32 }
    hc_mean [hc_mean] { x: $crate::In<f32>, y: $crate::Out<f32>, d: u32, hc: u32, n: u32, inv: f32 }
    add_f32 [add_f32] { a: $crate::In<f32>, b: $crate::In<f32>, y: $crate::Out<f32>, n: u32 }
    gather_rows [gather_rows] { x: $crate::In<f32>, idx: $crate::In<i32>, y: $crate::Out<f32>, d: u32, stride: u32 }
    gather_rows_f16 [gather_rows_f16] {
        x: $crate::In<$crate::F16>, idx: $crate::In<i32>, y: $crate::Out<f32>, d: u32, stride: u32 }
    softmax_rows [softmax_rows] {
        x: $crate::In<f32>, mask: $crate::In<f32>, y: $crate::Out<f32>, ncols: u32, per_mask: u32, mask_stride: u32,
        scale: f32 }
    transpose [transpose] { x: $crate::In<f32>, y: $crate::Out<f32>, a: u32, b: u32 }
    permute3 [permute3] { x: $crate::In<f32>, y: $crate::Out<f32>, n0: u32, n1: u32, s0: u32, s1: u32, s2: u32 }
    permute3_h [permute3_h] {
        x: $crate::In<f32>, y: $crate::Out<$crate::F16>, n0: u32, n1: u32, s0: u32, s1: u32, s2: u32 }
    widen_h [widen_h] { x: $crate::In<$crate::F16>, y: $crate::Out<f32>, n: u32 }
    copy [copy_ff, copy_fh, copy_hf, copy_hh] {
        x: $crate::In<u8>, y: $crate::Out<u8>, nx0: u32, nx1: u32, nx2: u32, nx3: u32, sx0: u32, sx1: u32, sx2: u32,
        sx3: u32, ny0: u32, ny1: u32, ny2: u32, ny3: u32, sy0: u32, sy1: u32, sy2: u32, sy3: u32 }
    set_rows [set_rows_f_i32, set_rows_f_i64, set_rows_h_i32, set_rows_h_i64] {
        x: $crate::In<f32>, idx: $crate::In<u8>, y: $crate::Out<u8>, n0: u32, n1: u32, n2: u32, n3: u32, sx1: u32,
        sx2: u32, sx3: u32, ni1: u32, ni2: u32, si0: u32, si1: u32, si2: u32, sy1: u32, sy2: u32, sy3: u32 }
    scale [scale] { x: $crate::In<f32>, y: $crate::Out<f32>, s: f32, b: f32, n: u32 }
    swiglu_f32 [swiglu_f32] { g: $crate::In<f32>, u: $crate::In<f32>, y: $crate::Out<f32>, n: u32, limit: f32 }
    swiglu_f16 [swiglu_f16] {
        g: $crate::In<$crate::F16>, u: $crate::In<$crate::F16>, y: $crate::Out<$crate::F16>, n: u32, limit: f32 }
    mmv_f16 [mmv_f16] {
        x: $crate::In<$crate::F16>, y: $crate::In<f32>, dst: $crate::Out<f32>, k: u32, ncols: u32, stride_row: u32,
        stride_col_y: u32, stride_col_dst: u32, stride_ch_x: u32, stride_ch_y: u32, stride_ch_dst: u32 }
    mmv_f32 [mmv_f32] {
        x: $crate::In<f32>, y: $crate::In<f32>, dst: $crate::Out<f32>, k: u32, ncols: u32, stride_row: u32,
        stride_col_y: u32, stride_col_dst: u32, stride_ch_x: u32, stride_ch_y: u32, stride_ch_dst: u32 }

    // ---- mHC ----
    hc_mix [hc_mix] {
        x: $crate::In<f32>, fnw: $crate::In<$crate::F16>, scale: $crate::In<f32>, base: $crate::In<f32>,
        dst: $crate::Out<f32>, nt: u32, d: u32, rms_eps: f32, eps: f32, iters: u32 }
    hc_mix_part [hc_mix_part] {
        x: $crate::In<f32>, fnw: $crate::In<$crate::F16>, part: $crate::Out<f32>, nt: u32, d: u32 }
    hc_mix_fin [hc_mix_fin] {
        x: $crate::In<f32>, part: $crate::In<f32>, scale: $crate::In<f32>, base: $crate::In<f32>,
        dst: $crate::Out<f32>, nt: u32, d: u32, rms_eps: f32, eps: f32, iters: u32 }
    hc_post_f32 [hc_post_f32] {
        x: $crate::In<f32>, sx1: u32, res: $crate::In<f32>, sr1: u32, sr2: u32, post: $crate::In<f32>, sp0: u32,
        sp1: u32, comb: $crate::In<f32>, sc0: u32, sc1: u32, sc2: u32, y: $crate::Out<f32>, d: u32, hc: u32, n: u32 }
    hc_post_f16 [hc_post_f16] {
        x: $crate::In<$crate::F16>, sx1: u32, res: $crate::In<f32>, sr1: u32, sr2: u32, post: $crate::In<f32>,
        sp0: u32, sp1: u32, comb: $crate::In<f32>, sc0: u32, sc1: u32, sc2: u32, y: $crate::Out<f32>, d: u32, hc: u32,
        n: u32 }

    // ---- gated residual ----
    // inject null at the mixer after the last layer, whose rows then have no scales
    gated_residual_down [gated_residual_down_r1, gated_residual_down_r8] {
        x: $crate::In<f32>, norm: $crate::In<$crate::F16>, down: $crate::In<$crate::F16>,
        inject: $crate::Maybe<$crate::F16>, y: $crate::Out<f32>, d: u32, rank: u32, nt: u32, eps: f32 }
    gated_residual_up [gated_residual_up_r1, gated_residual_up_r8] {
        x: $crate::In<f32>, norm: $crate::In<$crate::F16>, up: $crate::In<$crate::F16>, low: $crate::In<f32>,
        y: $crate::Out<f32>, d: u32, rank: u32, nt: u32, row: u32 }
    gated_residual_write [gated_residual_write] {
        x: $crate::In<f32>, reads: $crate::In<f32>, out: $crate::In<f32>, y: $crate::Out<f32>, d: u32, row: u32 }
    gated_residual_wide [gated_residual_wide] {
        x: $crate::In<f32>, norm: $crate::In<$crate::F16>, reads: $crate::In<f32>, y: $crate::Out<$crate::F16>, d: u32,
        row: u32 }
    gated_residual_low [gated_residual_low] { x: $crate::In<f32>, y: $crate::Out<$crate::F16>, rank: u32 }
    gated_residual_gates [gated_residual_gates] {
        x: $crate::In<f32>, norm: $crate::In<$crate::F16>, gates: $crate::In<f32>, reads: $crate::In<f32>,
        y: $crate::Out<f32>, d: u32, row: u32 }

    // ---- n-gram embedding ----
    ngram_gates [ngram_gates] {
        x: $crate::In<f32>, key: $crate::In<f32>, value: $crate::In<f32>, query_norm: $crate::In<f32>,
        key_norm: $crate::In<f32>, y: $crate::Out<f32>, d: u32, s_key: u32, s_value: u32, eps: f32 }
    ngram_conv [ngram_conv] {
        x: $crate::In<f32>, win: $crate::In<f32>, conv: $crate::In<$crate::F16>, norm: $crate::In<f32>,
        y: $crate::Out<f32>, d: u32, s_position: u32, s_value: u32, s_token: u32 }

    // ---- KDA ----
    kda_conv_f32 [kda_conv_f32] {
        qkv: $crate::In<f32>, state: $crate::In<f32>, w: $crate::In<f32>, y: $crate::Out<f32>, ch: u32 }
    kda_conv_f16 [kda_conv_f16] {
        qkv: $crate::In<$crate::F16>, state: $crate::In<f32>, w: $crate::In<f32>, y: $crate::Out<f32>, ch: u32 }
    kda_conv_win [kda_conv_win] { win: $crate::In<f32>, w: $crate::In<f32>, y: $crate::Out<f32>, ch: u32 }
    // both kda_keep_*: the three positions from `end`, the state's below 3 (state read only when end < 3), q|k|v's
    // from 3 on (qkv read only when end > 0)
    kda_keep_f32 [kda_keep_f32] {
        qkv: $crate::In<f32>, state: $crate::In<f32>, y: $crate::Out<f32>, ch: u32, end: u32 }
    kda_keep_f16 [kda_keep_f16] {
        qkv: $crate::In<$crate::F16>, state: $crate::In<f32>, y: $crate::Out<f32>, ch: u32, end: u32 }
    // state only read: the states after the rows go to `out`, past the scores
    gdn_scan [gdn_scan] {
        q: $crate::In<f32>, k: $crate::In<f32>, v: $crate::In<f32>, g: $crate::In<f32>, beta: $crate::In<f32>,
        state: $crate::In<f32>, out: $crate::Out<f32>, heads: u32, rows: u32, sq1: u32, sq2: u32, sv1: u32, sv2: u32,
        sb1: u32, sb2: u32, scale: f32, kslots: u32 }
    gdn_gate [gdn_gate] {
        x: $crate::In<f32>, dt_bias: $crate::In<f32>, a: $crate::In<f32>, b: $crate::In<f32>, y: $crate::Out<f32>,
        heads: u32, rows: u32, head_dim: u32, x_stride: u32, b_stride: u32 }
    // planes written only for an entry of more than one row (its rows but the last)
    kda_scan [kda_scan] {
        q: $crate::In<f32>, k: $crate::In<f32>, v: $crate::In<f32>, g: $crate::In<f32>, beta: $crate::In<f32>,
        state: $crate::InOut<f32>, planes: $crate::Out<f32>, scores: $crate::Out<f32>, desc: $crate::In<i32>,
        n_head: u32, lane_stride: u32, scale: f32, v_stride: u32 }
    kda_scan_mutant [kda_scan_mutant] {
        q: $crate::In<f32>, k: $crate::In<f32>, v: $crate::In<f32>, g: $crate::In<f32>, beta: $crate::In<f32>,
        state: $crate::InOut<f32>, planes: $crate::Out<f32>, scores: $crate::Out<f32>, desc: $crate::In<i32>,
        n_head: u32, lane_stride: u32, scale: f32, v_stride: u32, variant: u32 }
    kda_win [kda_win] {
        conv_in: $crate::Out<u32>, qkv: $crate::In<u32>, win: $crate::In<u32>, desc: $crate::In<i32>, rows: u32,
        chans: u32, d_conv: u32, entries: u32 }
    // state written and planes read only with `restore`
    kda_put [kda_put] {
        win: $crate::Out<u32>, state: $crate::Out<u32>, planes: $crate::In<u32>, conv_in: $crate::In<u32>,
        desc: $crate::In<i32>, chans: u32, d_conv: u32, state_len: u32, restore: u32 }

    // ---- MoE ----
    moe_router [moe_router_ids, moe_router_w] {
        logits: $crate::In<f32>, bias: $crate::In<f32>, out: $crate::Out<u32>, n_used: u32, clamp: f32, scale: f32 }
    // s: the shared expert, null for none
    moe_combine [moe_combine] {
        d: $crate::In<f32>, w: $crate::In<f32>, s: $crate::Maybe<f32>, y: $crate::Out<f32>, n_embd: u32, n_used: u32,
        n: u32 }
    softmax_router [softmax_router] {
        logits: $crate::In<f32>, ids: $crate::Out<i32>, w: $crate::Out<f32>, row: u32, n_used: u32 }
    moe_combine_gated [moe_combine_gated] {
        d: $crate::In<f32>, w: $crate::In<f32>, s: $crate::In<f32>, gate: $crate::In<f32>, y: $crate::Out<f32>,
        n_embd: u32, n_used: u32, n: u32, row: u32 }

    // ---- DSA: the selection's expansion, the indexer's keys, the sparse attention ----
    // cbase: the queries' slot bases, null for none; tail_i and tail_f (a query's own kpool - 1 slots) read only when
    // kpool > 1
    sel_expand [sel_expand_cells, sel_expand_mask, sel_expand_valid] {
        sel: $crate::In<i32>, pc_i: $crate::In<i32>, cbase: $crate::Maybe<f32>, pc_f: $crate::In<f32>,
        tail_i: $crate::In<i32>, tail_f: $crate::In<f32>, pos: $crate::In<f32>, out: $crate::Out<u32>, select_k: u32,
        kpool: u32 }
    indexer_pool [indexer_pool] {
        key: $crate::In<$crate::F16>, gate: $crate::In<$crate::F16>, row: u32, ape: $crate::In<f32>,
        cells: $crate::In<i32>, y: $crate::Out<f32>, hd: u32, n: u32 }
    sparse_attn [sparse_attn] {
        out: $crate::Out<f32>, q: $crate::In<f32>, kv: $crate::In<u16>, cells: $crate::In<i32>, mask: $crate::In<f32>,
        n_sel: i32, n_head: i32, n_tok: i32, scale: f32 }
    sparse_attn_wmma [sparse_attn_wmma] {
        out: $crate::Out<f32>, q16: $crate::In<u16>, kv: $crate::In<u16>, cells: $crate::In<i32>,
        mask: $crate::In<f32>, n_sel: i32, scale: f32 }
    sparse_attn_part [sparse_attn_part] {
        q: $crate::In<f32>, kv: $crate::In<$crate::F16>, cells: $crate::In<i32>, mask: $crate::In<f32>,
        part: $crate::Out<f32>, n_sel: u32, pieces: u32, scale: f32 }
    sparse_attn_fold [sparse_attn_fold] {
        part: $crate::In<f32>, out: $crate::Out<f32>, pieces: u32, n_tok: u32 }

    // ---- Qwen4's sparse attention: queries and keys, the blocks' keys and scores, the attention ----
    rms_norm_rope [rms_norm_rope] {
        x: $crate::In<f32>, w: $crate::In<f32>, rates: $crate::In<f32>, pos: $crate::In<f32>, y: $crate::Out<f32>,
        ncols: u32, nheads: u32, pairs: u32, s_head: u32, s_row: u32, eps: f32 }
    rows_mean [rows_mean] {
        x: $crate::In<$crate::F16>, cells: $crate::In<i32>, y: $crate::Out<f32>, row: u32, ncols: u32, n: u32 }
    block_scores [block_scores] {
        q: $crate::In<f32>, cache: $crate::In<u16>, pos: $crate::In<f32>, out: $crate::Out<f32>, p: u32, t: u32,
        pbase: $crate::In<u32>, nq: u32 }
    sparse_attn_kv [sparse_attn_kv] {
        q: $crate::In<f32>, gate: $crate::In<f32>, k: $crate::In<$crate::F16>, v: $crate::In<$crate::F16>,
        cells: $crate::In<i32>, mask: $crate::In<f32>, out: $crate::Out<f32>, n_sel: u32, s_head: u32, s_row: u32 }
    sparse_attn_kv_part [sparse_attn_kv_part] {
        q: $crate::In<f32>, k: $crate::In<$crate::F16>, v: $crate::In<$crate::F16>, cells: $crate::In<i32>,
        mask: $crate::In<f32>, part: $crate::Out<f32>, n_sel: u32, pieces: u32 }
    sparse_attn_kv_fold [sparse_attn_kv_fold] {
        part: $crate::In<f32>, gate: $crate::In<f32>, out: $crate::Out<f32>, pieces: u32, s_head: u32, s_row: u32 }

    // ---- the lightning indexer and its top-k ----
    lid_scores [lid_scores] {
        q: $crate::In<f32>, cache: $crate::In<u16>, w: $crate::In<f32>, pos: $crate::In<f32>, out: $crate::Out<f32>,
        p: u32, variant: u32, pbase: $crate::In<u32> }
    lid_wmma [lid_wmma] {
        q: $crate::In<f32>, cache: $crate::In<u16>, w: $crate::In<f32>, pos: $crate::In<f32>, out: $crate::Out<f32>,
        p: u32, t: u32, pbase: $crate::In<u32>, nq: u32 }
    // sel written at one split or by ggml's network (up to 1,024 pools without force_rank), cand otherwise (null at one
    // split)
    lid_select [lid_select] {
        q: $crate::In<f32>, cache: $crate::In<u16>, w: $crate::In<f32>, pos: $crate::In<f32>, p: u32, k_sel: u32,
        splits: u32, force_rank: u32, sel: $crate::Out<i32>, cand: $crate::MaybeOut<u64> }
    topk_bitonic [topk_bitonic] { scores: $crate::In<f32>, p: u32, k: u32, sel: $crate::Out<i32> }
    topk_merge [topk_merge] { cand: $crate::In<u64>, splits: u32, k: u32, sel: $crate::Out<i32> }
    topk_radix [topk_radix] {
        scores: $crate::In<f32>, pos: $crate::In<f32>, p: u32, k: u32, sel: $crate::Out<i32> }
    } };
}

/// Symbols outside the kernel list. The runtime checks them by name only. Probes and controls use hand-written
/// arguments. Nothing launches `shadow_cmp`. The row-major `exl3_dequant` is for testing. The runtime's
/// `exl3_dequant` operation (`crates/runtime/src/ops/exl3.rs`) launches the listed `exl3_dequant_t`.
pub const LEGACY: &[&str] = &[
    "vadd", "vadd_mutant", "expf_probe", "expf_probe_fast", "wmma_probe_qk", "wmma_probe_pv", "lds_probe", "lds_echo",
    "topk_ggml_argsort", "topk_ggml_argsort_mutant", "topk_rank_sort", "topk_compact", "topk_stream",
    "exl3_gemv_spike2", "exl3_gemv_spike3", "exl3_dequant", "shadow_cmp",
];
