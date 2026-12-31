//! The kda builders: the KDA layers' gates, convolution and prefill scan, and for the batched decode the lanes'
//! windows, scan and stores (`kda_win`, `kda_scan`, `kda_put`), which share one descriptor. Gated DeltaNet's layers
//! take the same but for their gates (`gdn_gate`). Their launches are ops.rs's.

use super::{fits, ins, product, row_stride};
use crate::lk::{DstEff, Eff, Lk};
use crate::rec::{Desc, Ext, Out, Rec, Tn};
use crate::tensor::Ty;

/// KDA's two gates as one Rust kernel, bit for bit (`kernels::kda_gate`). The decay gate: ggml's add(dt_bias), mul(a),
/// scale(−1), sigmoid and scale(lower) of x, F32 [d_inner, rows] contiguous (f_b's output), dt_bias F32 `[d_inner]`,
/// a F32 `[n_head]` (−exp(A_log)). Beta: ggml's sigmoid of b, F32 [n_head, rows] at any row stride (fgb's beta columns,
/// read in place). y F32 [d_inner · rows + n_head · rows]: the decay gate, then beta, each viewed out by the caller.
pub unsafe fn kda_gate(ctx: &Rec, x: Tn, dt_bias: Tn, a: Tn, b: Tn, head_dim: i64, lower: f32) -> Result<Tn, String> {
    let (t, da, ddt_bias) = (ctx.d(x), ctx.d(a), ctx.d(dt_bias));
    let d_inner = t.ne[0];
    let (n_head, rows) = (da.nelements(), t.ne[1] * t.ne[2] * t.ne[3]);
    let f32_contig = |t: Tn| { let t = ctx.d(t); t.ty == Ty::F32 && t.contiguous() };
    let bt = ctx.d(b);
    let ok = f32_contig(x) && f32_contig(dt_bias) && f32_contig(a) && ddt_bias.nelements() == d_inner
        && head_dim > 0 && head_dim * n_head == d_inner
        && bt.ty == Ty::F32 && bt.ne[0] == n_head && bt.ne[1] * bt.ne[2] * bt.ne[3] == rows && bt.nb[0] == 4
        && bt.nb[1] % 4 == 0 && (rows == 1 || (bt.ne[2] * bt.ne[3] == 1));
    if !ok { return Err(format!("kda::kda_gate: x F32 [{d_inner}, rows] contiguous, dt_bias F32 [{d_inner}], a F32 [{n_head}] with {n_head} x {head_dim} = {d_inner}, b F32 [{n_head}, rows] at a row stride")); }
    ctx.node(Lk::KdaGate { head_dim: fits(head_dim)?, lower }, Ty::F32, &[(d_inner + n_head) * rows, 1, 1, 1],
             &ins(&[x, dt_bias, a, b]), Out::New, DstEff::Full, "kda_gate")
}

/// Gated DeltaNet's two gates as one kernel (`kernels::gdn_gate`), in the form that `gdn_scan` and `kda_scan` read. x
/// F32 [heads, rows], `a · x` of the layer, and b F32 [heads, rows], `b · x`, each with its rows at one stride (so both
/// may be columns of one product); dt_bias F32 `[heads]`; a F32 `[heads]`, −exp(A_log). y F32
/// [(head_dim + 1) · heads · rows]: the decay gate `a · softplus(x + dt_bias)`, [head_dim, heads, rows], the same value
/// for each channel of a head, then beta, `sigmoid(b)`, [heads, rows], each viewed out by the caller.
pub fn gdn_gate(ctx: &Rec, x: Tn, dt_bias: Tn, a: Tn, b: Tn, head_dim: i64) -> Result<Tn, String> {
    let (dx, db) = (ctx.d(x), ctx.d(b));
    let heads = dx.ne[0];
    let rows: i64 = product(&dx.ne[1..])?;
    // rows of `heads` floats, `rows` of them, at one stride and none within another
    let at_a_stride = |t: &Desc| row_stride(t.ty, &t.ne, &t.nb).is_some_and(|s| i64::from(s) >= heads)
        && t.ne[0] == heads && product(&t.ne[1..]) == Ok(rows);
    let vec = |v: Tn| { let v = ctx.d(v); v.ty == Ty::F32 && v.contiguous() && v.nelements() == heads };
    let per_head = head_dim.checked_add(1).filter(|_| head_dim > 0);
    let all = per_head.and_then(|n| product::<u32>(&[n, heads, rows]).ok()).filter(|&n| n > 0);
    let (Some(all), true) = (all, at_a_stride(&dx) && at_a_stride(&db) && vec(dt_bias) && vec(a)) else {
        return Err(format!("kda::gdn_gate: x and b F32 [heads, rows], their rows at one stride of whole floats, \
                            dt_bias and a F32 [heads] contiguous, heads of {head_dim} >= 1, (head_dim + 1) heads rows \
                            a u32 above 0; got {dx:?}, {db:?}"));
    };
    // SAFETY: the launch goes over `rows` rows of `heads` floats of x and of b, which have that many, each at the
    // stride they lie at, over `heads` floats of dt_bias and of a, and writes `head_dim + 1` floats for each head of
    // each row, which the output has: their count fits the 32 bits that the kernel counts in
    unsafe {
        ctx.node(Lk::GdnGate { head_dim: fits(head_dim)? }, Ty::F32, &[i64::from(all)], &ins(&[x, dt_bias, a, b]),
                 Out::New, DstEff::Full, "gdn_gate")
    }
}

/// The KDA prefill scan as a Rust kernel, ggml's `gated_delta_net` (its tiled kernel) bit for bit, in its packed output
/// layout (`kernels::gdn_scan`): q, k, v F32 [128, heads, rows] with contiguous rows (q and k at one stride), the gate
/// F32 [128, heads, rows] and beta F32 [1, heads, rows] contiguous, the state F32 [128, 128, heads];
/// y F32 [128 · heads, rows + K · 128] (scores, then K states).
#[allow(clippy::too_many_arguments)]
pub unsafe fn gdn_scan(ctx: &Rec, q: Tn, k: Tn, v: Tn, g: Tn, beta: Tn, state: Tn, kslots: i64) -> Result<Tn, String> {
    let (dq, dk, dv, dstate) = (ctx.d(q), ctx.d(k), ctx.d(v), ctx.d(state));
    let (s, heads, rows) = (dv.ne[0], dv.ne[1], dv.ne[2]);
    let f32_rows = |t: Tn| {
        let t = ctx.d(t);
        t.ty == Ty::F32 && t.nb[0] == 4 && t.nb[1..].iter().all(|&nb| nb % 4 == 0)
    };
    let contig = |t: Tn, ne0: i64| {
        let t = ctx.d(t);
        t.ty == Ty::F32 && t.contiguous() && t.ne[0] == ne0 && t.nelements() == ne0 * heads * rows
    };
    let ok = s == 128 && dv.ne[3] == 1 && kslots >= 1 && f32_rows(q) && f32_rows(k) && f32_rows(v)
        && dq.nb[1] == dk.nb[1] && dq.nb[2] == dk.nb[2]
        && [q, k].iter().all(|&t| { let t = ctx.d(t); t.ne[0] == s && t.ne[1] == heads && t.ne[2] == rows })
        && contig(g, s) && contig(beta, 1) && dstate.ty == Ty::F32 && dstate.contiguous()
        && dstate.nelements() == s * s * heads;
    if !ok { return Err(format!("kda::gdn_scan: q, k, v F32 [128, H, rows], gate [128, H, rows] and beta [1, H, rows] contiguous, state [128, 128, H]; got v [{s}, {heads}, {rows}]")); }
    ctx.node(Lk::GdnScan { kslots: fits(kslots)? }, Ty::F32, &[s * heads, rows + kslots * s, 1, 1],
             &ins(&[q, k, v, g, beta, state]), Out::New, DstEff::Full, "gdn_scan")
}

/// The convolution over the windows that `kda_win` gathered (`kernels::kda_conv_win`), ggml's `ssm_conv` + silu on
/// one-token sequences bit for bit. win F32 [4, ch, rows] contiguous, w F32 [4, ch]; y F32 [ch, rows].
pub unsafe fn kda_conv_win(ctx: &Rec, win: Tn, w: Tn) -> Result<Tn, String> {
    use inspiral_kernel_abi::kda_conv::D_CONV;
    let (dwin, dw) = (ctx.d(win), ctx.d(w));
    let (ch, rows) = (dwin.ne[1], dwin.ne[2]);
    let f32_contig = |t: Tn| { let t = ctx.d(t); t.ty == Ty::F32 && t.contiguous() };
    let ok = f32_contig(win) && dwin.ne[0] == D_CONV as i64 && dwin.ne[3] == 1 && f32_contig(w)
        && dw.ne[0] == D_CONV as i64 && dw.nelements() == D_CONV as i64 * ch;
    if !ok {
        return Err(format!("kda::kda_conv_win: win F32 [{D_CONV}, ch, rows] contiguous, w F32 [{D_CONV}, ch]; win {:?}",
                           dwin.ne));
    }
    ctx.node(Lk::KdaConvWin, Ty::F32, &[ch, rows, 1, 1], &ins(&[win, w]), Out::New, DstEff::Full, "kda_conv_win")
}

/// KDA's causal convolution and silu as one Rust kernel, bit for bit with ggml's concat, conv and silu
/// (`kernels::kda_conv`), its input window read in place: qkv [ch, rows] F32 or F16 contiguous, state F32 [3, ch],
/// w F32 [4, ch]; y F32 [ch, rows].
pub unsafe fn kda_conv(ctx: &Rec, qkv: Tn, state: Tn, w: Tn) -> Result<Tn, String> {
    use inspiral_kernel_abi::kda_conv::D_CONV;
    let (dqkv, dstate, dw) = (ctx.d(qkv), ctx.d(state), ctx.d(w));
    let (ch, rows) = (dqkv.ne[0], dqkv.ne[1] * dqkv.ne[2] * dqkv.ne[3]);
    let f32_contig = |t: Tn| { let t = ctx.d(t); t.ty == Ty::F32 && t.contiguous() };
    let ok = (dqkv.ty == Ty::F32 || dqkv.ty == Ty::F16) && dqkv.contiguous()
        && f32_contig(state) && dstate.nelements() == (D_CONV as i64 - 1) * ch && f32_contig(w)
        && dw.ne[0] == D_CONV as i64 && dw.nelements() == D_CONV as i64 * ch;
    if !ok { return Err(format!("kda::kda_conv: qkv [{ch}, rows] F32/F16 contiguous, state F32 [3, {ch}], w F32 [{D_CONV}, {ch}]")); }
    ctx.node(Lk::KdaConv, Ty::F32, &[ch, rows, 1, 1], &ins(&[qkv, state, w]), Out::New, DstEff::Full, "kda_conv")
}

/// The conv state to store after `kda_conv`, the three positions of its input window from `end` (`rows − slot`), F32
/// [3, ch, 1] as the cache holds it. `after` (the convolution's output) orders it after the convolution, which reads
/// the state this one's store overwrites.
pub unsafe fn kda_keep(ctx: &Rec, qkv: Tn, state: Tn, after: Tn, end: i64) -> Result<Tn, String> {
    let (dqkv, dstate) = (ctx.d(qkv), ctx.d(state));
    let (ch, rows) = (dqkv.ne[0], dqkv.ne[1] * dqkv.ne[2] * dqkv.ne[3]);
    let ok = (dqkv.ty == Ty::F32 || dqkv.ty == Ty::F16) && dqkv.contiguous()
        && dstate.ty == Ty::F32 && dstate.contiguous() && dstate.nelements() == 3 * ch
        && (0..=rows).contains(&end);
    if !ok { return Err(format!("kda::kda_keep: qkv [{ch}, {rows}], state F32 [3, {ch}], end {end} in 0..={rows}")); }
    let src = [(qkv, Eff::In), (state, Eff::In), (after, Eff::Order)];
    ctx.node(Lk::KdaKeep { end: fits(end)? }, Ty::F32, &[3, ch, 1, 1], &src, Out::New, DstEff::Full, "kda_keep")
}

/// A layer's KDA descriptor as a tensor: I32 `[4, 8]`, an entry a column -- (lane, first row, rows, first plane).
fn kda_desc_ok(desc: &Desc) -> bool {
    use inspiral_kernel_abi::kda_scan::{DESC, ENTRIES};
    desc.ty == Ty::I32 && desc.ne[0] == DESC as i64 && desc.ne[1] == ENTRIES as i64 && desc.contiguous()
}

/// The entries a node launches: at least one, at most the descriptor's eight.
fn kda_entries_ok(entries: u32) -> Result<(), String> {
    if (1..=inspiral_kernel_abi::kda_scan::ENTRIES as u32).contains(&entries) { Ok(()) } else { Err(format!("a KDA node of {entries} descriptor entries: 1 to 8")) }
}

/// `kda_win`: the convolution's input `[d_conv, chans, rows]` -- a one-token sequence per row -- from the rows' q|k|v
/// `[chans, rows]`, the lanes' windows `[d_conv - 1, chans, lanes]` and the descriptor.
/// The first `entries` entries are read; a row none of them names is not written.
///
/// # Safety
/// In every run, each of those entries of `desc` whose row count is not 0 names a lane of `win`: 0 <= lane < lanes. The
/// kernel reads the lane's window and does not check it. It takes no row past `rows`, whatever the entry says.
pub unsafe fn kda_win(ctx: &Rec, qkv: Tn, win: Tn, desc: Tn, entries: u32) -> Result<Tn, String> {
    kda_entries_ok(entries)?;
    let f = Ty::F32;
    let (dqkv, dwin, ddesc) = (ctx.d(qkv), ctx.d(win), ctx.d(desc));
    let ok = dqkv.ty == f && dwin.ty == f && dqkv.ne[2] == 1 && dqkv.ne[3] == 1 && dwin.ne[1] == dqkv.ne[0]
        && dwin.ne[0] >= 1 && kda_desc_ok(&ddesc) && dqkv.contiguous() && dwin.contiguous();
    if !ok { return Err("kda::kda_win: qkv F32 [chans, rows], win F32 [d_conv - 1, chans, lanes], desc I32 [4, 8], all contiguous".into()); }
    ctx.node(Lk::KdaWin { entries }, Ty::F32, &[dwin.ne[0] + 1, dqkv.ne[0], dqkv.ne[1]], &ins(&[qkv, win, desc]),
             Out::New, DstEff::Part, "kda_win")
}

/// `kda_scan`: the gated delta-net scan per lane, bit for bit ggml's scalar-column kernel. q, k, g `[S, H, rows]`
/// contiguous, v the same shape and possibly a view with its own row step, beta `[1, H, rows]`, `state` the lanes'
/// states (`S*S*H` elements a lane, updated in place), `planes` `S*S*H` elements a plane (the state after each row but
/// an entry's last), the descriptor. The scores `[S, H, rows]`. `variant` other than 0 launches `kda_scan_mutant`, the
/// scan with one site changed: a control that a test of the scan must catch. No lane, row or plane belongs to two
/// entries: their blocks would write it at once, and its values would not be defined.
///
/// # Safety
/// In every run, for each of the first `entries` entries of `desc`, (lane, row0, n, plane0), either n = 0 or:
/// - 0 <= lane < the lanes in `state`;
/// - 0 <= row0, 0 < n and row0 + n <= rows;
/// - with n > 1, 0 <= plane0 and plane0 + n − 1 <= the planes in `planes`.
///
/// The kernel reads and writes there and does not check any of it.
#[allow(clippy::too_many_arguments)]
pub unsafe fn kda_scan(ctx: &Rec, q: Tn, k: Tn, v: Tn, g: Tn, beta: Tn, state: Tn, planes: Tn, desc: Tn, entries: u32,
                       layer: u32, variant: u32) -> Result<Tn, String> {
    kda_entries_ok(entries)?;
    use inspiral_kernel_abi::kda_scan::HEAD_DIM;
    let f = Ty::F32;
    let (dq, dv, dbeta) = (ctx.d(q), ctx.d(v), ctx.d(beta));
    let (dstate, dplanes, ddesc) = (ctx.d(state), ctx.d(planes), ctx.d(desc));
    let (s, h, rows) = (dq.ne[0], dq.ne[1], dq.ne[2]);
    // a head's state for each head; 0 for no head, and where the product does not fit
    let whole = s.checked_mul(s).and_then(|n| n.checked_mul(h)).unwrap_or(0);
    let states = |t: &Desc| t.ty == f && whole > 0 && t.nelements() % whole == 0;
    let same = |t: Tn| {
        let t = ctx.d(t);
        t.ty == f && t.ne[0] == s && t.ne[1] == h && t.ne[2] == rows && t.ne[3] == 1
    };
    let ok = s == HEAD_DIM as i64 && same(q) && same(k) && same(v) && same(g)
        && [q, k, g, beta, state, planes].iter().all(|&t| ctx.d(t).contiguous())
        && dv.nb[0] == 4 && dv.nb[1] == 4 * s as usize && dv.nb[2] % 4 == 0
        && dbeta.ty == f && dbeta.nelements() == h * rows
        && states(&dstate) && states(&dplanes) && kda_desc_ok(&ddesc);
    if !ok {
        return Err(format!("kda::kda_scan: q, k, v, g F32 [{HEAD_DIM}, H >= 1, rows], beta H*rows, state and planes \
                            whole states of {HEAD_DIM}*{HEAD_DIM}*H, desc I32 [4, 8]"));
    }
    let src = [(q, Eff::In), (k, Eff::In), (v, Eff::In), (g, Eff::In), (beta, Eff::In), (state, Eff::InOut),
               (planes, Eff::OutPart), (desc, Eff::In)];
    ctx.node(Lk::KdaScan { entries, layer, variant }, Ty::F32, &[s, h, rows], &src, Out::New, DstEff::Part, "kda_scan")
}

/// `kda_put`: each entry's lane keeps its window as of the entry's last row, and with `restore` its state from that
/// row's plane (`abi::kda_put`). The node's own output is one unused element: it is built as a sink, a fresh one, or at
/// `sink`'s address (`Out::Into`: for a plan that restores lanes, whose sink is a persistent tensor). No lane belongs
/// to two entries, as in `kda_scan`.
///
/// # Safety
/// In every run, for each of the first `entries` entries of `desc`, (lane, row0, n, plane0), either n = 0 or:
/// - 0 <= lane < the lanes in `win`;
/// - 0 <= row0 + n − 1 < the rows of `conv_in`;
/// - with `restore`, also lane < the states in `state`, and 0 <= plane0 + n − 1 < the planes in `planes`, both of
///   `state_len` elements each.
///
/// The kernel reads and writes there and does not check any of it.
#[allow(clippy::too_many_arguments)]
pub unsafe fn kda_put(ctx: &Rec, win: Tn, state: Tn, planes: Tn, conv_in: Tn, desc: Tn, entries: u32, state_len: u32,
                      restore: bool, sink: Option<&Ext>) -> Result<Tn, String> {
    kda_entries_ok(entries)?;
    let f = Ty::F32;
    let (dwin, dstate, dplanes) = (ctx.d(win), ctx.d(state), ctx.d(planes));
    let (dconv_in, ddesc) = (ctx.d(conv_in), ctx.d(desc));
    let ok = [win, state, planes, conv_in].iter().all(|&t| { let t = ctx.d(t); t.ty == f && t.contiguous() })
        && dconv_in.ne[0] == dwin.ne[0] + 1 && dconv_in.ne[1] == dwin.ne[1] && kda_desc_ok(&ddesc)
        && state_len > 0 && dstate.nelements() % state_len as i64 == 0
        && dplanes.nelements() % state_len as i64 == 0;
    if !ok { return Err("kda::kda_put: win [d_conv - 1, chans, lanes], conv_in [d_conv, chans, rows], state and planes whole states, desc I32 [4, 8]".into()); }
    // without `restore` the launch touches neither the state nor the planes: they order it (`Eff::Order`)
    let (state_eff, planes_eff) = if restore { (Eff::OutPart, Eff::In) } else { (Eff::Order, Eff::Order) };
    let src = [(win, Eff::OutPart), (state, state_eff), (planes, planes_eff), (conv_in, Eff::In), (desc, Eff::In)];
    ctx.node(Lk::KdaPut { entries, state_len, restore }, Ty::F32, &[1], &src, sink.map_or(Out::New, Out::Into),
             DstEff::Unwritten, "kda_put")
}
