//! The moe builders: the router, the EXL3 expert stacks at prefill (one stack at a time, or the routed FFN in two
//! halves) and the combine. Their launches are ops.rs's.

use super::{fits, ins};
use super::weights::{same_recording, Exl3Dims, Exl3Stack};
use crate::lk::{DstEff, Eff, Lk};
use crate::rec::{Desc, Out, Rec, Recording, Tn};
use crate::tensor::Ty;

/// An EXL3 expert stack at prefill: x F32 [in, 1 or n_used, nt] (one input per token, or per slot), ids I32
/// [n_used, nt], into F32 [out, n_used, nt] -- every slot through its own expert, y = H(H(x ⊙ suh)/√128 · W_hat)/√128 ⊙
/// svh, with the route, the input rotation (in the gather), the grouped GEMM with the trellis decoded inside it and the
/// output rotation (in its epilogue) in `exl3_moe_gemm2` (`v2`: K 2 or 3) or `exl3_moe_gemm` (K 2 to 5). The route's
/// metadata and the fp16 rows in expert order are scratch srcs.
pub unsafe fn exl3_moe_gemm(ctx: &Rec, x: Tn, ids: Tn, w: Exl3Stack, v2: bool) -> Result<Tn, String> {
    use inspiral_kernel_abi::exl3_moe_gemm::{meta_ints, KS, MAX_EXPERTS, MAX_INF};
    let [trellis, suh, svh] = w.tensors(ctx, "moe::exl3_moe_gemm")?;
    let (Exl3Dims { kts, nts, .. }, experts) = (w.dims(), w.experts());
    let (dx, dids) = (ctx.d(x), ctx.d(ids));
    let (n_used, nt) = (dids.ne[0], dids.ne[1]);
    let slots = n_used * nt;
    let x_div = if dx.ne[1] == 1 { n_used } else { 1 };
    let ok = dx.ty == Ty::F32 && dx.ne[0] == 16 * kts && (dx.ne[1] == 1 || dx.ne[1] == n_used) && dx.ne[2] == nt
        && dids.ty == Ty::I32 && kts % KS as i64 == 0 && nts % 8 == 0 && 16 * kts <= MAX_INF as i64
        && (1..=MAX_EXPERTS as i64).contains(&experts) && slots < 1 << 16
        && dx.contiguous() && dids.contiguous();
    if !ok { return Err(format!("moe::exl3_moe_gemm: x F32 [in, 1|n_used, nt], ids I32 [n_used, nt], contiguous; {slots} slots, {experts} experts")); }
    let meta = ctx.leaf(Ty::I32, &[meta_ints(fits(slots)?, fits(experts)?) as i64])?;
    let a16 = ctx.leaf(Ty::F16, &[slots * 16 * kts])?;
    let src = [(x, Eff::In), (trellis, Eff::In), (ids, Eff::In), (meta, Eff::Scratch), (a16, Eff::Scratch),
               (suh, Eff::In), (svh, Eff::In)];
    ctx.node(Lk::Exl3MoeGemm { x_div: fits(x_div)?, v2 }, Ty::F32, &[16 * nts, n_used, nt], &src,
             Out::New, DstEff::Full, "exl3_moe")
}

/// ggml's fused top-k routing as a Rust kernel, bit for bit (`kernels::moe_router`): logits F32 [EXPERTS, rows]
/// contiguous, bias F32 `[EXPERTS]`; out the chosen experts, I32 [n_used, rows] (`ids`), or their weights,
/// F32 [1, n_used, rows]; both contiguous.
pub unsafe fn moe_router(ctx: &Rec, logits: Tn, bias: Tn, n_used: i64, clamp: f32, scale: f32, ids: bool)
                         -> Result<Tn, String> {
    use inspiral_kernel_abi::moe_router::EXPERTS;
    let t = ctx.d(logits);
    let dbias = ctx.d(bias);
    let rows = t.ne[1] * t.ne[2] * t.ne[3];
    let ok = t.ty == Ty::F32 && t.contiguous() && t.ne[0] == EXPERTS as i64
        && dbias.ty == Ty::F32 && dbias.contiguous() && dbias.nelements() == EXPERTS as i64
        && (1..=32).contains(&n_used);
    if !ok { return Err(format!("moe::moe_router: logits F32 [{EXPERTS}, rows] and bias F32 [{EXPERTS}], contiguous; 1 to 32 used")); }
    let (ty, ne) = if ids { (Ty::I32, [n_used, rows, 1, 1]) } else { (Ty::F32, [1, n_used, rows, 1]) };
    ctx.node(Lk::MoeRouter { n_used: fits(n_used)?, clamp, scale }, ty, &ne, &ins(&[logits, bias]), Out::New,
             DstEff::Full, if ids { "moe_router_ids" } else { "moe_router_w" })
}

/// The experts' outputs d F32 [n_embd, n_used, rows] times their weights w F32 [1, n_used, rows], summed in order, plus
/// the shared expert s F32 [n_embd, rows], as one Rust kernel, bit for bit with ggml's mul, add chain and add
/// (`kernels::moe_combine`). All contiguous; y F32 [n_embd, rows].
pub unsafe fn moe_combine(ctx: &Rec, d: Tn, w: Tn, s: Tn) -> Result<Tn, String> {
    let t = ctx.d(d);
    let (dw, ds) = (ctx.d(w), ctx.d(s));
    let (n_embd, n_used, rows) = (t.ne[0], t.ne[1], t.ne[2] * t.ne[3]);
    let f32_contig = |x: Tn| { let x = ctx.d(x); x.ty == Ty::F32 && x.contiguous() };
    let ok = f32_contig(d) && f32_contig(w) && dw.nelements() == n_used * rows
        && f32_contig(s) && ds.nelements() == n_embd * rows;
    if !ok { return Err(format!("moe::moe_combine: d F32 [{n_embd}, {n_used}, {rows}], w F32 [{n_used}, {rows}], s F32 [{n_embd}, {rows}], contiguous")); }
    ctx.node(Lk::MoeCombine, Ty::F32, &[n_embd, rows, 1, 1], &ins(&[d, w, s]), Out::New, DstEff::Full, "moe_combine")
}

/// Whether a layer's routed experts are of the form that `exl3_moe_gu` and `exl3_moe_down` are for: the stacks' K 2 or
/// 3 (gate's and up's the same, and none a half rate), and gate and up's outputs together exactly the down output's
/// size (2·inter = d_model), so the down node can run in place on them. The sizes that a kernel bounds are not asked
/// here: the builders and the launchers refuse those.
pub fn exl3_moe_ffn_fits(gate: &Desc, up: &Desc, down: &Desc) -> bool {
    let whole = |t: &Desc| t.ne[0] % 16 == 0 && (2..=3).contains(&(t.ne[0] / 16));
    whole(gate) && gate.ne[0] == up.ne[0] && whole(down) && gate.ne[1..] == up.ne[1..]
        && down.ne[2] == gate.ne[1] && 2 * gate.ne[1] == down.ne[1] && down.ne[3] == gate.ne[3]
}

/// `exl3_moe_gu`'s output: its node, the ids it routed, the route's metadata and the gather's fp16 rows it made for
/// `exl3_moe_down` to reuse, and the experts it routed over, which exl3_moe_down's stack must have. Its fields are
/// private to this file, where exl3_moe_gu alone makes one: a Gu is that builder's node, which exl3_moe_down takes
/// without asking the node how it was made.
///
/// exl3_moe_down writes its output over the node, so a Gu is used up by it:
///
/// ```
/// # use inspiral_runtime::ops::{moe::{exl3_moe_down, Gu}, weights::Exl3Stack};
/// # use inspiral_runtime::rec::{Rec, Tn};
/// unsafe fn down(r: &Rec, gu: Gu, w: Exl3Stack) -> Result<[Tn; 1], String> {
///     unsafe { Ok([exl3_moe_down(r, gu, w, 10.0)?]) }
/// }
/// ```
///
/// A second one would read what the first left there:
///
/// ```compile_fail,E0382
/// # use inspiral_runtime::ops::{moe::{exl3_moe_down, Gu}, weights::Exl3Stack};
/// # use inspiral_runtime::rec::{Rec, Tn};
/// unsafe fn down(r: &Rec, gu: Gu, w: Exl3Stack) -> Result<[Tn; 2], String> {
///     unsafe { Ok([exl3_moe_down(r, gu, w, 10.0)?, exl3_moe_down(r, gu, w, 10.0)?]) }
/// }
/// ```
#[must_use = "exl3_moe_down makes the experts' output of it"]
pub struct Gu {
    gu: Tn,
    ids: Tn,
    meta: Tn,
    a16: Tn,
    /// The gate and up stacks' experts: `ne[3]` of gate's trellis, the node's source 2.
    experts: i64,
    of: Recording,
}

impl Gu {
    /// The node: F32 [2·inter, n_used, nt].
    pub fn gu(&self) -> Tn { self.gu }

    /// The route's metadata, which exl3_moe_gu writes and exl3_moe_down reads.
    pub fn meta(&self) -> Tn { self.meta }

    /// The gathered fp16 rows, scratch to both, a slot's as wide as the wider of their inputs.
    pub fn a16(&self) -> Tn { self.a16 }
}

/// The routed FFN's first half (`kernels::exl3_moe_gu`): x F32 [d_model, 1, nt] and ids I32 [n_used, nt] through gate
/// and up, F32 [2·inter, n_used, nt] holding gate's rows then up's, each in expert order. The route's metadata and the
/// gather's fp16 rows are its srcs 8 and 9, which `exl3_moe_down` reuses: the Gu holds them.
pub unsafe fn exl3_moe_gu(ctx: &Rec, x: Tn, ids: Tn, gate: Exl3Stack, up: Exl3Stack) -> Result<Gu, String> {
    use inspiral_kernel_abi::exl3_moe_gemm::{meta_ints, KS, MAX_EXPERTS, MAX_INF};
    let (Exl3Dims { kts, nts, .. }, experts) = (gate.dims(), gate.experts());
    let alike = up.dims() == gate.dims() && up.experts() == experts;
    let (gate, up) = (gate.tensors(ctx, "moe::exl3_moe_gu")?, up.tensors(ctx, "moe::exl3_moe_gu")?);
    let (dx, dids) = (ctx.d(x), ctx.d(ids));
    let (n_used, nt) = (dids.ne[0], dids.ne[1]);
    let slots = n_used * nt;
    let ok = dx.ty == Ty::F32 && dx.ne[0] == 16 * kts && dx.ne[1] == 1 && dx.ne[2] == nt && dx.contiguous()
        && dids.ty == Ty::I32 && dids.contiguous() && kts % KS as i64 == 0 && nts % 16 == 0
        && 16 * kts <= MAX_INF as i64 && (1..=MAX_EXPERTS as i64).contains(&experts) && slots < 1 << 16 && alike;
    if !ok { return Err(format!("moe::exl3_moe_gu: x F32 [in, 1, nt], ids I32 [n_used, nt], gate and up stacks alike, contiguous; {slots} slots")); }
    let meta = ctx.leaf(Ty::I32, &[meta_ints(fits(slots)?, fits(experts)?) as i64])?;
    // rows of gate and up's inputs here and of down's in exl3_moe_down, which are as wide as their outputs
    let a16 = ctx.leaf(Ty::F16, &[slots * 16 * kts.max(nts)])?;
    let src = [(x, Eff::In), (ids, Eff::In), (gate[0], Eff::In), (up[0], Eff::In), (gate[1], Eff::In), (up[1], Eff::In),
               (gate[2], Eff::In), (up[2], Eff::In), (meta, Eff::Out), (a16, Eff::Scratch)];
    let gu = ctx.node(Lk::Exl3MoeGu { n_used: fits(n_used)? }, Ty::F32, &[2 * 16 * nts, n_used, nt], &src, Out::New,
                      DstEff::Full, "exl3_moe_gu")?;
    Ok(Gu { gu, ids, meta, a16, experts, of: ctx.recording() })
}

/// The routed FFN's second half (`kernels::exl3_moe_down`) on `exl3_moe_gu`'s output `gu`: the clamped SwiGLU (`limit`)
/// and the down projection, F32 [d_model, n_used, nt] in slot order, in place on gu (a view of it, as ggml's in-place
/// ops are, so it has gu's memory: the activation reads gu whole before the GEMM writes). The ids are gu's.
pub unsafe fn exl3_moe_down(ctx: &Rec, gu: Gu, down: Exl3Stack, limit: f32) -> Result<Tn, String> {
    same_recording(ctx, gu.of, "moe::exl3_moe_down")?;
    let (Exl3Dims { kts, nts, .. }, experts) = (down.dims(), down.experts());
    let down = down.tensors(ctx, "moe::exl3_moe_down")?;
    let (gu, ids, meta, a16, gu_experts) = (gu.gu(), gu.ids, gu.meta(), gu.a16(), gu.experts);
    let dgu = ctx.d(gu);
    if gu_experts != experts || dgu.ne[0] != 16 * nts || dgu.ne[0] != 2 * 16 * kts {
        return Err(format!("moe::exl3_moe_down: 2·inter = d_model, a stack of gu's {gu_experts} experts; {kts} x {nts} tiles, {experts} experts"));
    }
    let src = [(gu, Eff::InOut), (ids, Eff::In), (down[0], Eff::In), (down[1], Eff::In), (down[2], Eff::In),
               (meta, Eff::In), (a16, Eff::Scratch)];
    ctx.node(Lk::Exl3MoeDown { limit }, Ty::F32, &[16 * nts, dgu.ne[1], dgu.ne[2]], &src, Out::Within(0),
             DstEff::Full, "exl3_moe_down")
}
