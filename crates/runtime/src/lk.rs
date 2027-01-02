//! A launch as the recorder holds it: `Lk` is a launch typed, one variant per ops launch with its params as fields, and
//! writes them as the up to 48 bytes the launch reads by position (`Lk::params`); a builder's node takes both from its
//! Lk (rec.rs's `node`). ops.rs's builder table (`ops::lk::roundtrip`) holds every builder's node to its Lk. `Eff` and
//! `DstEff` are what a launch does to each of its sources and to its output, which its builder declares with the node
//! (rec.rs's `node`) and rec.rs's checks hold.
//! Pure: no ggml, no device, no unsafe.

use super::exec::PARAMS;
use super::ops::{self, LidParams, Lower};

/// A launch and its params: one variant per ops launch, its fields the params its builder writes, typed; the casts that
/// narrow a builder's i64 counts to u32 stay in the builders. A launch that two builders make, or one in two forms, is
/// one variant: Copy is what copy, cast (cast_f16's too), cont's fallback and sparse_attn_wmma's cast launch (their
/// launches do not differ; the node's Out and DstEff do), RmsNorm rms_norm's and rms_norm_gate's (the gate a third
/// source), MoeRouter both its forms (ids or weights, by the output's type), HcMixPart and HcMixFin hc_mix's two nodes
/// at decode. No `Eq`: some params are f32.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Lk {
    Exl3Dequant,
    Exl3Linear,
    /// how many slots share a row of x: n_used where one input serves a token's slots, else 1
    Exl3LinearIds { x_div: u32 },
    /// the table of Exl3LinearShared
    Exl3Share,
    /// `x_div` as Exl3LinearIds'
    Exl3LinearShared { x_div: u32 },
    /// which of the two scales are sources (pre in slot 1, post after it), and an F16 output
    Exl3Rot { pre: bool, post: bool, f16: bool },
    /// `x_div` as Exl3LinearIds'; `v2` exl3_moe_gemm2's GEMM, else exl3_moe_gemm's
    Exl3MoeGemm { x_div: u32, v2: bool },
    /// hc_mix's split-K pass, at decode (nt <= DEC_ROWS)
    HcMixPart,
    /// hc_mix's finish over HcMixPart's partials, with hc_mix's params
    HcMixFin { rms_eps: f32, eps: f32, iters: u32 },
    HcMix { rms_eps: f32, eps: f32, iters: u32 },
    Exl3Fold,
    Exl3FoldT,
    RmsNorm { eps: f32 },
    KdaGate { head_dim: u32, lower: f32 },
    L2Norm { eps: f32 },
    /// l2_norm with eps added to the sum
    L2NormAddEps { eps: f32 },
    LayerNorm { eps: f32 },
    RmsNormPair { eps: f32 },
    EmbedQ8,
    HcMean,
    Add,
    GatherRows,
    Sgemm,
    ToF16,
    Hgemm,
    Copy,
    SetRows,
    Scale { s: f32 },
    Mmv,
    Widen,
    /// each mask row serves `per_mask` rows of x
    SoftmaxRows { scale: f32, per_mask: u32 },
    Cont,
    ConcatRows,
    /// `mode` 0 the cells, 1 the mask, 2 visible
    SelExpand { mode: u32, kpool: u32 },
    /// the embedding in each branch of the gated residual's stream
    Spread,
    GatedResidualDown { eps: f32 },
    GatedResidualUp,
    GatedResidualWrite,
    /// a read whose products a library makes: the roots and the scales, then its three kernels around the products
    GatedResidualScales { eps: f32 },
    GatedResidualWide,
    GatedResidualLow,
    GatedResidualGates,
    NgramGates { eps: f32 },
    /// its tokens' windows `gathered`, or one row of them all
    NgramConv { gathered: bool },
    GdnGate { head_dim: u32 },
    GdnScan { kslots: u32 },
    IndexerPool,
    KdaConvWin,
    KdaConv,
    /// the window's three positions from `end`
    KdaKeep { end: u32 },
    HcPost,
    MoeRouter { n_used: u32, clamp: f32, scale: f32 },
    MoeCombine,
    SoftmaxRouter,
    MoeCombineGated,
    Swiglu { limit: f32 },
    DenseGemm,
    /// the weight [n, k] (NN), and f32 accumulation
    DenseGemmRb { nn: bool, f32acc: bool },
    /// the launch reads it as its x_div: x is one row a token
    Exl3MoeGu { n_used: u32 },
    Exl3MoeDown { limit: f32 },
    /// `layer` counts the launch (its note)
    SparseAttn { scale: f32, layer: u32 },
    SparseAttnWmma { scale: f32, layer: u32 },
    SparseAttnSplit { scale: f32, layer: u32 },
    RmsNormRope { eps: f32 },
    RowsMean,
    /// the best `k` of a slot's `blocks`, the queries scored in groups or each alone
    BlockChoice { k: u32, blocks: u32, grouped: bool },
    SparseAttnKv,
    SparseAttnKvSplit,
    KdaWin { entries: u32 },
    /// `variant` other than 0 is a test's mutant
    KdaScan { entries: u32, layer: u32, variant: u32 },
    KdaPut { entries: u32, state_len: u32, restore: bool },
    LidWmma(LidParams),
    Lid(LidParams),
}

/// `(ops::f, "f")`: a launch's ops fn with its name, spelled once.
macro_rules! lower {
    ($f:ident) => { (ops::$f as Lower, stringify!($f)) };
}

/// `w` little-endian from byte 0, then zeros: a builder's words.
fn words(w: &[u32]) -> [u8; PARAMS] {
    let mut p = [0; PARAMS];
    for (at, w) in p.as_chunks_mut::<4>().0.iter_mut().zip(w) {
        at.copy_from_slice(&w.to_le_bytes());
    }
    p
}

/// `b` from byte 0, then zeros.
fn bytes(b: &[u8]) -> [u8; PARAMS] {
    let mut p = [0; PARAMS];
    p[..b.len()].copy_from_slice(b);
    p
}

impl Lk {
    /// The ops fn of the node's launch: it makes the launch's steps from its tensors' descriptors (exec.rs).
    pub(crate) fn lower(&self) -> Lower { self.named().0 }

    /// The launch's name, its ops fn's: what the corpus and an Err name it by.
    pub fn name(&self) -> &'static str { self.named().1 }

    fn named(&self) -> (Lower, &'static str) {
        match self {
            Lk::Exl3Dequant => lower!(exl3_dequant),
            Lk::Exl3Linear => lower!(exl3_linear),
            Lk::Exl3LinearIds { .. } => lower!(exl3_linear_ids),
            Lk::Exl3Share => lower!(exl3_share),
            Lk::Exl3LinearShared { .. } => lower!(exl3_linear_shared),
            Lk::Exl3Rot { .. } => lower!(exl3_rot),
            Lk::Exl3MoeGemm { .. } => lower!(exl3_moe_gemm),
            Lk::HcMixPart => lower!(hc_mix_part),
            Lk::HcMixFin { .. } => lower!(hc_mix_fin),
            Lk::HcMix { .. } => lower!(hc_mix),
            Lk::Exl3Fold => lower!(exl3_fold),
            Lk::Exl3FoldT => lower!(exl3_fold_t),
            Lk::RmsNorm { .. } => lower!(rms_norm),
            Lk::KdaGate { .. } => lower!(kda_gate),
            Lk::L2Norm { .. } => lower!(l2_norm),
            Lk::L2NormAddEps { .. } => lower!(l2_norm_add_eps),
            Lk::LayerNorm { .. } => lower!(layer_norm),
            Lk::RmsNormPair { .. } => lower!(rms_norm_pair),
            Lk::EmbedQ8 => lower!(embed_q8),
            Lk::HcMean => lower!(hc_mean),
            Lk::Add => lower!(add),
            Lk::GatherRows => lower!(gather_rows),
            Lk::Sgemm => lower!(sgemm),
            Lk::ToF16 => lower!(to_f16),
            Lk::Hgemm => lower!(hgemm),
            Lk::Copy => lower!(copy),
            Lk::SetRows => lower!(set_rows),
            Lk::Scale { .. } => lower!(scale),
            Lk::Mmv => lower!(mmv),
            Lk::Widen => lower!(widen),
            Lk::SoftmaxRows { .. } => lower!(softmax_rows),
            Lk::Cont => lower!(cont),
            Lk::ConcatRows => lower!(concat_rows),
            Lk::SelExpand { .. } => lower!(sel_expand),
            Lk::Spread => lower!(spread),
            Lk::GatedResidualDown { .. } => lower!(gated_residual_down),
            Lk::GatedResidualUp => lower!(gated_residual_up),
            Lk::GatedResidualWrite => lower!(gated_residual_write),
            Lk::GatedResidualScales { .. } => lower!(gated_residual_scales),
            Lk::GatedResidualWide => lower!(gated_residual_wide),
            Lk::GatedResidualLow => lower!(gated_residual_low),
            Lk::GatedResidualGates => lower!(gated_residual_gates),
            Lk::NgramGates { .. } => lower!(ngram_gates),
            Lk::NgramConv { .. } => lower!(ngram_conv),
            Lk::GdnGate { .. } => lower!(gdn_gate),
            Lk::GdnScan { .. } => lower!(gdn_scan),
            Lk::IndexerPool => lower!(indexer_pool),
            Lk::KdaConvWin => lower!(kda_conv_win),
            Lk::KdaConv => lower!(kda_conv),
            Lk::KdaKeep { .. } => lower!(kda_keep),
            Lk::HcPost => lower!(hc_post),
            Lk::MoeRouter { .. } => lower!(moe_router),
            Lk::MoeCombine => lower!(moe_combine),
            Lk::SoftmaxRouter => lower!(softmax_router),
            Lk::MoeCombineGated => lower!(moe_combine_gated),
            Lk::Swiglu { .. } => lower!(swiglu),
            Lk::DenseGemm => lower!(dense_gemm),
            Lk::DenseGemmRb { .. } => lower!(dense_gemm_rb),
            Lk::Exl3MoeGu { .. } => lower!(exl3_moe_gu),
            Lk::Exl3MoeDown { .. } => lower!(exl3_moe_down),
            Lk::SparseAttn { .. } => lower!(sparse_attn),
            Lk::SparseAttnWmma { .. } => lower!(sparse_attn_wmma),
            Lk::SparseAttnSplit { .. } => lower!(sparse_attn_split),
            Lk::RmsNormRope { .. } => lower!(rms_norm_rope),
            Lk::RowsMean => lower!(rows_mean),
            Lk::BlockChoice { .. } => lower!(block_choice),
            Lk::SparseAttnKv => lower!(sparse_attn_kv),
            Lk::SparseAttnKvSplit => lower!(sparse_attn_kv_split),
            Lk::KdaWin { .. } => lower!(kda_win),
            Lk::KdaScan { .. } => lower!(kda_scan),
            Lk::KdaPut { .. } => lower!(kda_put),
            Lk::LidWmma(_) => lower!(lid_wmma),
            Lk::Lid(_) => lower!(lid),
        }
    }

    /// The node's params: the bytes its launch reads and zeros after them: words from byte 0 in the builder's order,
    /// each little-endian -- a u32 as it is, an f32 its bits (what `f32::to_le_bytes` writes), a bool 0 or 1,
    /// exl3_rot's three a word of flags -- but dense_gemm_rb's two flags, a byte each, and the indexer's
    /// LidParams::to_bytes.
    pub fn params(&self) -> [u8; PARAMS] {
        match *self {
            Lk::Exl3LinearIds { x_div } | Lk::Exl3LinearShared { x_div } => words(&[x_div]),
            Lk::Exl3Rot { pre, post, f16 } => words(&[pre as u32 | (post as u32) << 1 | (f16 as u32) << 2]),
            Lk::Exl3MoeGemm { x_div, v2 } => words(&[x_div, v2 as u32]),
            Lk::HcMixFin { rms_eps, eps, iters } | Lk::HcMix { rms_eps, eps, iters } => {
                words(&[rms_eps.to_bits(), eps.to_bits(), iters])
            }
            Lk::RmsNorm { eps } | Lk::L2Norm { eps } | Lk::L2NormAddEps { eps } | Lk::LayerNorm { eps }
            | Lk::RmsNormPair { eps } | Lk::GatedResidualDown { eps }
            | Lk::GatedResidualScales { eps } | Lk::RmsNormRope { eps }
            | Lk::NgramGates { eps } => words(&[eps.to_bits()]),
            Lk::BlockChoice { k, blocks, grouped } => words(&[k, blocks, grouped as u32]),
            Lk::KdaGate { head_dim, lower } => words(&[head_dim, lower.to_bits()]),
            Lk::Scale { s } => words(&[s.to_bits()]),
            Lk::SoftmaxRows { scale, per_mask } => words(&[scale.to_bits(), per_mask]),
            Lk::SelExpand { mode, kpool } => words(&[mode, kpool]),
            Lk::GdnGate { head_dim } => words(&[head_dim]),
            Lk::GdnScan { kslots } => words(&[kslots]),
            Lk::NgramConv { gathered } => words(&[gathered as u32]),
            Lk::KdaKeep { end } => words(&[end]),
            Lk::MoeRouter { n_used, clamp, scale } => words(&[n_used, clamp.to_bits(), scale.to_bits()]),
            Lk::Swiglu { limit } | Lk::Exl3MoeDown { limit } => words(&[limit.to_bits()]),
            Lk::DenseGemmRb { nn, f32acc } => bytes(&[nn as u8, f32acc as u8]),
            Lk::Exl3MoeGu { n_used } => words(&[n_used]),
            Lk::SparseAttn { scale, layer } | Lk::SparseAttnWmma { scale, layer }
            | Lk::SparseAttnSplit { scale, layer } => words(&[scale.to_bits(), layer]),
            Lk::KdaWin { entries } => words(&[entries]),
            Lk::KdaScan { entries, layer, variant } => words(&[entries, layer, variant]),
            Lk::KdaPut { entries, state_len, restore } => words(&[entries, state_len, restore as u32]),
            Lk::LidWmma(p) | Lk::Lid(p) => bytes(&p.to_bytes()),
            Lk::Exl3Dequant | Lk::Exl3Linear | Lk::Exl3Share | Lk::HcMixPart | Lk::Exl3Fold | Lk::Exl3FoldT
            | Lk::EmbedQ8 | Lk::HcMean | Lk::Add | Lk::GatherRows | Lk::Sgemm | Lk::ToF16 | Lk::Hgemm | Lk::Copy
            | Lk::SetRows
            | Lk::Mmv | Lk::Widen | Lk::Cont | Lk::ConcatRows | Lk::IndexerPool | Lk::KdaConvWin | Lk::KdaConv
            | Lk::HcPost | Lk::MoeCombine | Lk::DenseGemm | Lk::Spread | Lk::GatedResidualUp
            | Lk::GatedResidualWrite | Lk::GatedResidualWide | Lk::GatedResidualLow
            | Lk::GatedResidualGates | Lk::RowsMean | Lk::SparseAttnKv | Lk::SparseAttnKvSplit | Lk::SoftmaxRouter
            | Lk::MoeCombineGated => [0; PARAMS],
        }
    }
}

/// What one launch does to one of its sources, as its builder declares it: what this launch does, where a field's kind
/// in the kernel list is what its kernel may do. `rec::passed_as_declared` checks a declaration against the kinds of
/// the fields its pointer reaches, `Rec::effects` against the launches around it; lives ignore it (an Order source is
/// touched as any other), so that no layout depends on it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Eff {
    /// read
    In,
    /// written whole and not read: copy's destination, exl3_moe_gu's meta (exl3_moe_down reads it)
    Out,
    /// written in part and not read: set_rows' table, kda_scan's planes, kda_put's window
    OutPart,
    /// read and written: kda_scan's state, exl3_moe_down's gu (its output is within it)
    InOut,
    /// the launch's own memory, written and read within it: exl3_linear's part, the MoE GEMMs' a16, lid's plane
    Scratch,
    /// written and left as it was: exl3_linear's counters, which every launch leaves zero
    Restoring,
    /// not touched: orders the launch after the source's maker (kda_keep's `after`; kda_put's state and planes but
    /// with `restore`; moe_combine_gated's ids, whose maker writes its weights)
    Order,
}

/// What a launch does to its output.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DstEff {
    /// every byte written
    Full,
    /// some bytes written: the rows its descriptor's entries name (kda_scan, kda_win), set_rows' rows
    Part,
    /// none written: kda_put's one element, a sink that orders it
    Unwritten,
}

/// Every Lk's params read back as its launch reads them, and every ops launch some Lk's.
#[cfg(test)]
mod tests {
    use std::collections::{BTreeSet, HashSet};
    use std::mem::{discriminant, Discriminant};

    use super::super::ops::readers::{launches, real, word};
    use super::super::ops::LidParams;
    use super::{Lk, PARAMS};

    /// Every variant, those with flags once with each flag alone and once with it clear, so any two flags of a variant
    /// unequal in some instance, and fields of distinct values: so that two fields or two flags swapped, or one flag
    /// written over another's bit, read back other values
    fn every() -> Vec<Lk> {
        let lid = |decode| LidParams { k: 512, splits: 3, layer: 45, decode, p_slot: 8192 };
        vec![
            Lk::Exl3Dequant, Lk::Exl3Linear, Lk::Exl3LinearIds { x_div: 8 }, Lk::Exl3Share,
            Lk::Exl3LinearShared { x_div: 8 },
            Lk::Exl3Rot { pre: true, post: false, f16: false }, Lk::Exl3Rot { pre: false, post: true, f16: false },
            Lk::Exl3Rot { pre: false, post: false, f16: true }, Lk::Exl3Rot { pre: false, post: true, f16: true },
            Lk::Exl3MoeGemm { x_div: 8, v2: true }, Lk::Exl3MoeGemm { x_div: 1, v2: false }, Lk::HcMixPart,
            Lk::HcMixFin { rms_eps: 1e-6, eps: 1e-5, iters: 20 }, Lk::HcMix { rms_eps: 2e-6, eps: 3e-5, iters: 7 },
            Lk::Exl3Fold, Lk::Exl3FoldT, Lk::RmsNorm { eps: 1e-6 }, Lk::KdaGate { head_dim: 128, lower: -0.75 },
            Lk::L2Norm { eps: 1e-12 }, Lk::L2NormAddEps { eps: 2e-6 }, Lk::LayerNorm { eps: 1e-5 },
            Lk::RmsNormPair { eps: 3e-6 }, Lk::EmbedQ8,
            Lk::HcMean, Lk::Add, Lk::GatherRows, Lk::Sgemm, Lk::ToF16, Lk::Hgemm, Lk::Copy, Lk::SetRows,
            Lk::Scale { s: 0.125 }, Lk::Mmv, Lk::Widen, Lk::SoftmaxRows { scale: 0.0625, per_mask: 64 }, Lk::Cont,
            Lk::ConcatRows, Lk::SelExpand { mode: 2, kpool: 4 }, Lk::GdnGate { head_dim: 128 },
            Lk::Spread, Lk::GatedResidualDown { eps: 4e-6 }, Lk::GatedResidualUp, Lk::GatedResidualWrite,
            Lk::GatedResidualScales { eps: 5e-6 }, Lk::GatedResidualWide, Lk::GatedResidualLow, Lk::GatedResidualGates,
            Lk::NgramGates { eps: 7e-6 }, Lk::NgramConv { gathered: true },
            Lk::NgramConv { gathered: false },
            Lk::GdnScan { kslots: 3 }, Lk::IndexerPool,
            Lk::KdaConvWin, Lk::KdaConv, Lk::KdaKeep { end: 5 }, Lk::HcPost,
            Lk::MoeRouter { n_used: 8, clamp: 30.0, scale: 2.5 }, Lk::MoeCombine, Lk::SoftmaxRouter,
            Lk::MoeCombineGated, Lk::Swiglu { limit: 7.0 }, Lk::DenseGemm,
            Lk::DenseGemmRb { nn: true, f32acc: false }, Lk::DenseGemmRb { nn: false, f32acc: true },
            Lk::Exl3MoeGu { n_used: 6 }, Lk::Exl3MoeDown { limit: 10.0 }, Lk::SparseAttn { scale: 0.04, layer: 2 },
            Lk::SparseAttnWmma { scale: 0.05, layer: 3 }, Lk::SparseAttnSplit { scale: 0.06, layer: 4 },
            Lk::RmsNormRope { eps: 6e-6 }, Lk::RowsMean,
            Lk::BlockChoice { k: 512, blocks: 8192, grouped: true },
            Lk::BlockChoice { k: 1, blocks: 2, grouped: false }, Lk::SparseAttnKv, Lk::SparseAttnKvSplit,
            Lk::KdaWin { entries: 6 },
            Lk::KdaScan { entries: 3, layer: 44, variant: 2 },
            Lk::KdaPut { entries: 5, state_len: 16384, restore: true },
            Lk::KdaPut { entries: 1, state_len: 32768, restore: false }, Lk::LidWmma(lid(true)), Lk::Lid(lid(false)),
        ]
    }

    /// `lk`'s variant read back from `p` the way its launch reads its params (ops.rs: `word`, `real`,
    /// LidParams::from_bytes, dense_gemm_rb's two bytes, exl3_rot's flags), and the bytes it reads
    fn read(lk: &Lk, p: &[u8]) -> (Lk, usize) {
        match lk {
            Lk::Exl3LinearIds { .. } => (Lk::Exl3LinearIds { x_div: word(p, 0) }, 4),
            Lk::Exl3LinearShared { .. } => (Lk::Exl3LinearShared { x_div: word(p, 0) }, 4),
            Lk::Exl3Rot { .. } => {
                let flags = word(p, 0);
                (Lk::Exl3Rot { pre: flags & 1 != 0, post: flags & 2 != 0, f16: flags & 4 != 0 }, 4)
            }
            Lk::Exl3MoeGemm { .. } => (Lk::Exl3MoeGemm { x_div: word(p, 0), v2: word(p, 1) != 0 }, 8),
            Lk::HcMixFin { .. } => (Lk::HcMixFin { rms_eps: real(p, 0), eps: real(p, 1), iters: word(p, 2) }, 12),
            Lk::HcMix { .. } => (Lk::HcMix { rms_eps: real(p, 0), eps: real(p, 1), iters: word(p, 2) }, 12),
            Lk::RmsNorm { .. } => (Lk::RmsNorm { eps: real(p, 0) }, 4),
            Lk::KdaGate { .. } => (Lk::KdaGate { head_dim: word(p, 0), lower: real(p, 1) }, 8),
            Lk::L2Norm { .. } => (Lk::L2Norm { eps: real(p, 0) }, 4),
            Lk::L2NormAddEps { .. } => (Lk::L2NormAddEps { eps: real(p, 0) }, 4),
            Lk::LayerNorm { .. } => (Lk::LayerNorm { eps: real(p, 0) }, 4),
            Lk::RmsNormPair { .. } => (Lk::RmsNormPair { eps: real(p, 0) }, 4),
            Lk::Scale { .. } => (Lk::Scale { s: real(p, 0) }, 4),
            Lk::SoftmaxRows { .. } => (Lk::SoftmaxRows { scale: real(p, 0), per_mask: word(p, 1) }, 8),
            Lk::SelExpand { .. } => (Lk::SelExpand { mode: word(p, 0), kpool: word(p, 1) }, 8),
            Lk::GatedResidualDown { .. } => (Lk::GatedResidualDown { eps: real(p, 0) }, 4),
            Lk::GatedResidualScales { .. } => (Lk::GatedResidualScales { eps: real(p, 0) }, 4),
            Lk::NgramGates { .. } => (Lk::NgramGates { eps: real(p, 0) }, 4),
            Lk::NgramConv { .. } => (Lk::NgramConv { gathered: word(p, 0) != 0 }, 4),
            Lk::GdnGate { .. } => (Lk::GdnGate { head_dim: word(p, 0) }, 4),
            Lk::GdnScan { .. } => (Lk::GdnScan { kslots: word(p, 0) }, 4),
            Lk::KdaKeep { .. } => (Lk::KdaKeep { end: word(p, 0) }, 4),
            Lk::MoeRouter { .. } => (Lk::MoeRouter { n_used: word(p, 0), clamp: real(p, 1), scale: real(p, 2) }, 12),
            Lk::Swiglu { .. } => (Lk::Swiglu { limit: real(p, 0) }, 4),
            Lk::DenseGemmRb { .. } => (Lk::DenseGemmRb { nn: p[0] != 0, f32acc: p[1] != 0 }, 2),
            // the launch's x_div
            Lk::Exl3MoeGu { .. } => (Lk::Exl3MoeGu { n_used: word(p, 0) }, 4),
            Lk::Exl3MoeDown { .. } => (Lk::Exl3MoeDown { limit: real(p, 0) }, 4),
            Lk::SparseAttn { .. } => (Lk::SparseAttn { scale: real(p, 0), layer: word(p, 1) }, 8),
            Lk::SparseAttnWmma { .. } => (Lk::SparseAttnWmma { scale: real(p, 0), layer: word(p, 1) }, 8),
            Lk::SparseAttnSplit { .. } => (Lk::SparseAttnSplit { scale: real(p, 0), layer: word(p, 1) }, 8),
            Lk::RmsNormRope { .. } => (Lk::RmsNormRope { eps: real(p, 0) }, 4),
            Lk::BlockChoice { .. } => {
                (Lk::BlockChoice { k: word(p, 0), blocks: word(p, 1), grouped: word(p, 2) != 0 }, 12)
            }
            Lk::KdaWin { .. } => (Lk::KdaWin { entries: word(p, 0) }, 4),
            Lk::KdaScan { .. } => (Lk::KdaScan { entries: word(p, 0), layer: word(p, 1), variant: word(p, 2) }, 12),
            Lk::KdaPut { .. } => {
                (Lk::KdaPut { entries: word(p, 0), state_len: word(p, 1), restore: word(p, 2) != 0 }, 12)
            }
            Lk::LidWmma(_) => (Lk::LidWmma(LidParams::from_bytes(p)), 20),
            Lk::Lid(_) => (Lk::Lid(LidParams::from_bytes(p)), 20),
            Lk::Exl3Dequant | Lk::Exl3Linear | Lk::Exl3Share | Lk::HcMixPart | Lk::Exl3Fold | Lk::Exl3FoldT
            | Lk::EmbedQ8 | Lk::HcMean | Lk::Add | Lk::GatherRows | Lk::Sgemm | Lk::ToF16 | Lk::Hgemm | Lk::Copy
            | Lk::SetRows
            | Lk::Mmv | Lk::Widen | Lk::Cont | Lk::ConcatRows | Lk::IndexerPool | Lk::KdaConvWin | Lk::KdaConv
            | Lk::HcPost | Lk::MoeCombine | Lk::DenseGemm | Lk::Spread | Lk::GatedResidualUp
            | Lk::GatedResidualWrite | Lk::GatedResidualWide | Lk::GatedResidualLow
            | Lk::GatedResidualGates | Lk::RowsMean | Lk::SparseAttnKv | Lk::SparseAttnKvSplit | Lk::SoftmaxRouter
            | Lk::MoeCombineGated => (*lk, 0),
        }
    }

    /// params() read back through ops.rs's own readers is the variant, and every byte past what its launch reads is 0
    #[test]
    fn params_read_back() {
        for lk in every() {
            let p = lk.params();
            let (back, used) = read(&lk, &p);
            assert_eq!(back, lk, "{lk:?}: params {p:02x?}");
            assert!(p[used..].iter().all(|&b| b == 0), "{lk:?}: bytes past the {used} its launch reads: {p:02x?}");
            assert_eq!(p.len(), PARAMS);
        }
        // the byte layouts by hand: dense_gemm_rb's two bytes, exl3_rot's flags, an f32's bits
        assert_eq!(Lk::DenseGemmRb { nn: false, f32acc: true }.params()[..4], [0, 1, 0, 0]);
        assert_eq!(Lk::Exl3Rot { pre: true, post: false, f16: false }.params()[..4], [1, 0, 0, 0]);
        assert_eq!(Lk::Exl3Rot { pre: false, post: true, f16: true }.params()[..4], [6, 0, 0, 0]);
        assert_eq!(Lk::Scale { s: -2.0 }.params()[..4], (-2.0f32).to_le_bytes());
    }

    /// One variant per ops launch: as many variants as ops.rs has launches (`launches`, read off its source), each
    /// under the name of its own, a variant's fn and its name spelled once (`lower!`)
    #[test]
    fn one_variant_per_launch() {
        let (all, fns) = (every(), launches());
        let variants: HashSet<Discriminant<Lk>> = all.iter().map(discriminant).collect();
        assert_eq!(variants.len(), fns.len(), "the variants");
        let named: BTreeSet<&str> = all.iter().map(|lk| lk.name()).collect();
        assert_eq!(named.len(), variants.len(), "a name a variant");
        assert_eq!(named, fns.into_iter().collect(), "the launches the variants make");
    }
}
