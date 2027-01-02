//! The EXL3 weights as the builders take them: a trellis and its two scales, checked once, where the value is made. The
//! fields are private to this file, so every value has passed the check, and a builder asks for no more than what its own
//! launch needs. A value is of one recording: it knows which, and gives its tensors to that one alone.

use crate::rec::{Desc, Rec, Recording, Tn};
use crate::tensor::Ty;

/// What a trellis's dims [16K, nts, kts] say.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Exl3Dims {
    /// The bits of a weight, a whole number.
    pub k: i64,
    /// Tiles of 16 inputs.
    pub kts: i64,
    /// Tiles of 16 outputs.
    pub nts: i64,
}

/// One matrix: the trellis I16 [16K, nts, kts], `suh` F32 `[16·kts]` and `svh` F32 `[16·nts]`, each contiguous.
#[derive(Clone, Copy)]
pub struct Exl3Matrix(Weights);

/// A matrix per expert, all of one size: the trellis I16 [16K, nts, kts, experts], `suh` F32 [16·kts, experts] and
/// `svh` F32 [16·nts, experts], each contiguous.
#[derive(Clone, Copy)]
pub struct Exl3Stack {
    weights: Weights,
    experts: i64,
}

/// What both hold: the trellis, suh and svh, their dims, and the recording they were checked in.
#[derive(Clone, Copy)]
struct Weights {
    tensors: [Tn; 3],
    dims: Exl3Dims,
    of: Recording,
}

/// Refuses a trellis of a half rate, or of any other number of words a tile that is not 16K: the kernels take K, a
/// whole number of bits, and a launch has it from `ne[0] / 16`, where 40 words (2.5 bits) would be K 2 at the wrong
/// stride.
pub(super) fn whole_rate(what: &str, trellis: &Desc) -> Result<(), String> {
    match trellis.ne[0] {
        words if words % 16 == 0 => Ok(()),
        words => Err(format!("{what}: a trellis of {words} words a tile, not a multiple of 16: the kernels take whole bit rates")),
    }
}

/// Refuses, for the builder `what`, a K that is not one of `rates`, those its kernels are for. Its launcher refuses it
/// too, but that Err comes only in the run, after the launches before it.
pub(super) fn rate_of(what: &str, k: i64, rates: &[i64]) -> Result<(), String> {
    if rates.contains(&k) { return Ok(()); }
    Err(format!("{what}: K {k}: it has kernels for {rates:?}"))
}

/// Refuses a value `of` another recording than the one `ctx` holds: its tensors are places there, which are other
/// tensors here, whose types and sizes nobody checked. The text says no more, as the recordings' numbers are the
/// process's.
pub(super) fn same_recording(ctx: &Rec, of: Recording, what: &str) -> Result<(), String> {
    if of == ctx.recording() { return Ok(()); }
    Err(format!("{what}: weights, a Gu, a stream, a choice or a table of another recording, or of this Rec before \
                 it was cleared"))
}

impl Weights {
    /// The three tensors of `ctx` for `experts` matrices; the caller's name is `what`
    fn new(ctx: &Rec, what: &str, tensors: [Tn; 3], experts: i64) -> Result<Weights, String> {
        let [t, suh, svh] = tensors.map(|t| ctx.d(t));
        whole_rate(what, &t)?;
        let dims = Exl3Dims { k: t.ne[0] / 16, kts: t.ne[2], nts: t.ne[1] };
        let scale = |s: &Desc, tiles: i64| s.ty == Ty::F32 && s.ne == [16 * tiles, experts, 1, 1] && s.contiguous();
        let ok = t.ty == Ty::I16 && t.ne[3] == experts && t.ne.iter().all(|&n| n > 0) && t.contiguous()
            && scale(&suh, dims.kts) && scale(&svh, dims.nts);
        if !ok {
            return Err(format!("{what}: an I16 trellis [16K, out/16, in/16] and F32 scales [in] and [out], for {experts} \
                                of them, contiguous; {:?} {:?}, {:?} {:?}, {:?} {:?}",
                               t.ty, t.ne, suh.ty, suh.ne, svh.ty, svh.ne));
        }
        Ok(Weights { tensors, dims, of: ctx.recording() })
    }

    fn tensors(&self, ctx: &Rec, what: &str) -> Result<[Tn; 3], String> {
        same_recording(ctx, self.of, what)?;
        Ok(self.tensors)
    }
}

impl Exl3Matrix {
    /// Err if the tensors are not one matrix's. No allocation but the Err's.
    pub fn new(ctx: &Rec, trellis: Tn, suh: Tn, svh: Tn) -> Result<Exl3Matrix, String> {
        Weights::new(ctx, "weights::Exl3Matrix", [trellis, suh, svh], 1).map(Exl3Matrix)
    }

    pub fn dims(&self) -> Exl3Dims { self.0.dims }

    /// The trellis, suh and svh, for the builder `what` that records in `ctx`; Err if that is another recording.
    pub(super) fn tensors(&self, ctx: &Rec, what: &str) -> Result<[Tn; 3], String> { self.0.tensors(ctx, what) }
}

impl Exl3Stack {
    /// Err if the tensors are not a stack's, whose experts are the trellis's `ne[3]`. No allocation but the Err's.
    pub fn new(ctx: &Rec, trellis: Tn, suh: Tn, svh: Tn) -> Result<Exl3Stack, String> {
        let experts = ctx.d(trellis).ne[3];
        let weights = Weights::new(ctx, "weights::Exl3Stack", [trellis, suh, svh], experts)?;
        Ok(Exl3Stack { weights, experts })
    }

    pub fn dims(&self) -> Exl3Dims { self.weights.dims }

    pub fn experts(&self) -> i64 { self.experts }

    /// The trellis, suh and svh, for the builder `what` that records in `ctx`; Err if that is another recording.
    pub(super) fn tensors(&self, ctx: &Rec, what: &str) -> Result<[Tn; 3], String> { self.weights.tensors(ctx, what) }
}
