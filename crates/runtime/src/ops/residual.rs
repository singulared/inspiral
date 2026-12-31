//! The gated residual's builders: Qwen4's stream between the layers, which has a vector for each branch of a token,
//! what a block reads from it and what it adds to it. Their launches are ops.rs's.
//!
//! The stream is a value that moves. `gated_residual_read` takes it and gives the block's input and a `Site`, which
//! holds the stream and the scales of the block's output; `gated_residual_write` takes the `Site` and that output, and
//! gives the stream after the block. Only these builders make such a value. So an output goes into the stream that its
//! block read, at the scales read there, and once; and no block reads the stream of before another's write. One thing
//! is the caller's: that no other launch writes to the stream's tensor (`Branches::tensor`).

use inspiral_kernel_abi::gated_residual::{row, BRANCHES, CHUNK};

use super::weights::same_recording;
use super::{fits, ins, product, row_stride};
use crate::lk::{DstEff, Lk};
use crate::rec::{Desc, Out, Rec, Recording, Tn};
use crate::tensor::Ty;

/// The branches of the stream, as a dim.
const B: i64 = BRANCHES as i64;

/// The stream between two blocks: F32 [d, 4, rows] contiguous, of one recording. `spread` makes the first, and
/// `gated_residual_write` the one after each block. A read takes it, so a second one of the same stream does not
/// compile:
///
/// ```compile_fail,E0382
/// # use inspiral_runtime::ops::residual::{gated_residual_read, Branches, GatedResidual, Site};
/// # use inspiral_runtime::rec::{Rec, Tn};
/// fn twice(r: &Rec, x: Branches, w: &GatedResidual) -> Result<[(Tn, Site); 2], String> {
///     Ok([gated_residual_read(r, x, w)?, gated_residual_read(r, x, w)?])
/// }
/// ```
///
/// Nor does a second stream of its tensor:
///
/// ```compile_fail,E0624
/// # use inspiral_runtime::ops::residual::Branches;
/// # use inspiral_runtime::rec::Rec;
/// fn again(r: &Rec, x: &Branches) -> Result<Branches, String> { Branches::new(r, x.tensor()) }
/// ```
///
/// The next block reads what the one before it wrote:
///
/// ```
/// # use inspiral_runtime::ops::residual::{gated_residual_read, gated_residual_write, Branches, GatedResidual};
/// # use inspiral_runtime::rec::{Rec, Tn};
/// fn blocks(r: &Rec, mut x: Branches, sites: &[GatedResidual], block: impl Fn(Tn) -> Tn) -> Result<Branches, String> {
///     for w in sites {
///         let (input, site) = gated_residual_read(r, x, w)?;
///         x = gated_residual_write(r, site, block(input))?;
///     }
///     Ok(x)
/// }
/// ```
#[must_use = "a block reads it, or the mixer after the last layer"]
pub struct Branches {
    x: Tn,
    of: Recording,
}

impl Branches {
    /// `x` as a stream; Err unless it is F32 [d, 4, rows], contiguous and not empty.
    pub(super) fn new(ctx: &Rec, x: Tn) -> Result<Branches, String> {
        let d = ctx.d(x);
        let ok = d.ty == Ty::F32 && d.contiguous() && d.ne[1] == B && d.ne[3] == 1 && d.ne[0] > 0 && d.ne[2] > 0;
        if !ok { return Err(format!("residual::Branches: F32 [d, {B}, rows] contiguous; got {d:?}")); }
        Ok(Branches { x, of: ctx.recording() })
    }

    /// The stream's values, [d, 4, rows], to read them. A launch that writes there before the stream's last use changes
    /// what the blocks read, or what their outputs are added to.
    pub fn tensor(&self) -> Tn { self.x }
}

/// A stream that a block has read and not yet added to, with the scale of the block's output in each branch.
///
/// The output goes there once:
///
/// ```compile_fail,E0382
/// # use inspiral_runtime::ops::residual::{gated_residual_write, Branches, Site};
/// # use inspiral_runtime::rec::{Rec, Tn};
/// fn twice(r: &Rec, site: Site, out: Tn) -> Result<[Branches; 2], String> {
///     Ok([gated_residual_write(r, site, out)?, gated_residual_write(r, site, out)?])
/// }
/// ```
#[must_use = "without gated_residual_write the block's output is not in the stream"]
pub struct Site {
    x: Tn,
    /// `gated_residual_down`'s packed rows, the scales their last values
    reads: Tn,
    of: Recording,
}

/// The weights that turn the stream into one vector for a token, checked once, where the value is made: `norm` F16
/// `[4·d]`, `down` F16 [4·d, rank], `up` F16 [rank, 4·d], each contiguous (a pack's tensors as they are), and the
/// norm's epsilon.
#[derive(Clone, Copy)]
pub struct Mixer {
    norm: Tn,
    down: Tn,
    up: Tn,
    width: i64,
    rank: i64,
    eps: f32,
    of: Recording,
}

impl Mixer {
    /// Err if the tensors are not one mixer's, for a d or a rank that the kernels do not divide, and for an epsilon
    /// that is not a finite number above 0.
    pub fn new(ctx: &Rec, norm: Tn, down: Tn, up: Tn, eps: f32) -> Result<Mixer, String> {
        let [dn, dd, du] = [norm, down, up].map(|t| ctx.d(t));
        let (width, rank) = (dd.ne[0], dd.ne[1]);
        let is = |d: &Desc, ne: [i64; 4]| d.ty == Ty::F16 && d.ne == ne && d.contiguous();
        let sizes = width > 0 && rank > 0 && width % (B * CHUNK as i64) == 0 && rank % CHUNK as i64 == 0
            && fits::<u32>(width).is_ok() && rank.checked_add(2 * B).is_some_and(|n| fits::<u32>(n).is_ok());
        let ok = sizes && is(&dn, [width, 1, 1, 1]) && is(&dd, [width, rank, 1, 1]) && is(&du, [rank, width, 1, 1])
            && eps.is_finite() && eps > 0.0;
        if !ok {
            return Err(format!("residual::Mixer: norm F16 [{B} d], down F16 [{B} d, rank] and up F16 [rank, {B} d] \
                                contiguous, d and rank multiples of {CHUNK}, eps {eps} finite and above 0; got \
                                {dn:?}, {dd:?}, {du:?}"));
        }
        Ok(Mixer { norm, down, up, width, rank, eps, of: ctx.recording() })
    }
}

/// The weights of one block's gated residual: a mixer and `inject` F16 [4·d, 4] contiguous, which gives the scale of
/// the block's output in each branch.
#[derive(Clone, Copy)]
pub struct GatedResidual {
    mixer: Mixer,
    inject: Tn,
}

impl GatedResidual {
    /// Err if `inject` is not of the mixer's size, or the mixer of another recording.
    pub fn new(ctx: &Rec, mixer: Mixer, inject: Tn) -> Result<GatedResidual, String> {
        same_recording(ctx, mixer.of, "residual::GatedResidual")?;
        let d = ctx.d(inject);
        if d.ty != Ty::F16 || d.ne != [mixer.width, B, 1, 1] || !d.contiguous() {
            return Err(format!("residual::GatedResidual: inject F16 [{}, {B}] contiguous; got {d:?}", mixer.width));
        }
        Ok(GatedResidual { mixer, inject })
    }
}

/// The stream before the first layer: each token's embedding in every branch. x F32 [d, rows...], its rows at one
/// stride.
pub fn spread(ctx: &Rec, x: Tn) -> Result<Branches, String> {
    let d = ctx.d(x);
    let rows: i64 = product(&d.ne[1..])?;
    let ok = row_stride(d.ty, &d.ne, &d.nb).is_some() && d.ne[0] > 0 && rows > 0 && fits::<u32>(d.ne[0]).is_ok()
        && fits::<u32>(rows).is_ok();
    if !ok {
        return Err(format!("residual::spread: x F32 [d, rows], its rows at one stride of whole floats, d and rows a \
                            u32 above 0; got {d:?}"));
    }
    // SAFETY: the launch reads the d floats of each of x's rows, at the stride they lie at, and writes them once for
    // each branch into the output, which is contiguous and of [d, 4, rows] floats
    let x = unsafe {
        ctx.node(Lk::Spread, Ty::F32, &[d.ne[0], B, rows], &ins(&[x]), Out::New, DstEff::Full, "spread")
    }?;
    Branches::new(ctx, x)
}

/// What a block reads from the stream: its input, F32 [d, rows], and the site that its output goes to. For each token,
/// with `n` the stream, each branch divided by `sqrt(mean of its squares + eps)`, times `1 + norm`: the input is the
/// mean over the branches of `sigmoid(up · silu(down · n / 4)) · n`, and a branch's scale is
/// `2 · sigmoid(inject · n / 4)`.
pub fn gated_residual_read(ctx: &Rec, x: Branches, w: &GatedResidual) -> Result<(Tn, Site), String> {
    let (input, reads) = mixed(ctx, "residual::gated_residual_read", &x, &w.mixer, Some(w.inject))?;
    Ok((input, Site { x: x.x, reads, of: x.of }))
}

/// The vector that the output head reads, F32 [d, rows], from the stream after the last layer: a block's input without
/// a site.
pub fn gated_residual_mix(ctx: &Rec, x: Branches, w: &Mixer) -> Result<Tn, String> {
    mixed(ctx, "residual::gated_residual_mix", &x, w, None).map(|(input, _)| input)
}

/// The stream after a block: each branch grows by its scale times the block's output, F32 [d, rows...] contiguous.
pub fn gated_residual_write(ctx: &Rec, site: Site, out: Tn) -> Result<Branches, String> {
    let what = "residual::gated_residual_write";
    same_recording(ctx, site.of, what)?;
    let (d, dout) = (ctx.d(site.x), ctx.d(out));
    let ok = dout.ty == Ty::F32 && dout.contiguous() && dout.ne[0] == d.ne[0]
        && product::<i64>(&dout.ne[1..]) == Ok(d.ne[2]);
    if !ok {
        return Err(format!("{what}: a block's output F32 [{}, {} rows] contiguous; got {dout:?}", d.ne[0], d.ne[2]));
    }
    // SAFETY: the launch reads each float of the stream, [d, 4, rows], and writes the output's of the same place; it
    // reads the block's output, which has the same d and rows, and the last 4 floats of each of `reads`' rows, of which
    // `mixed` made one for each of the stream's. Each of the three is contiguous
    let x = unsafe {
        ctx.node(Lk::GatedResidualWrite, Ty::F32, &d.ne, &ins(&[site.x, site.reads, out]), Out::New, DstEff::Full,
                 "gated_residual_write")
    }?;
    Branches::new(ctx, x)
}

/// The two launches of a read, for the builder `what`: the input, then the packed rows it was made from, with the
/// scales where there is an `inject`.
fn mixed(ctx: &Rec, what: &str, x: &Branches, w: &Mixer, inject: Option<Tn>) -> Result<(Tn, Tn), String> {
    same_recording(ctx, x.of, what)?;
    same_recording(ctx, w.of, what)?;
    let d = ctx.d(x.x);
    let [n, _, rows, _] = d.ne;
    if n.checked_mul(B) != Some(w.width) || fits::<u32>(rows).is_err() {
        return Err(format!("{what}: a stream [{}, {B}, rows], rows a u32; got {:?}", w.width / B, d.ne));
    }
    let row = i64::from(row(fits(w.rank)?, inject.is_some()));
    let srcs = match inject {
        Some(inject) => ins(&[x.x, w.norm, w.down, inject]),
        None => ins(&[x.x, w.norm, w.down]),
    };
    // SAFETY: the launch reads each float of the stream, [d, 4, rows], and all of norm, down and inject, which `Mixer`
    // and `GatedResidual` hold to [4 d], [4 d, rank] and [4 d, 4] and to the d and rank that its kernel divides. It
    // reads several weights at once as arrays of f16, which ask for no more than an f16's alignment, unlike `mmv`. It
    // writes for each row the rank, 4 and, with inject, 4 floats more of the output. All of them are contiguous
    let reads = unsafe {
        ctx.node(Lk::GatedResidualDown { eps: w.eps }, Ty::F32, &[row, rows], &srcs, Out::New, DstEff::Full,
                 "gated_residual_down")
    }?;
    // SAFETY: the launch reads the stream and norm as the one before it, all of up, [rank, 4 d], and the first rank + 4
    // floats of each of `reads`' rows, and writes the output's [d, rows]. All of them are contiguous
    let input = unsafe {
        ctx.node(Lk::GatedResidualUp, Ty::F32, &[n, rows], &ins(&[x.x, w.norm, w.up, reads]), Out::New, DstEff::Full,
                 "gated_residual_up")
    }?;
    Ok((input, reads))
}
