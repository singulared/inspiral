//! The gated residual's builders: Qwen4's stream between the layers, which has a vector for each branch of a token,
//! what a block reads from it and what it adds to it. Their launches are ops.rs's.
//!
//! The stream is a value that moves. `gated_residual_read` takes it and gives the block's input and a `Site`, which
//! holds the stream and the scales of the block's output; `gated_residual_write` takes the `Site` and that output, and
//! gives the stream after the block. Only these builders make such a value. So an output goes into the stream that its
//! block read, at the scales read there, and once; and no block reads the stream of before another's write. Two things
//! are the caller's: that no other launch writes to the stream's tensor (`Branches::tensor`), and which values
//! `stream_rows` starts a stream from.

use inspiral_kernel_abi::gated_residual::{row, BRANCHES, CHUNK};

use super::blas::dense_gemm;
use super::copy::cont;
use super::weights::same_recording;
use super::{fits, ins, product, row_stride, strided};
use crate::lk::{DstEff, Lk};
use crate::rec::{Desc, Out, Rec, Recording, Tn};
use crate::tensor::Ty;

/// The branches of the stream, as a dim.
const B: i64 = BRANCHES as i64;

/// The stream between two blocks: F32 [d, 4, rows] contiguous, of one recording. `spread` makes the first,
/// `gated_residual_write` the one after each block, and `stream_rows` one of given values. A read takes it, so a second
/// one of the same stream does not compile:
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

    /// The recording it is of, for the builders of another file.
    pub(super) fn of(&self) -> Recording { self.of }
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
    /// a packed row for each token, the scales its last 4 values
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

/// A stream of given values, a copy of them: x F32 [d, 4, rows], at any strides of whole floats. It is for some of a
/// stream's tokens, as the last one of a prompt, which alone goes to the output head, and for a stream that comes from
/// elsewhere, as a reference's. The copy is a tensor of its own. A launch that writes to x must be after it in the
/// plan, as with every read of a tensor. Too many floats are an Err, here or at the run, as `cont`'s are.
pub fn stream_rows(ctx: &Rec, x: Tn) -> Result<Branches, String> {
    let d = ctx.d(x);
    let ok = d.ty == Ty::F32 && d.ne[1] == B && d.ne[3] == 1 && d.ne[0] > 0 && d.ne[2] > 0 && strided(&d);
    if !ok {
        return Err(format!("residual::stream_rows: x F32 [d, {B}, rows] with float strides, sizes and strides a u32, d \
                            and rows above 0; got {d:?}"));
    }
    Branches::new(ctx, cont(ctx, x)?)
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

/// `gated_residual_read` for many tokens: hipBLASLt makes the two products, as it does those of the other dense linears
/// at prefill. It takes their inputs in f16, so the block's input differs from the other read's by about 2e-4 of
/// itself; the scales are the same, bit for bit. A token's last bits depend on the tokens it is read with, as the
/// library's do.
///
/// On a Radeon 8060S the 81 reads of Qwen4, with the writes, take 58 ms for 512 tokens in place of 146, and 17 for 96
/// in place of 30. That is with the library tuned at the powers of two from 64 to 2,048 rows, by a `dequant` that does
/// nothing, and with `blaslt::Untuned::Nearest`; with `First`, numbers of rows that were not tuned take up to twice as
/// long. The other read is faster below about 40 tokens.
///
/// The weights have to keep what the library takes within an f16, or the input is not finite where the other read's is.
/// Those of Qwen4 do for every stream: `n` is below 640 and `silu(down · n / 4)` below 7,000.
///
/// `blaslt::tune_in_model` has to run at load, or the products are an Err at the run. As there, no size is past an i32.
pub fn gated_residual_read_blas(ctx: &Rec, x: Branches, w: &GatedResidual) -> Result<(Tn, Site), String> {
    let (input, reads) = mixed_blas(ctx, "residual::gated_residual_read_blas", &x, &w.mixer, w.inject)?;
    Ok((input, Site { x: x.x, reads, of: x.of }))
}

/// `gated_residual_mix` for many tokens, as `gated_residual_read_blas` is of a block's read.
pub fn gated_residual_mix_blas(ctx: &Rec, x: Branches, w: &Mixer) -> Result<Tn, String> {
    // the kernel of the roots makes the scales with them: here of `down`'s first 4 rows, and nothing reads them
    mixed_blas(ctx, "residual::gated_residual_mix_blas", &x, w, w.down).map(|(input, _)| input)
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
    // reads the block's output, which has the same d and rows, and the last 4 floats of each of `reads`' rows, at least
    // 8 long, of which `mixed` or `mixed_blas` made one for each of the stream's. Each of the three is contiguous
    let x = unsafe {
        ctx.node(Lk::GatedResidualWrite, Ty::F32, &d.ne, &ins(&[site.x, site.reads, out]), Out::New, DstEff::Full,
                 "gated_residual_write")
    }?;
    Branches::new(ctx, x)
}

/// The d and the rows of a stream that `w` reads, for the builder `what`.
fn sizes(ctx: &Rec, what: &str, x: &Branches, w: &Mixer) -> Result<(i64, i64), String> {
    same_recording(ctx, x.of, what)?;
    same_recording(ctx, w.of, what)?;
    let ne = ctx.d(x.x).ne;
    if ne[0].checked_mul(B) != Some(w.width) || fits::<u32>(ne[2]).is_err() {
        return Err(format!("{what}: a stream [{}, {B}, rows], rows a u32; got {ne:?}", w.width / B));
    }
    Ok((ne[0], ne[2]))
}

/// The two launches of a read, for the builder `what`: the input, then the packed rows it was made from, with the
/// scales where there is an `inject`.
fn mixed(ctx: &Rec, what: &str, x: &Branches, w: &Mixer, inject: Option<Tn>) -> Result<(Tn, Tn), String> {
    let (n, rows) = sizes(ctx, what, x, w)?;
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

/// The launches of a read whose products hipBLASLt makes, for the builder `what`: the input, then the rows of the roots
/// and the scales, these from the first 4 rows of `inject`, F16 [4 d, 4 or more].
fn mixed_blas(ctx: &Rec, what: &str, x: &Branches, w: &Mixer, inject: Tn) -> Result<(Tn, Tn), String> {
    let (n, rows) = sizes(ctx, what, x, w)?;
    if [w.width, w.rank, rows].iter().any(|&size| fits::<i32>(size).is_err()) {
        return Err(format!("{what}: sizes that an i32 holds; got 4 d = {}, rank {}, {rows} rows", w.width, w.rank));
    }
    let row = i64::from(row(0, true));
    // SAFETY: the launch reads each float of the stream, [d, 4, rows], all of norm, [4 d], and 4 rows of 4 d of inject,
    // which is a `GatedResidual`'s or a `Mixer`'s down, whose rank is a multiple of 8. d is one that its kernel
    // divides. It writes for each token the 8 floats of the output's row. All of them are contiguous
    let reads = unsafe {
        ctx.node(Lk::GatedResidualScales { eps: w.eps }, Ty::F32, &[row, rows], &ins(&[x.x, w.norm, inject]), Out::New,
                 DstEff::Full, "gated_residual_scales")
    }?;
    // SAFETY: the launch reads the stream and norm as the one before it, and the first 4 floats of each of `reads`'
    // rows, and writes the output's [4 d, rows]. All of them are contiguous
    let wide = unsafe {
        ctx.node(Lk::GatedResidualWide, Ty::F16, &[w.width, rows], &ins(&[x.x, w.norm, reads]), Out::New, DstEff::Full,
                 "gated_residual_wide")
    }?;
    // SAFETY: the library reads all of down, [4 d, rank], and of `wide`, and writes the output's [rank, rows], sizes
    // that the builder takes from the two; it does so in every run, or the run is an Err
    let low = unsafe { dense_gemm(ctx, w.down, wide) }?;
    // SAFETY: the launch reads the product and writes the output, both [rank, rows] and contiguous
    let low = unsafe {
        ctx.node(Lk::GatedResidualLow, Ty::F16, &[w.rank, rows], &ins(&[low]), Out::New, DstEff::Full,
                 "gated_residual_low")
    }?;
    // SAFETY: as the first product, with up, [rank, 4 d], and `low`, into [4 d, rows]
    let gates = unsafe { dense_gemm(ctx, w.up, low) }?;
    // SAFETY: the launch reads the stream, norm and `reads` as `wide`'s does, and all of the product, [4 d, rows], and
    // writes the output's [d, rows]. All of them are contiguous
    let input = unsafe {
        ctx.node(Lk::GatedResidualGates, Ty::F32, &[n, rows], &ins(&[x.x, w.norm, gates, reads]), Out::New,
                 DstEff::Full, "gated_residual_gates")
    }?;
    Ok((input, reads))
}
