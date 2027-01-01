//! The n-gram embedding's builders: what Qwen4's layer of that name adds to the stream between the layers, from a key
//! and a value for each token, its two matrices' products with the embedding that a hash of the last few tokens
//! selects. Their launches are ops.rs's.
//!
//! For a token the layer reads the rows of the tokens 3, 6 and 9 before it, so a lane keeps the last 9 between two
//! plans: its window. A row is `ngram_embedding::row(d)` floats, a token's value and two numbers for each branch. Two
//! forms have the same bits: `ngram_embedding` takes the next tokens of one text, one or more, and `ngram_keep` stores
//! the window after them; `ngram_embedding_lanes` and `ngram_put` are for the rows of several lanes, with the
//! descriptor that the linear attention's builders take (kda.rs).

use inspiral_kernel_abi::ngram_embedding::{row, BRANCHES, CHUNK, TAPS, WINDOW};

use super::copy::{concat_rows, copy};
use super::kda::{desc_ok, entries_ok, kda_win};
use super::residual::Branches;
use super::weights::same_recording;
use super::{fits, ins, product, row_stride};
use crate::lk::{DstEff, Eff, Lk};
use crate::rec::{Desc, Ext, Out, Rec, Recording, Tn};
use crate::tensor::Ty;

/// The branches of the stream, as a dim.
const B: i64 = BRANCHES as i64;

/// The rows of a token's convolution, its own the last, and those of a lane's window.
const ALL: i64 = WINDOW as i64;
const KEPT: i64 = ALL - 1;

/// The layer's weights but for its two matrices, checked once, where the value is made: the three norms F32 `[4·d]`, in
/// which an f16 and a bf16 are exact, and `conv` F16 [4, 4·d], the taps of a value side by side and the token's own the
/// last, each contiguous, and the norms' epsilon.
#[derive(Clone, Copy)]
pub struct NgramEmbedding {
    query_norm: Tn,
    key_norm: Tn,
    conv_norm: Tn,
    conv: Tn,
    width: i64,
    eps: f32,
    of: Recording,
}

impl NgramEmbedding {
    /// Err if the tensors are not one layer's, for a d that the kernels do not divide, and for an epsilon that is not a
    /// finite number above 0.
    pub fn new(ctx: &Rec, query_norm: Tn, key_norm: Tn, conv_norm: Tn, conv: Tn, eps: f32)
               -> Result<NgramEmbedding, String> {
        let norms = [query_norm, key_norm, conv_norm].map(|t| ctx.d(t));
        let (taps, width) = (ctx.d(conv), norms[0].ne[0]);
        let sizes = width > 0 && width % (B * CHUNK as i64) == 0 && fits::<u32>(width).is_ok();
        let norm = |d: &Desc| d.ty == Ty::F32 && d.ne == [width, 1, 1, 1] && d.contiguous();
        let ok = sizes && norms.iter().all(norm) && taps.ty == Ty::F16 && taps.ne == [TAPS as i64, width, 1, 1]
            && taps.contiguous() && eps.is_finite() && eps > 0.0;
        if !ok {
            return Err(format!("ngram::NgramEmbedding: three norms F32 [{B} d] and conv F16 [{TAPS}, {B} d], \
                                contiguous, d a multiple of {CHUNK}, eps {eps} finite and above 0; got {norms:?}, \
                                {taps:?}"));
        }
        Ok(NgramEmbedding { query_norm, key_norm, conv_norm, conv, width, eps, of: ctx.recording() })
    }

    /// The floats of a token's row, the channels of a lane's window.
    fn row(&self) -> Result<i64, String> { Ok(i64::from(row(fits(self.width / B)?))) }
}

/// The rows that `ngram_embedding` read, those of the window before its tokens first. `ngram_keep` stores a window of
/// them.
#[must_use = "without ngram_keep the next tokens read the window of before these"]
pub struct NgramRows {
    /// F32 [row, 9 + tokens] contiguous
    rows: Tn,
    of: Recording,
}

/// The stream after the n-gram embedding, for the next tokens of one text. x is the stream before it, [d, 4, rows]; key
/// F32 [4·d, rows] and value F32 [d, rows] the products of the layer's matrices with the tokens' embeddings, each with
/// its rows at one stride, so that both may be columns of one product; `window` F32 [9, d + 8] contiguous, as the
/// tokens before these left it, or zeros before a text's first token. The layer adds `gate · value + silu(c)` to each
/// branch, c the convolution (`abi::ngram_embedding`; crates/qwen4 has the formulas). A token's values do not depend on
/// how a text is cut into calls, bit for bit, as long as its key and its value do not. At most 2^32 − 256 floats, d + 8
/// for each token: more are an Err, here or at the run, as `concat_rows`' are.
///
/// The window stays as it is until `ngram_keep` stores the one after these tokens, or after some of them.
pub fn ngram_embedding(ctx: &Rec, x: Branches, key: Tn, value: Tn, w: &NgramEmbedding, window: Tn)
                       -> Result<(Branches, NgramRows), String> {
    let what = "ngram::ngram_embedding";
    let rows = gated(ctx, what, &x, key, value, w)?;
    window_ok(ctx, what, window, w.row()?)?;
    let rows = concat_rows(ctx, ctx.permute(window, [1, 0, 2, 3])?, rows)?;
    Ok((convolved(ctx, &x, rows, false, w)?, NgramRows { rows, of: ctx.recording() }))
}

/// Stores in `window`, F32 [9, d + 8] contiguous, the window after the first `end` of the tokens that `rows` are of: 0
/// leaves what was there before them, and with all of them the next tokens of the text can follow. The window may be
/// the one that `ngram_embedding` read: the store comes after that read.
///
/// The node is the window, as `copy`'s is, and nothing is stored unless the plan has it: as a sink, or as the window of
/// the next `ngram_embedding` in this recording. That one takes the node and not `window`, which has no order to this
/// store: it would read the window of before these tokens.
pub fn ngram_keep(ctx: &Rec, rows: &NgramRows, window: Tn, end: i64) -> Result<Tn, String> {
    let what = "ngram::ngram_keep";
    same_recording(ctx, rows.of, what)?;
    let d = ctx.d(rows.rows);
    let tokens = d.ne[1] - KEPT;
    if !(0..=tokens).contains(&end) { return Err(format!("{what}: after {end} of {tokens} tokens")); }
    window_ok(ctx, what, window, d.ne[0])?;
    let kept = ctx.view_2d(rows.rows, d.ne[0], KEPT, d.nb[1], end as usize * d.nb[1])?;
    copy(ctx, ctx.permute(kept, [1, 0, 2, 3])?, window)
}

/// `ngram_embedding` for the rows of several lanes, each the next tokens of its own text: `windows` F32 [9, d + 8,
/// lanes], and the descriptor and its `entries` as `kda_win` takes them. Gives the stream, whose rows that no entry
/// names are not defined, and the rows' windows with their own rows, F32 [10, d + 8, rows], from which `ngram_put`
/// stores what the lanes keep. No lane belongs to two entries: the rows of the second would not see the tokens of the
/// first.
///
/// # Safety
/// In every run, each of the first `entries` entries of `desc` whose row count is not 0 names a lane of `windows`: 0 <=
/// lane < lanes. The kernel reads the lane's window and does not check it.
#[allow(clippy::too_many_arguments)]
pub unsafe fn ngram_embedding_lanes(ctx: &Rec, x: Branches, key: Tn, value: Tn, w: &NgramEmbedding, windows: Tn,
                                    desc: Tn, entries: u32) -> Result<(Branches, Tn), String> {
    let what = "ngram::ngram_embedding_lanes";
    let rows = gated(ctx, what, &x, key, value, w)?;
    windows_ok(ctx, what, windows, w.row()?)?;
    let win = kda_win(ctx, rows, windows, desc, entries)?;
    Ok((convolved(ctx, &x, win, true, w)?, win))
}

/// Each entry's lane keeps its window as of the entry's last row: `kda_put` without a state. `windows` and `win` are
/// those of `ngram_embedding_lanes`; with the rows that a lane keeps in place of all of them, and `win` of the plan
/// before, it takes the window back after refused tokens. An entry of no rows leaves its lane as it is, so this cannot
/// take back all of a lane's tokens. The node is one unused element, a fresh one or at `sink`'s address. No lane
/// belongs to two entries.
///
/// # Safety
/// In every run, for each of the first `entries` entries of `desc`, (lane, row0, n, plane0), either n = 0 or:
/// - 0 <= lane < the lanes in `windows`;
/// - 0 <= row0 + n − 1 < the rows of `win`.
///
/// The kernel reads and writes there and does not check any of it.
pub unsafe fn ngram_put(ctx: &Rec, windows: Tn, win: Tn, desc: Tn, entries: u32, sink: Option<&Ext>)
                        -> Result<Tn, String> {
    let what = "ngram::ngram_put";
    entries_ok(entries)?;
    let (dwin, ddesc) = (ctx.d(win), ctx.d(desc));
    let n = dwin.ne[1];
    windows_ok(ctx, what, windows, n)?;
    if dwin.ty != Ty::F32 || dwin.ne != [ALL, n, dwin.ne[2], 1] || !dwin.contiguous() || !desc_ok(&ddesc) {
        return Err(format!("{what}: win F32 [{ALL}, {n}, rows] and desc I32 [4, 8], contiguous; got {dwin:?}, \
                            {ddesc:?}"));
    }
    // the launch takes a state and planes too, which it does not touch without `restore`; not `windows` in their place,
    // as it writes those
    let src = [(windows, Eff::OutPart), (win, Eff::Order), (win, Eff::Order), (win, Eff::In), (desc, Eff::In)];
    ctx.node(Lk::KdaPut { entries, state_len: 1, restore: false }, Ty::F32, &[1], &src,
             sink.map_or(Out::New, Out::Into), DstEff::Unwritten, "ngram_put")
}

/// Err unless `t` is the window of one lane, for rows of `n` floats.
fn window_ok(ctx: &Rec, what: &str, t: Tn, n: i64) -> Result<(), String> {
    let d = ctx.d(t);
    if d.ty == Ty::F32 && d.ne == [KEPT, n, 1, 1] && d.contiguous() { return Ok(()); }
    Err(format!("{what}: a window F32 [{KEPT}, {n}] contiguous; got {d:?}"))
}

/// `window_ok` of the windows of any number of lanes.
fn windows_ok(ctx: &Rec, what: &str, t: Tn, n: i64) -> Result<(), String> {
    let d = ctx.d(t);
    if d.ty == Ty::F32 && d.ne == [KEPT, n, d.ne[2], 1] && d.ne[2] > 0 && d.contiguous() { return Ok(()); }
    Err(format!("{what}: windows F32 [{KEPT}, {n}, lanes] contiguous; got {d:?}"))
}

/// The tokens' rows, F32 [row, rows], for the builder `what`: each token's value, and for each branch its scale in the
/// convolution's input and its gate.
fn gated(ctx: &Rec, what: &str, x: &Branches, key: Tn, value: Tn, w: &NgramEmbedding) -> Result<Tn, String> {
    same_recording(ctx, x.of(), what)?;
    same_recording(ctx, w.of, what)?;
    let [dx, dk, dv] = [x.tensor(), key, value].map(|t| ctx.d(t));
    let (d, rows) = (dx.ne[0], dx.ne[2]);
    let of = |t: &Desc, n: i64| {
        row_stride(t.ty, &t.ne, &t.nb).is_some() && t.ne[0] == n
            && product::<i64>(&t.ne[1..]) == Ok(rows)
    };
    if d.checked_mul(B) != Some(w.width) || fits::<u32>(rows).is_err() || !of(&dk, w.width) || !of(&dv, d) {
        return Err(format!("{what}: a stream [{}, {B}, rows], key F32 [{}, rows] and value F32 [{}, rows], the rows of \
                            each at one stride of whole floats, rows a u32; got {dx:?}, {dk:?}, {dv:?}", w.width / B,
                           w.width, w.width / B));
    }
    // SAFETY: the launch reads each float of the stream, [d, 4, rows], the 4 d floats of each row of key and the d of
    // each of value, which have as many rows, each at the stride they lie at, and the two norms, which `NgramEmbedding`
    // holds to 4 d, and to a d that its kernel divides. It writes the d + 8 floats of each of the output's rows
    unsafe {
        ctx.node(Lk::NgramGates { eps: w.eps }, Ty::F32, &[w.row()?, rows],
                 &ins(&[x.tensor(), key, value, w.query_norm, w.key_norm]), Out::New, DstEff::Full, "ngram_gates")
    }
}

/// The stream after the layer, from the stream and the rows that `gated` made of it. `win` F32 has for each token the
/// 10 rows that end with its own: where they are `gathered`, [10, row, rows], else in one row of them all, [row, 9 +
/// rows], the 10 from row t on for token t.
fn convolved(ctx: &Rec, x: &Branches, win: Tn, gathered: bool, w: &NgramEmbedding) -> Result<Branches, String> {
    let (dx, dwin) = (ctx.d(x.tensor()), ctx.d(win));
    let (n, rows) = (w.row()?, dx.ne[2]);
    let ne = if gathered { [ALL, n, rows, 1] } else { [n, KEPT + rows, 1, 1] };
    if dwin.ty != Ty::F32 || dwin.ne != ne || !dwin.contiguous() {
        return Err(format!("ngram::convolved: windows F32 {ne:?} contiguous; got {dwin:?}"));
    }
    // SAFETY: the launch reads the stream's floats, [d, 4, rows], and conv's 4 taps and the norm of each of the 4 d
    // values, as `NgramEmbedding` holds them. Of each token's 10 rows of `win` it reads 4, each of d + 8 floats: where
    // they are gathered the token's own [10, d + 8], else the rows t to t + 9 of the 9 + rows. It reads the taps of a
    // value at once as an array of f16, which asks for no more than an f16's alignment. It writes the output,
    // contiguous and of the stream's shape
    let y = unsafe {
        ctx.node(Lk::NgramConv { gathered }, Ty::F32, &dx.ne, &ins(&[x.tensor(), win, w.conv, w.conv_norm]), Out::New,
                 DstEff::Full, "ngram_conv")
    }?;
    Branches::new(ctx, y)
}
