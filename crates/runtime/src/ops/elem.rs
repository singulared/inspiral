//! The elem builders: the embedding, add, row gather, scale, the small matrix product, softmax and SwiGLU. Their
//! launches are ops.rs's.

use super::{fits, ins, product, row_stride, strided};
use crate::lk::{DstEff, Lk};
use crate::rec::{Out, Rec, Tn};
use crate::tensor::Ty;

/// The embedding, ggml's get_rows on the Q8_0 table then its repeat into `copies` streams, as one Rust kernel, bit for
/// bit (`kernels::embed_q8`): table Q8_0 [d, vocab], ids I32 `[rows]` contiguous; y F32 [d, copies, rows].
///
/// # Safety
/// In every run, each of `ids` is a row of `table`: 0 <= id < vocab. The kernel does not check it.
pub unsafe fn embed_q8(ctx: &Rec, table: Tn, ids: Tn, copies: i64) -> Result<Tn, String> {
    let (t, dids) = (ctx.d(table), ctx.d(ids));
    let d = t.ne[0];
    let ok = t.ty == Ty::Q8_0 && d % 32 == 0 && t.nb[1] == (d / 32 * 34) as usize && dids.ty == Ty::I32
        && dids.contiguous() && copies > 0;
    if !ok { return Err("elem::embed_q8: table Q8_0 with whole blocks a row, ids I32 contiguous".into()); }
    let rows = dids.nelements();
    ctx.node(Lk::EmbedQ8, Ty::F32, &[d, copies, rows, 1], &ins(&[table, ids]), Out::New, DstEff::Full, "embed_q8")
}

/// ggml's add of two contiguous f32 tensors of one shape, as a Rust kernel (`kernels::add_f32`). At most
/// 2^32 − 256 floats: more are an Err, here or at the run.
pub fn add(ctx: &Rec, a: Tn, b: Tn) -> Result<Tn, String> {
    let (da, db) = (ctx.d(a), ctx.d(b));
    let f32_contig = |t: Tn| { let t = ctx.d(t); t.ty == Ty::F32 && t.contiguous() };
    if !(f32_contig(a) && f32_contig(b) && da.same_shape(&db) && fits::<u32>(da.nelements()).is_ok()) {
        return Err(format!("elem::add: a and b F32, contiguous, of one shape, its count a u32; a {:?}", da.ne));
    }
    // SAFETY: the launch goes over `nelements` floats of a, b and the output, each of that many and contiguous
    unsafe { ctx.node(Lk::Add, Ty::F32, &da.ne, &ins(&[a, b]), Out::New, DstEff::Full, "add") }
}

/// ggml's get_rows into f32 as a Rust kernel (`kernels::gather_rows`): x F32 or F16 [d, n] (rows at one stride; f16
/// converts exactly), idx I32 `[m]` contiguous; y F32 [d, m].
///
/// # Safety
/// In every run, each of `idx` is a row of `x`: 0 <= idx < n. The kernel does not check it.
pub unsafe fn gather_rows(ctx: &Rec, x: Tn, idx: Tn) -> Result<Tn, String> {
    let t = ctx.d(x);
    let didx = ctx.d(idx);
    let rows_ok = (t.ty == Ty::F32 || t.ty == Ty::F16) && t.nb[0] == t.ty.size()
        && t.ne[2] * t.ne[3] == 1 && t.nb[1] % t.nb[0] == 0;
    let ok = rows_ok && didx.ty == Ty::I32 && didx.contiguous();
    if !ok { return Err("elem::gather_rows: x F32 or F16 [d, n], idx I32 contiguous".into()); }
    ctx.node(Lk::GatherRows, Ty::F32, &[t.ne[0], didx.nelements(), 1, 1], &ins(&[x, idx]), Out::New,
             DstEff::Full, "gather_rows")
}

/// ggml's `scale(a, s)`, fma(s, a, 0) over a contiguous f32 a (`kernels::scale`), at most 2^32 − 256 floats: more are
/// an Err, here or at the run.
pub fn scale(ctx: &Rec, a: Tn, s: f32) -> Result<Tn, String> {
    let da = ctx.d(a);
    if da.ty != Ty::F32 || !da.contiguous() || fits::<u32>(da.nelements()).is_err() {
        return Err(format!("elem::scale: a contiguous f32 tensor, its count a u32; a {:?}", da.ne));
    }
    // SAFETY: the launch goes over `nelements` floats of a and of the output, each of that many and contiguous
    unsafe { ctx.node(Lk::Scale { s }, Ty::F32, &da.ne, &ins(&[a]), Out::New, DstEff::Full, "scale") }
}

/// ggml's `mul_mat(w, x)` for a small F16 or F32 weight where ggml takes `mul_mat_vec_f` (gfx1151: at most 8 columns),
/// as a Rust kernel bit for bit (`kernels::mmv`). w [k, m, B] with contiguous rows, x F32 [k, n <= 8, B] with
/// contiguous rows at any column and channel strides (even), no broadcast; y F32 [m, n, B] contiguous. The kernel reads
/// an F16 weight two values at a time, so it begins at a multiple of 4 B. With an F16 weight it also rounds x to f16
/// and adds in f16 in each thread, as ggml does; with an F32 weight both stay in f32.
pub fn mmv(ctx: &Rec, w: Tn, x: Tn) -> Result<Tn, String> {
    use inspiral_kernel_abi::mmv::MAX_COLS;
    let (tw, tx) = (ctx.d(w), ctx.d(x));
    let ts = match tw.ty { Ty::F16 => 2, Ty::F32 => 4, _ => 0 };
    let ok = ts > 0 && tx.ty == Ty::F32 && tw.nb[0] == ts && tw.nb[1] % (2 * ts) == 0 && tw.nb[2] % (2 * ts) == 0
        && tw.ne[0] % 2 == 0 && tx.nb[0] == 4 && tx.nb[1] % 8 == 0 && tx.nb[2] % 4 == 0 && tw.ne[0] == tx.ne[0] && tw.ne[2] == tx.ne[2]
        && tw.ne[3] == 1 && tx.ne[3] == 1 && tx.ne[1] >= 1 && tx.ne[1] <= MAX_COLS as i64
        && ctx.begins_at(w, 4) && strided(&tw) && strided(&tx);
    if !ok {
        return Err(format!("elem::mmv: w F16/F32 [k, m, B] and x F32 [k, n <= {MAX_COLS}, B] as ggml takes \
                            mul_mat_vec_f, w at a multiple of 4 B, sizes and strides a u32; got w {tw:?} x {tx:?}"));
    }
    // SAFETY: the launch reads k elements of each row of w and of each column of x, which lie one after another, k even
    // and w's pairs whole; it steps over m rows, n columns and B channels at the two tensors' own strides, whole
    // elements that fit, and writes the output, which is contiguous and of [m, n, B] floats
    unsafe {
        ctx.node(Lk::Mmv, Ty::F32, &[tw.ne[1], tx.ne[1], tx.ne[2], 1], &ins(&[w, x]), Out::New, DstEff::Full, "mmv")
    }
}

/// ggml's soft_max_ext(x, mask, scale) without ALiBi or sinks as a Rust kernel, bit for bit (`kernels::softmax_rows`):
/// x F32 [ncols, rows...] contiguous, row r using mask row r / per_mask (mask F32 [≥ ncols, ...], all its rows at one
/// stride); y the same shape. The decode attention's scores keep their [cells, heads, tokens] order (per_mask = heads).
pub fn softmax_rows(ctx: &Rec, x: Tn, mask: Tn, scale: f32, per_mask: i64) -> Result<Tn, String> {
    use inspiral_kernel_abi::softmax_rows::MAX_COLS;
    let (t, m) = (ctx.d(x), ctx.d(mask));
    let (rows, mask_rows): (i64, i64) = (product(&t.ne[1..])?, product(&m.ne[1..])?);
    let ok = t.ty == Ty::F32 && t.contiguous() && t.ne[0] <= MAX_COLS as i64 && fits::<u32>(rows).is_ok()
        && row_stride(m.ty, &m.ne, &m.nb).is_some() && m.ne[0] >= t.ne[0] && per_mask > 0 && rows % per_mask == 0
        && mask_rows >= rows / per_mask;
    if !ok {
        return Err(format!("elem::softmax_rows: x F32 [{}, {rows}] contiguous (at most {MAX_COLS} columns), mask F32, \
                            all its rows at one stride of whole floats, one for every {per_mask} of x's; got {m:?}",
                           t.ne[0]));
    }
    let lk = Lk::SoftmaxRows { scale, per_mask: fits(per_mask)? };
    // SAFETY: the launch goes over the rows of x and of the output, contiguous and of one shape, and reads for row r
    // the first `ne[0]` floats of the mask's row r / per_mask, which it has, at the stride its rows lie at
    unsafe { ctx.node(lk, Ty::F32, &t.ne, &ins(&[x, mask]), Out::New, DstEff::Full, "softmax_rows") }
}

/// ggml's swiglu_clamp as one Rust kernel, bit for bit (`kernels::swiglu`). g and u contiguous, of one shape and one
/// type, F32 or F16; y the same. In F16 it reads the dense GEMMs' outputs and writes the next GEMM's input, which in
/// ggml are two casts to F32 and one back. At most 2^32 − 256 elements: more are an Err, here or at the run.
pub fn swiglu(ctx: &Rec, g: Tn, u: Tn, limit: f32) -> Result<Tn, String> {
    let (dg, du) = (ctx.d(g), ctx.d(u));
    let ty = dg.ty;
    let ok = (ty == Ty::F32 || ty == Ty::F16) && du.ty == ty && dg.same_shape(&du)
        && dg.contiguous() && du.contiguous() && fits::<u32>(dg.nelements()).is_ok();
    if !ok {
        return Err(format!("elem::swiglu: g and u contiguous, of one shape, its count a u32, and one type (F32 or \
                            F16); g {:?}", dg.ne));
    }
    // SAFETY: the launch goes over `nelements` elements of g, u and the output, each of that many, contiguous and of
    // the type the launch takes from the output
    unsafe { ctx.node(Lk::Swiglu { limit }, ty, &dg.ne, &ins(&[g, u]), Out::New, DstEff::Full, "swiglu") }
}
