//! hipBLAS, called the way ggml's HIP backend calls it (ggml-cuda.cu `ggml_cuda_mul_mat_cublas_impl` for f32), so a
//! product it hands to rocBLAS comes out with the same bits from a launch (decode attention's
//! two f32 products, which ggml cannot keep in its own kernels on gfx1151). The handle is made as ggml makes its own
//! (`cublasCreate`; `cublasSetMathMode` is a no-op on HIP), nothing set on it, so rocBLAS picks the same solutions.
//! Opened from the directory of the process's HIP runtime, as `rocblas` is. When launch capture is enabled,
//! each GEMM produces one record with its arguments (src/capture.rs).
//! The GEMM entries are this file's alone, private (lib.rs's test `one_funnel` holds it). The threads and streams of
//! the process take the handle in turn (src/shared.rs).

use std::ffi::{c_void, CStr, CString};
use std::os::raw::{c_char, c_int};
use std::path::Path;
use std::sync::OnceLock;

use crate::capture::{self, Field};
use super::hip;
use super::shared::{On, Product, Shared, Switch};

pub type Status = c_int;

/// hipblasOperation_t
pub const OP_N: c_int = 111;
pub const OP_T: c_int = 112;
/// hipDataType
pub const R_32F: c_int = 0;
pub const R_16F: c_int = 2;
/// hipblasComputeType_t
pub const COMPUTE_16F: c_int = 0;
pub const COMPUTE_32F: c_int = 2;
/// hipblasGemmAlgo_t
pub const GEMM_DEFAULT: c_int = 160;

pub struct HipBlas {
    set_stream: unsafe extern "C" fn(Switch<'_>, *mut c_void) -> Status,
    /// hipblasSgemm(handle, transA, transB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc)
    sgemm: unsafe extern "C" fn(Product<'_>, c_int, c_int, c_int, c_int, c_int, *const f32, *const f32, c_int,
                                *const f32, c_int, *const f32, *mut f32, c_int) -> Status,
    /// hipblasGemmStridedBatchedEx(handle, transA, transB, m, n, k, alpha, A, aType, lda, strideA, B, bType, ldb, strideB,
    /// beta, C, cType, ldc, strideC, batchCount, computeType, algo)
    gemm_strided_batched_ex: unsafe extern "C" fn(Product<'_>, c_int, c_int, c_int, c_int, c_int, *const c_void,
                                                  *const c_void, c_int, c_int, i64, *const c_void, c_int, c_int, i64,
                                                  *const c_void, *mut c_void, c_int, c_int, i64, c_int, c_int,
                                                  c_int) -> Status,
    /// hipblasGemmEx(handle, transA, transB, m, n, k, alpha, A, aType, lda, B, bType, ldb, beta, C, cType, ldc, computeType, algo)
    gemm_ex: unsafe extern "C" fn(Product<'_>, c_int, c_int, c_int, c_int, c_int, *const c_void, *const c_void, c_int,
                                  c_int, *const c_void, c_int, c_int, *const c_void, *mut c_void, c_int, c_int, c_int,
                                  c_int) -> Status,
    handle: Shared,
}

impl HipBlas {
    /// The handle for products on `stream`, which it is set to.
    fn on(&self, stream: *mut c_void) -> Result<On<'_>, String> {
        self.handle.on(stream, |h| match unsafe { (self.set_stream)(h, stream) } {
            0 => Ok(()),
            st => Err(format!("hipblasSetStream: status {st}")),
        })
    }
}

extern "C" {
    fn dlopen(file: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
const RTLD_NOW: c_int = 2;

fn load() -> Result<HipBlas, String> {
    let rt = hip::get()?;
    let dir = Path::new(&rt.path).parent().ok_or("the HIP runtime's directory")?;
    let path = dir.join(hip::HIPBLAS).to_string_lossy().into_owned();
    let c = CString::new(path.clone()).map_err(|e| e.to_string())?;
    let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
    if h.is_null() {
        let e = unsafe { CStr::from_ptr(dlerror()) }.to_string_lossy().into_owned();
        return Err(format!("dlopen {path}: {e}"));
    }
    hip::still_one(&path)?;
    let sym = |name: &str| -> Result<*mut c_void, String> {
        let n = CString::new(name).unwrap();
        let p = unsafe { dlsym(h, n.as_ptr()) };
        if p.is_null() { Err(format!("{name} not found in {path}")) } else { Ok(p) }
    };
    let create: unsafe extern "C" fn(*mut *mut c_void) -> Status =
        unsafe { std::mem::transmute(sym("hipblasCreate")?) };
    let mut handle = std::ptr::null_mut();
    let st = unsafe { create(&mut handle) };
    if st != 0 { return Err(format!("hipblasCreate: status {st}")); }
    Ok(unsafe {
        HipBlas {
            set_stream: std::mem::transmute(sym("hipblasSetStream")?),
            sgemm: std::mem::transmute(sym("hipblasSgemm")?),
            gemm_strided_batched_ex: std::mem::transmute(sym("hipblasGemmStridedBatchedEx")?),
            gemm_ex: std::mem::transmute(sym("hipblasGemmEx")?),
            handle: Shared::new(handle),
        }
    })
}

/// The library and its one handle, loaded and made on first use (a graph node's build, before any plan runs).
pub fn get() -> Result<&'static HipBlas, String> {
    hip::get()?; // its Err, before a HIP runtime is loaded, is not kept
    static HB: OnceLock<Result<HipBlas, String>> = OnceLock::new();
    HB.get_or_init(load).as_ref().map_err(|e| e.clone())
}

/// y [m, n, batch] = A^T · B per batch as ggml calls hipBLAS for f32 (`OP_T, OP_N`, alpha 1, beta 0): one batch through
/// `hipblasSgemm`, several through `hipblasGemmStridedBatchedEx` with 32-bit compute, which is what ggml chooses.
/// `lda`/`ldb` and the batch strides are in floats; C is dense (ldc = m, stride m · n). Returns once the product is
/// launched. Where hipBLAS's last product here went to another stream, the device's work is waited for first.
///
/// # Safety
/// `a`, `b` and `c` are device memory of these sizes, `c` apart from the others. Until the product is done they stay
/// allocated, nothing writes `a` or `b`, and nothing else reads or writes `c`.
/// `stream` is null or a stream that HIP made on the calling thread's current device (not `hipStreamPerThread`, which
/// is another stream on each thread), and it is destroyed only after its work is done.
#[allow(clippy::too_many_arguments)]
pub unsafe fn sgemm_like_ggml(stream: *mut c_void, m: i32, n: i32, k: i32, a: *const f32, lda: i32, stride_a: i64, b: *const f32, ldb: i32,
                              stride_b: i64, c: *mut f32, batch: i32) -> Result<(), String> {
    let hb = get()?;
    let (alpha, beta) = (1.0f32, 0.0f32);
    let on = hb.on(stream)?;
    let st = if batch == 1 {
        if capture::on() {
            capture::blas("hipblasSgemm", &[
                Field::N("transA", OP_T as i64), Field::N("transB", OP_N as i64), Field::N("m", m as i64),
                Field::N("n", n as i64), Field::N("k", k as i64), Field::X("alpha", &alpha.to_le_bytes()),
                Field::P("A", a as *const c_void), Field::N("lda", lda as i64), Field::P("B", b as *const c_void),
                Field::N("ldb", ldb as i64), Field::X("beta", &beta.to_le_bytes()), Field::P("C", c as *const c_void),
                Field::N("ldc", m as i64),
            ]);
        }
        unsafe { (hb.sgemm)(on.product(), OP_T, OP_N, m, n, k, &alpha, a, lda, b, ldb, &beta, c, m) }
    } else {
        if capture::on() {
            strided_batched(m, n, k, &alpha.to_le_bytes(), a as *const c_void, R_32F, lda, stride_a, b as *const c_void,
                            R_32F, ldb, stride_b, &beta.to_le_bytes(), c as *const c_void, R_32F, batch, COMPUTE_32F);
        }
        unsafe {
            (hb.gemm_strided_batched_ex)(on.product(), OP_T, OP_N, m, n, k, &alpha as *const f32 as *const c_void,
                                         a as *const c_void, R_32F, lda, stride_a, b as *const c_void, R_32F, ldb,
                                         stride_b, &beta as *const f32 as *const c_void, c as *mut c_void, R_32F, m,
                                         m as i64 * n as i64, batch, COMPUTE_32F, GEMM_DEFAULT)
        }
    };
    if st != 0 { Err(format!("hipBLAS GEMM {m}x{n}x{k} (batch {batch}): status {st}")) } else { Ok(()) }
}

/// The launch capture's line for a `hipblasGemmStridedBatchedEx` as both products here call it (`OP_T, OP_N`, C dense:
/// ldc = m, stride m · n, `GEMM_DEFAULT`), with its scalars' bytes in the compute type.
#[allow(clippy::too_many_arguments)]
fn strided_batched(m: i32, n: i32, k: i32, alpha: &[u8], a: *const c_void, a_type: c_int, lda: i32, stride_a: i64,
                   b: *const c_void, b_type: c_int, ldb: i32, stride_b: i64, beta: &[u8], c: *const c_void,
                   c_type: c_int, batch: i32, compute: c_int) {
    capture::blas("hipblasGemmStridedBatchedEx", &[
        Field::N("transA", OP_T as i64), Field::N("transB", OP_N as i64), Field::N("m", m as i64),
        Field::N("n", n as i64), Field::N("k", k as i64), Field::X("alpha", alpha), Field::P("A", a),
        Field::N("Atype", a_type as i64), Field::N("lda", lda as i64), Field::N("strideA", stride_a), Field::P("B", b),
        Field::N("Btype", b_type as i64), Field::N("ldb", ldb as i64), Field::N("strideB", stride_b),
        Field::X("beta", beta), Field::P("C", c), Field::N("Ctype", c_type as i64), Field::N("ldc", m as i64),
        Field::N("strideC", m as i64 * n as i64), Field::N("batchCount", batch as i64),
        Field::N("computeType", compute as i64), Field::N("algo", GEMM_DEFAULT as i64),
    ]);
}

/// y [m, n, batch] = A^T · B per batch as ggml calls hipBLAS for an F16 weight on RDNA3 (`ggml_cuda_mul_mat_cublas`
/// with F16 compute: no F32 output preferred there): f16 A and B, 16-bit compute, alpha 1 and beta 0 in f16, an f16 C;
/// `hipblasGemmEx` for one matrix, `hipblasGemmStridedBatchedEx` for several. `lda`/`ldb` and the strides in halves; C is
/// dense (ldc = m, stride m · n).
///
/// # Safety
/// As `sgemm_like_ggml`'s.
#[allow(clippy::too_many_arguments)]
pub unsafe fn hgemm_like_ggml(stream: *mut c_void, m: i32, n: i32, k: i32, a: *const u16, lda: i32, stride_a: i64, b: *const u16, ldb: i32,
                              stride_b: i64, c: *mut u16, batch: i32) -> Result<(), String> {
    let hb = get()?;
    // f16 1.0 and 0.0
    let (alpha, beta) = (0x3C00u16, 0u16);
    let (al, be) = (&alpha as *const u16 as *const c_void, &beta as *const u16 as *const c_void);
    let on = hb.on(stream)?;
    let st = if batch == 1 {
        if capture::on() {
            capture::blas("hipblasGemmEx", &[
                Field::N("transA", OP_T as i64), Field::N("transB", OP_N as i64), Field::N("m", m as i64),
                Field::N("n", n as i64), Field::N("k", k as i64), Field::X("alpha", &alpha.to_le_bytes()),
                Field::P("A", a as *const c_void), Field::N("Atype", R_16F as i64), Field::N("lda", lda as i64),
                Field::P("B", b as *const c_void), Field::N("Btype", R_16F as i64), Field::N("ldb", ldb as i64),
                Field::X("beta", &beta.to_le_bytes()), Field::P("C", c as *const c_void),
                Field::N("Ctype", R_16F as i64), Field::N("ldc", m as i64), Field::N("computeType", COMPUTE_16F as i64),
                Field::N("algo", GEMM_DEFAULT as i64),
            ]);
        }
        unsafe {
            (hb.gemm_ex)(on.product(), OP_T, OP_N, m, n, k, al, a as *const c_void, R_16F, lda, b as *const c_void,
                         R_16F, ldb, be, c as *mut c_void, R_16F, m, COMPUTE_16F, GEMM_DEFAULT)
        }
    } else {
        if capture::on() {
            strided_batched(m, n, k, &alpha.to_le_bytes(), a as *const c_void, R_16F, lda, stride_a, b as *const c_void,
                            R_16F, ldb, stride_b, &beta.to_le_bytes(), c as *const c_void, R_16F, batch, COMPUTE_16F);
        }
        unsafe {
            (hb.gemm_strided_batched_ex)(on.product(), OP_T, OP_N, m, n, k, al, a as *const c_void, R_16F, lda,
                                         stride_a, b as *const c_void, R_16F, ldb, stride_b, be, c as *mut c_void,
                                         R_16F, m, m as i64 * n as i64, batch, COMPUTE_16F, GEMM_DEFAULT)
        }
    };
    if st != 0 { Err(format!("hipBLAS f16 GEMM {m}x{n}x{k} (batch {batch}): status {st}")) } else { Ok(()) }
}
