//! hipBLASLt, the GEMM library of ROCm, for the dense linears at prefill: f16 weights × f16 activations
//! with f32 output, the algorithm chosen by timing. Opened from the directory of the process's HIP runtime, so the
//! loader checks that the process still has just one HIP runtime, and the BLAS libraries beside it (src/hip.rs's
//! `still_one`). When launch capture is enabled, each GEMM produces one record. `hipblasLtMatmul` is this file's
//! alone, private (lib.rs's test `one_funnel` holds it). The threads and streams of the process take in turn the
//! library's one handle and the workspace of all its GEMMs (src/shared.rs).

use std::collections::{BTreeMap, HashMap};
use std::ffi::{c_void, CString};
use std::mem::ManuallyDrop;
use std::os::raw::{c_char, c_int};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use crate::capture::{self, Field};
use crate::registry;
use crate::hip::{self, DevBuf};
use crate::shared::{Host, Product, Shared};

pub type Status = c_int;
type Desc = *mut c_void;

/// hipDataType
pub const R_32F: c_int = 0;
pub const R_16F: c_int = 2;
/// hipblasComputeType_t
pub const COMPUTE_32F: c_int = 2;
/// hipblasOperation_t
pub const OP_N: i32 = 111;
pub const OP_T: i32 = 112;
/// hipblasLtMatmulDescAttributes_t
pub const DESC_TRANSA: c_int = 0;
pub const DESC_TRANSB: c_int = 1;
/// hipblasLtMatmulPreferenceAttributes_t
pub const PREF_MAX_WORKSPACE_BYTES: c_int = 1;

/// hipblasLtMatmulAlgo_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Algo {
    pub data: [u8; 16],
    pub max_workspace_bytes: usize,
}

/// hipblasLtMatmulHeuristicResult_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Heuristic {
    pub algo: Algo,
    pub workspace_size: usize,
    pub state: Status,
    pub waves_count: f32,
    pub reserved: [c_int; 4],
}

impl Default for Heuristic {
    fn default() -> Heuristic {
        Heuristic { algo: Algo { data: [0; 16], max_workspace_bytes: 0 }, workspace_size: 0, state: 0, waves_count: 0.0, reserved: [0; 4] }
    }
}

pub struct BlasLt {
    pub path: String,
    matmul_desc_create: unsafe extern "C" fn(*mut Desc, c_int, c_int) -> Status,
    matmul_desc_set_attribute: unsafe extern "C" fn(Desc, c_int, *const c_void, usize) -> Status,
    /// hipblasLtMatrixLayoutCreate(&layout, type, rows, cols, ld)
    matrix_layout_create: unsafe extern "C" fn(*mut Desc, c_int, u64, u64, i64) -> Status,
    preference_create: unsafe extern "C" fn(*mut Desc) -> Status,
    preference_set_attribute: unsafe extern "C" fn(Desc, c_int, *const c_void, usize) -> Status,
    /// hipblasLtMatmulAlgoGetHeuristic(handle, desc, A, B, C, D, pref, requested, results, &returned)
    algo_get_heuristic: unsafe extern "C" fn(Host<'_>, Desc, Desc, Desc, Desc, Desc, Desc, c_int, *mut Heuristic,
                                             *mut c_int) -> Status,
    /// hipblasLtMatmul(handle, desc, alpha, A, Adesc, B, Bdesc, beta, C, Cdesc, D, Ddesc, algo, workspace, bytes, stream)
    matmul: unsafe extern "C" fn(Product<'_>, Desc, *const c_void, *const c_void, Desc, *const c_void, Desc,
                                 *const c_void, *const c_void, Desc, *mut c_void, Desc, *const Algo, *mut c_void, usize,
                                 *mut c_void) -> Status,
    get_version: unsafe extern "C" fn(Host<'_>, *mut c_int) -> Status,
    handle: Shared,
}

extern "C" {
    fn memfd_create(name: *const c_char, flags: u32) -> c_int;
    fn dlopen(file: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
const RTLD_NOW: c_int = 2;
/// the extension (native/blaslt_ext.cpp) resolves its hipBLASLt symbols against this instance
const RTLD_GLOBAL: c_int = 0x100;

fn load() -> Result<BlasLt, String> {
    let rt = hip::get()?;
    let dir = Path::new(&rt.path).parent().ok_or("the HIP runtime's directory")?;
    let path = dir.join(hip::HIPBLASLT).to_string_lossy().into_owned();
    let c = CString::new(path.clone()).map_err(|e| e.to_string())?;
    let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
    if h.is_null() {
        let e = unsafe { std::ffi::CStr::from_ptr(dlerror()) }.to_string_lossy().into_owned();
        return Err(format!("dlopen {path}: {e}"));
    }
    hip::still_one(&path)?;
    let sym = |name: &str| -> Result<*mut c_void, String> {
        let n = CString::new(name).unwrap();
        let p = unsafe { dlsym(h, n.as_ptr()) };
        if p.is_null() { Err(format!("{name} not found in {path}")) } else { Ok(p) }
    };
    let create = sym("hipblasLtCreate")?;
    Ok(unsafe {
        BlasLt {
            matmul_desc_create: std::mem::transmute(sym("hipblasLtMatmulDescCreate")?),
            matmul_desc_set_attribute: std::mem::transmute(sym("hipblasLtMatmulDescSetAttribute")?),
            matrix_layout_create: std::mem::transmute(sym("hipblasLtMatrixLayoutCreate")?),
            preference_create: std::mem::transmute(sym("hipblasLtMatmulPreferenceCreate")?),
            preference_set_attribute: std::mem::transmute(sym("hipblasLtMatmulPreferenceSetAttribute")?),
            algo_get_heuristic: std::mem::transmute(sym("hipblasLtMatmulAlgoGetHeuristic")?),
            matmul: std::mem::transmute(sym("hipblasLtMatmul")?),
            get_version: std::mem::transmute(sym("hipblasLtGetVersion")?),
            handle: Shared::new(made(std::mem::transmute(create))?),
            path,
        }
    })
}

/// The library's handle.
unsafe fn made(create: unsafe extern "C" fn(*mut *mut c_void) -> Status) -> Result<*mut c_void, String> {
    let mut handle = std::ptr::null_mut();
    check(create(&mut handle), "hipblasLtCreate").map(|()| handle)
}

/// hipBLASLt, resolved once (after the GPU `Backend` exists).
pub fn get() -> Result<&'static BlasLt, String> {
    hip::get()?; // its Err, before a HIP runtime is loaded, is not kept
    static LT: OnceLock<Result<BlasLt, String>> = OnceLock::new();
    LT.get_or_init(load).as_ref().map_err(|e| e.clone())
}

fn check(s: Status, what: &str) -> Result<(), String> {
    if s == 0 { Ok(()) } else { Err(format!("{what}: hipblasStatus {s}")) }
}

/// One dense linear's GEMM in ggml's terms: y `[n][m]` f32 = x `[m][k]` f16 · W, W ggml `[k, n]` f16 (k fastest).
/// Column-major for the library: D (n × m, ld n) = Aᵀ · B with A = W (k × n, ld k) and B = x (k × m, ld k).
pub struct Gemm {
    desc: Desc,
    a: Desc,
    b: Desc,
    d: Desc,
    /// the shape, which the descriptors hold where only the library reads it: for the launch capture's line
    shape: [u64; 3],
}

impl Gemm {
    pub fn new(lt: &BlasLt, k: u64, n: u64, m: u64) -> Result<Gemm, String> {
        let mut g = Gemm { desc: std::ptr::null_mut(), a: std::ptr::null_mut(), b: std::ptr::null_mut(),
                           d: std::ptr::null_mut(), shape: [k, n, m] };
        unsafe {
            check((lt.matmul_desc_create)(&mut g.desc, COMPUTE_32F, R_32F), "hipblasLtMatmulDescCreate")?;
            check((lt.matmul_desc_set_attribute)(g.desc, DESC_TRANSA, &OP_T as *const i32 as *const c_void, 4), "TRANSA")?;
            check((lt.matmul_desc_set_attribute)(g.desc, DESC_TRANSB, &OP_N as *const i32 as *const c_void, 4), "TRANSB")?;
            check((lt.matrix_layout_create)(&mut g.a, R_16F, k, n, k as i64), "layout A")?;
            check((lt.matrix_layout_create)(&mut g.b, R_16F, k, m, k as i64), "layout B")?;
            check((lt.matrix_layout_create)(&mut g.d, R_32F, n, m, n as i64), "layout D")?;
        }
        Ok(g)
    }

    /// The library's candidates for this shape within `workspace` bytes, best guess first.
    pub fn candidates(&self, lt: &BlasLt, workspace: usize, want: usize) -> Result<Vec<Heuristic>, String> {
        let mut pref = std::ptr::null_mut();
        let ws = workspace as u64;
        let mut out = vec![Heuristic::default(); want];
        let mut got: c_int = 0;
        unsafe {
            check((lt.preference_create)(&mut pref), "hipblasLtMatmulPreferenceCreate")?;
            check((lt.preference_set_attribute)(pref, PREF_MAX_WORKSPACE_BYTES, &ws as *const u64 as *const c_void, 8), "workspace")?;
            check((lt.algo_get_heuristic)(lt.handle.lock().host(), self.desc, self.a, self.b, self.d, self.d, pref,
                                             want as c_int, out.as_mut_ptr(), &mut got),
                     "hipblasLtMatmulAlgoGetHeuristic")?;
        }
        out.truncate(got.max(0) as usize);
        Ok(out.into_iter().filter(|h| h.state == 0).collect())
    }

    /// `algo`, the library's or one bound to this shape at other rows, bound to this product, as the library requires
    /// before it runs; None if it does not run it within the workspace.
    fn bind(&self, lt: &BlasLt, ex: &Ext, mut algo: Algo) -> Option<Algo> {
        let (alpha, beta, mut need) = (1f32, 0f32, 0usize);
        let st = unsafe {
            (ex.supported)(lt.handle.lock().host(), self.desc, &alpha as *const f32 as *const c_void, self.a, self.b,
                           &beta as *const f32 as *const c_void, self.d, self.d, &mut algo, &mut need)
        };
        (st == 0 && need <= WORKSPACE).then_some(algo)
    }

    /// y = x · W on `stream` with `algo`. Returns once the product is launched. Where hipBLASLt's last product here
    /// went to another stream, the device's work is waited for first.
    ///
    /// # Safety
    /// `w`, `x`, `y` and the `ws_bytes` of `workspace` are device memory of these sizes, `y` and `workspace` apart from
    /// each other and the others. Until the product is done they stay allocated, nothing writes `w` or `x`, nothing
    /// else reads or writes `y`, and nothing but this library's products uses `workspace`. `algo` is one of
    /// `candidates`, or one that `bind` gave.
    /// `stream` is null or a stream that HIP made on the calling thread's current device (not `hipStreamPerThread`,
    /// which is another stream on each thread), and it is destroyed only after its work is done.
    pub unsafe fn run(&self, lt: &BlasLt, algo: &Algo, w: *const c_void, x: *const c_void, y: *mut c_void, workspace: *mut c_void,
                      ws_bytes: usize, stream: *mut c_void) -> Result<(), String> {
        let (alpha, beta) = (1f32, 0f32);
        let on = lt.handle.on(stream, |_| Ok(()))?; // the stream is the product's own argument
        if capture::on() {
            self.capture(algo, &alpha.to_le_bytes(), w, x, &beta.to_le_bytes(), y, workspace, ws_bytes);
        }
        check((lt.matmul)(on.product(), self.desc, &alpha as *const f32 as *const c_void, w, self.a, x, self.b,
                             &beta as *const f32 as *const c_void, y, self.d, y, self.d, algo, workspace, ws_bytes, stream), "hipblasLtMatmul")
    }

    /// The launch capture's line for `run`'s hipblasLtMatmul: the descriptors as `new` made them (A = W k × n ld k
    /// transposed, B = x k × m ld k, C = D = y n × m ld n; f16, f16, f32; 32-bit compute and scale), the scalars, the
    /// pointers, the algorithm's bytes and the workspace.
    #[allow(clippy::too_many_arguments)]
    fn capture(&self, algo: &Algo, alpha: &[u8], w: *const c_void, x: *const c_void, beta: &[u8], y: *const c_void,
               workspace: *const c_void, ws_bytes: usize) {
        let [k, n, m] = self.shape.map(|v| v as i64);
        capture::blas("hipblasLtMatmul", &[
            Field::N("transA", OP_T as i64), Field::N("transB", OP_N as i64),
            Field::N("computeType", COMPUTE_32F as i64), Field::N("scaleType", R_32F as i64), Field::X("alpha", alpha),
            Field::P("A", w), Field::N("Atype", R_16F as i64), Field::N("Arows", k), Field::N("Acols", n),
            Field::N("lda", k), Field::P("B", x), Field::N("Btype", R_16F as i64), Field::N("Brows", k),
            Field::N("Bcols", m), Field::N("ldb", k),
            Field::X("beta", beta), Field::P("C", y), Field::P("D", y), Field::N("Dtype", R_32F as i64),
            Field::N("Drows", n), Field::N("Dcols", m), Field::N("ldd", n), Field::X("algo", &algo.data),
            Field::N("algoMaxWorkspace", algo.max_workspace_bytes as i64), Field::P("workspace", workspace),
            Field::N("workspaceSize", ws_bytes as i64),
        ]);
    }
}

/// A shape's GEMM at one number of rows, with its algorithm.
struct Plan {
    gemm: Gemm,
    algo: Algo,
}

// SAFETY: a plan's descriptors are no thread's own, and once made they are only handed to the library, under its
// handle's lock
unsafe impl Send for Plan {}
unsafe impl Sync for Plan {}

/// The algorithm of a product at a number of rows that `tune_in_model` did not tune. Neither choice times anything: it
/// depends on the product's sizes and on the algorithms of the tuned rows, and those are the same in every run that
/// tunes the same rows from a cache that holds them.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Untuned {
    /// The library's first candidate, whatever was tuned. On a Radeon 8060S, with the weight in the cache, it takes 3
    /// times as long as the fastest algorithm on average, and up to 6 times.
    #[default]
    First,
    /// The algorithm of the shape's nearest tuned number of rows, by their ratio. If two are equally near, the larger
    /// one's. The library's first candidate if that algorithm does not run the product.
    Nearest,
}

/// A shape's plans, by the number of rows.
#[derive(Default)]
struct Plans {
    /// the algorithm timed there, or its cached choice
    tuned: BTreeMap<u64, Arc<Plan>>,
    /// the algorithm chosen as `untuned` has it, on first use
    other: BTreeMap<u64, Arc<Plan>>,
    untuned: Untuned,
}

/// What was tuned nearest to `m` rows, by the ratio of the two numbers. If two are equally near, the larger one's.
fn nearest<T>(tuned: &BTreeMap<u64, T>, m: u64) -> Option<&T> {
    let (below, above) = (tuned.range(..=m).next_back(), tuned.range(m..).next());
    let (Some((&b, _)), Some((&a, _))) = (below, above) else { return below.or(above).map(|(_, t)| t) };
    // a / m <= m / b
    let is_above = u128::from(a) * u128::from(b) <= u128::from(m) * u128::from(m);
    if is_above { above } else { below }.map(|(_, t)| t)
}

/// Workspace the plans may use: allocated once, at load (static memory: nothing on the device after startup).
pub const WORKSPACE: usize = 32 << 20;

/// Bytes written before each timed run to empty the 32 MB last-level cache (twice its size).
pub const FLUSH: usize = 64 << 20;

struct State {
    plans: HashMap<(u64, u64), Plans>,
    workspace: usize, // device pointer, 0 until `tune_in_model`
}

impl State {
    /// The workspace, allocated on first use: the process's, never freed, as `run` gives it to every hipBLASLt GEMM.
    fn workspace(&mut self) -> Result<*mut c_void, String> {
        if self.workspace == 0 {
            let p = ManuallyDrop::new(hip::alloc(WORKSPACE, "hipMalloc (hipBLASLt workspace)")?).ptr();
            self.workspace = p as usize;
            // to a dump's registry: every hipBLASLt GEMM after this is given it
            registry::add(format_args!("blaslt.ws"), p as usize, WORKSPACE);
        }
        Ok(self.workspace as *mut c_void)
    }

    /// The plan of k -> n at `m` rows, made on first use where it was not tuned.
    fn plan(&mut self, lt: &BlasLt, k: u64, n: u64, m: u64) -> Result<Arc<Plan>, String> {
        let plans = self.plans.entry((k, n)).or_default();
        if let Some(p) = plans.tuned.get(&m).or_else(|| plans.other.get(&m)) { return Ok(p.clone()); }
        let gemm = Gemm::new(lt, k, n, m)?;
        let near = match plans.untuned {
            Untuned::First => None,
            Untuned::Nearest => match nearest(&plans.tuned, m) {
                Some(p) => gemm.bind(lt, ext()?, p.algo),
                None => None,
            },
        };
        let algo = match near {
            Some(algo) => algo,
            None => gemm.candidates(lt, WORKSPACE, 1)?.first().map(|h| h.algo)
                .ok_or_else(|| format!("hipBLASLt: no candidate for {k} -> {n} at {m} rows"))?,
        };
        let p = Arc::new(Plan { gemm, algo });
        plans.other.insert(m, p.clone());
        Ok(p)
    }
}

fn state() -> &'static Mutex<State> {
    static S: OnceLock<Mutex<State>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(State { plans: HashMap::new(), workspace: 0 }))
}

/// y `[n][m]` f32 = x `[m][k]` f16 · w (ggml `[k, n]` f16) on `stream`, with the shape's plan (made on first use if
/// `tune_in_model` did not tune these rows, with the algorithm its `Untuned` names; host-side only, no allocation).
///
/// # Safety
/// As `Gemm::run`'s, but for the workspace and the algorithm, which are this module's.
pub unsafe fn run(k: u64, n: u64, m: u64, w: *const c_void, x: *const c_void, y: *mut c_void, stream: *mut c_void) -> Result<(), String> {
    let lt = get()?;
    let (plan, ws) = {
        let mut st = state().lock().map_err(|e| e.to_string())?;
        if st.workspace == 0 { return Err("hipBLASLt: no workspace (blaslt::tune_in_model runs at load)".into()); }
        (st.plan(lt, k, n, m)?, st.workspace)
    };
    plan.gemm.run(lt, &plan.algo, w, x, y, ws as *mut c_void, WORKSPACE, stream)
}


/// native/blaslt_ext.cpp: hipBLASLt's C++ extension behind a C ABI.
struct Ext {
    /// inspiral_lt_all_algos(handle, opA, opB, typeA, typeB, typeC, typeD, compute, out, cap) -> how many exist, or < 0
    all_algos: unsafe extern "C" fn(Host<'_>, c_int, c_int, c_int, c_int, c_int, c_int, c_int, *mut Heuristic,
                                    c_int) -> c_int,
    index: unsafe extern "C" fn(*mut Algo) -> c_int,
    from_index: unsafe extern "C" fn(Host<'_>, c_int, *mut Heuristic) -> c_int,
    /// inspiral_lt_supported(handle, desc, alpha, A, B, beta, C, D, algo, &workspace) -> status (binds the problem)
    supported: unsafe extern "C" fn(Host<'_>, Desc, *const c_void, Desc, Desc, *const c_void, Desc, Desc, *mut Algo,
                                    *mut usize) -> Status,
}

static EXT_SO: &[u8] = include_bytes!(env!("INSPIRAL_LT_EXT"));

fn load_ext() -> Result<Ext, String> {
    get()?; // hipBLASLt open, RTLD_GLOBAL: the extension's symbols resolve to it
    let name = CString::new("inspiral_lt").unwrap();
    let fd = unsafe { memfd_create(name.as_ptr(), 0) };
    if fd < 0 { return Err("memfd_create for the hipBLASLt extension".into()); }
    let path = format!("/proc/self/fd/{fd}");
    std::fs::write(&path, EXT_SO).map_err(|e| format!("writing the hipBLASLt extension: {e}"))?;
    let c = CString::new(path.clone()).unwrap();
    let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
    if h.is_null() {
        let e = unsafe { std::ffi::CStr::from_ptr(dlerror()) }.to_string_lossy().into_owned();
        return Err(format!("dlopen the hipBLASLt extension: {e}"));
    }
    let sym = |n: &str| -> Result<*mut c_void, String> {
        let cn = CString::new(n).unwrap();
        let p = unsafe { dlsym(h, cn.as_ptr()) };
        if p.is_null() { Err(format!("{n} not in the hipBLASLt extension")) } else { Ok(p) }
    };
    unsafe {
        Ok(Ext {
            all_algos: std::mem::transmute(sym("inspiral_lt_all_algos")?),
            index: std::mem::transmute(sym("inspiral_lt_index")?),
            from_index: std::mem::transmute(sym("inspiral_lt_from_index")?),
            supported: std::mem::transmute(sym("inspiral_lt_supported")?),
        })
    }
}

fn ext() -> Result<&'static Ext, String> {
    static EXT: OnceLock<Result<Ext, String>> = OnceLock::new();
    EXT.get_or_init(load_ext).as_ref().map_err(|e| e.clone())
}

/// A dense linear to tune in the model: its shape and a way to put its weight, freshly dequantized, into `w` on `stream`.
pub struct Shape<'a> {
    pub k: u64,
    pub n: u64,
    pub dequant: Box<dyn Fn(*mut c_void, *mut c_void) -> Result<(), String> + 'a>,
}

/// At load: each shape's GEMM at each number of rows in `rows` over EVERY algorithm the library has (the extension),
/// timed as the model runs it -- the weight dequantized right before (the graph dequantizes each weight just before its
/// GEMM, so it is partly still in cache). One run each, then the 8 fastest the median of 5. The choices are cached in
/// `cache` (library version, k, n, m, algorithm index, ms), so a later start only binds them. Returns one line per
/// shape and number of rows. No rows, or a size below 1 or past an i32, is an Err. A `dequant` must launch kernels
/// alone: a product there may wait for ever.
///
/// `untuned` says what the shapes' products take at all numbers of rows that were not tuned. A shape's last tuning has
/// the say, and a shape that was never tuned takes the library's first candidate. An Err leaves all choices as they
/// were.
///
/// With `Nearest`, the powers of two from 64 to a chunk's 2,048 rows are enough for 64 rows and more on a Radeon 8060S.
/// Measured on 10 shapes of Qwen4, each weight written right before its product: at 15 other numbers of rows the
/// products take 1.4 % longer on average than if each had been tuned, and none takes longer than with `First`. With
/// fewer than 64 rows most of the time goes into reading the weight, and `Nearest` can be the slower one: by up to 27 %
/// for weights of 64 MiB and more, and by up to 30 % for the 81 reads of Qwen4's gated residual, whose weights were not
/// in the cache. Where the weight lies changes which algorithm is the fastest there, so `dequant` has to leave it where
/// the model does.
pub fn tune_in_model(shapes: &[Shape], rows: &[u64], untuned: Untuned, cache: &Path) -> Result<Vec<String>, String> {
    let most = *rows.iter().max().ok_or("hipBLASLt: no number of rows to tune")?;
    // past an i32 a buffer's bytes below could wrap around
    for (s, m) in shapes.iter().flat_map(|s| rows.iter().map(move |m| (s, m))) {
        if [s.k, s.n, *m].iter().any(|v| !(1..=i32::MAX as u64).contains(v)) {
            return Err(format!("hipBLASLt: no product to tune, {} -> {} at {m} rows", s.k, s.n));
        }
    }
    let lt = get()?;
    let ex = ext()?;
    let hip = hip::get()?;
    let mut version: c_int = 0;
    check(unsafe { (lt.get_version)(lt.handle.lock().host(), &mut version) }, "hipblasLtGetVersion")?;
    let cached: HashMap<(u64, u64, u64), c_int> = std::fs::read_to_string(cache).unwrap_or_default().lines().filter_map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        (f.len() >= 5 && f[0].parse::<c_int>().ok()? == version)
            .then(|| Some(((f[1].parse().ok()?, f[2].parse().ok()?, f[3].parse().ok()?), f[4].parse().ok()?))).flatten()
    }).collect();
    let mut st = state().lock().map_err(|e| e.to_string())?;
    let ws = st.workspace()?;
    let (mw, mx, my) = shapes.iter()
        .fold((0, 0, 0), |a, s| (a.0.max(s.k * s.n), a.1.max(s.k * most), a.2.max(s.n * most)));
    if shapes.is_empty() { return Ok(Vec::new()); }
    let alloc = |bytes: u64| -> Result<DevBuf, String> {
        let b = hip::alloc(bytes as usize, "hipMalloc (tuning)")?;
        hip.check(unsafe { (hip.memset)(b.ptr(), 0x3c, bytes as usize) }, "hipMemset (tuning)")?;
        Ok(b)
    };
    let bufs = [alloc(mw * 2)?, alloc(mx * 2)?, alloc(my * 4)?];
    let [w, x, y] = bufs.each_ref().map(DevBuf::ptr);
    // the tuning's buffers to a dump's registry while they live (the launch capture sees the dequantization into w)
    for (name, p, bytes) in [("w", w, mw * 2), ("x", x, mx * 2), ("y", y, my * 4)] {
        registry::add(format_args!("region:blaslt.tune.{name}"), p as usize, bytes as usize);
    }
    let mut stream = std::ptr::null_mut();
    hip.check(unsafe { (hip.stream_create)(&mut stream) }, "hipStreamCreate")?;
    let mut lines = Vec::new();
    let mut fresh = Vec::new();
    let mut made = Vec::new();
    let result = (|| -> Result<(), String> {
        for (s, &m) in shapes.iter().flat_map(|s| rows.iter().map(move |m| (s, m))) {
            let gemm = Gemm::new(lt, s.k, s.n, m)?;
            let time = |algo: &Algo| -> Result<f64, String> {
                (s.dequant)(w, stream)?;
                hip.check(unsafe { (hip.stream_synchronize)(stream) }, "sync")?;
                let t0 = Instant::now();
                unsafe { gemm.run(lt, algo, w, x, y, ws, WORKSPACE, stream) }?;
                hip.check(unsafe { (hip.stream_synchronize)(stream) }, "sync")?;
                Ok(t0.elapsed().as_secs_f64() * 1e3)
            };
            if let Some(&idx) = cached.get(&(s.k, s.n, m)) {
                let mut h = Heuristic::default();
                if unsafe { (ex.from_index)(lt.handle.lock().host(), idx, &mut h) } == 0 {
                    if let Some(algo) = gemm.bind(lt, ex, h.algo) {
                        lines.push(format!("{} -> {} at {m} rows: algorithm {idx} (cached)", s.k, s.n));
                        made.push(((s.k, s.n), m, Plan { gemm, algo }));
                        continue;
                    }
                }
            }
            let mut all = vec![Heuristic::default(); 4096];
            let total = unsafe { (ex.all_algos)(lt.handle.lock().host(), OP_T, OP_N, R_16F, R_16F, R_32F, R_32F,
                                                 COMPUTE_32F, all.as_mut_ptr(), all.len() as c_int) };
            if total < 0 { return Err(format!("hipBLASLt getAllAlgos: status {}", -total - 1)); }
            all.truncate((total as usize).min(all.len()));
            let algos: Vec<Algo> = all.iter().filter_map(|h| gemm.bind(lt, ex, h.algo)).collect();
            // stage 1: one run each (a failing algorithm is skipped)
            let mut first: Vec<(f64, usize)> = algos.iter().enumerate().filter_map(|(i, a)| time(a).ok().map(|ms| (ms, i))).collect();
            first.sort_by(|a, b| a.0.total_cmp(&b.0));
            // stage 2: the 8 fastest, the median of 5
            let mut best: Option<(f64, usize)> = None;
            for &(_, i) in first.iter().take(8) {
                let mut v: Vec<f64> = (0..5).map(|_| time(&algos[i])).collect::<Result<_, _>>()?;
                v.sort_by(|a, b| a.total_cmp(b));
                if best.is_none_or(|b| v[2] < b.0) { best = Some((v[2], i)); }
            }
            let (ms, i) = best.ok_or_else(|| format!("hipBLASLt: no algorithm runs {} -> {} at {m} rows", s.k, s.n))?;
            let mut algo = algos[i];
            let idx = unsafe { (ex.index)(&mut algo) };
            lines.push(format!("{} -> {} at {m} rows: {ms:.3} ms, algorithm {idx} of {} that run ({total} in the \
                                library)", s.k, s.n, algos.len()));
            fresh.push(format!("{version}\t{}\t{}\t{m}\t{idx}\t{ms:.4}", s.k, s.n));
            made.push(((s.k, s.n), m, Plan { gemm, algo }));
        }
        Ok(())
    })();
    // out of the registry, then freed: the loop drops each
    for b in bufs {
        registry::remove(b.ptr() as usize, 1);
    }
    if !fresh.is_empty() && capture::on() {
        eprintln!("{}: {} products timed at load, so this capture's tuning differs from run to run: pin \
                   the tuning cache to a file that holds every shape at every tuned number of rows",
                  capture::LAUNCH_DUMP, fresh.len());
    }
    if !fresh.is_empty() {
        use std::io::Write;
        let f = std::fs::OpenOptions::new().create(true).append(true).open(cache);
        match f {
            Ok(mut f) => { for l in &fresh { let _ = writeln!(f, "{l}"); } }
            Err(e) => lines.push(format!("(the choices not cached: {}: {e})", cache.display())),
        }
    }
    result?;
    for (shape, m, plan) in made {
        let plans = st.plans.entry(shape).or_default();
        plans.untuned = untuned;
        plans.other.clear(); // chosen from what was tuned before
        plans.tuned.insert(m, Arc::new(plan));
    }
    Ok(lines)
}

/// The workspace allocated, as `tune_in_model` does, which needs the library's C++ extension.
#[cfg(test)]
pub(super) fn ready() -> Result<(), String> { state().lock().map_err(|e| e.to_string())?.workspace().map(drop) }

#[cfg(test)]
mod tests {
    use super::*;

    /// The nearest by ratio of every set of some numbers of rows, against a search through all of them
    #[test]
    fn the_nearest_rows_are_by_ratio() {
        const ROWS: [u64; 7] = [1, 3, 64, 128, 512, 2048, i32::MAX as u64];
        // how many times the one is the other, as a fraction
        let times = |a: u64, m: u64| (u128::from(a.max(m)), u128::from(a.min(m)));
        for set in 0..1u32 << ROWS.len() {
            let tuned: BTreeMap<u64, u64> = ROWS.iter().enumerate().filter(|(i, _)| set >> i & 1 == 1)
                .map(|(_, &r)| (r, r)).collect();
            for m in (1..3000).chain([4095, 4096, 2_097_151, 2_097_152, i32::MAX as u64 - 1, i32::MAX as u64]) {
                let mut best: Option<u64> = None;
                for &r in tuned.keys() {
                    // as near as the best so far, which is smaller, or nearer
                    let nearer = best.is_none_or(|b| {
                        let ((p, q), (s, t)) = (times(r, m), times(b, m));
                        p * t <= s * q
                    });
                    if nearer { best = Some(r); }
                }
                assert_eq!(nearest(&tuned, m).copied(), best, "{m} rows, of {:?}", tuned.keys());
            }
        }
        // between two powers of two, from their geometric mean on the larger
        let tuned = BTreeMap::from([(64, 'a'), (128, 'b'), (512, 'c')]);
        let near = [1, 90, 91, 255, 256, 9999].map(|m| nearest(&tuned, m).copied());
        assert_eq!(near, ['a', 'a', 'b', 'b', 'c', 'c'].map(Some));
    }
}
