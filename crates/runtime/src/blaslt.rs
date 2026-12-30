//! hipBLASLt, the GEMM library of ROCm, for the dense linears at prefill: f16 weights × f16 activations
//! with f32 output, the algorithm chosen by timing. Opened from the directory of the process's HIP runtime, so the
//! loader checks that the process still has just one HIP runtime, and the BLAS libraries beside it (src/hip.rs's
//! `still_one`). When launch capture is enabled, each GEMM produces one record. `hipblasLtMatmul` is this file's
//! alone, private (lib.rs's test `one_funnel` holds it).

use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::mem::ManuallyDrop;
use std::os::raw::{c_char, c_int};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use crate::capture::{self, Field};
use crate::registry;
use crate::hip::{self, DevBuf};

pub type Status = c_int;
pub type Handle = *mut c_void;
pub type Desc = *mut c_void;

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
    pub create: unsafe extern "C" fn(*mut Handle) -> Status,
    pub matmul_desc_create: unsafe extern "C" fn(*mut Desc, c_int, c_int) -> Status,
    pub matmul_desc_set_attribute: unsafe extern "C" fn(Desc, c_int, *const c_void, usize) -> Status,
    /// hipblasLtMatrixLayoutCreate(&layout, type, rows, cols, ld)
    pub matrix_layout_create: unsafe extern "C" fn(*mut Desc, c_int, u64, u64, i64) -> Status,
    pub preference_create: unsafe extern "C" fn(*mut Desc) -> Status,
    pub preference_set_attribute: unsafe extern "C" fn(Desc, c_int, *const c_void, usize) -> Status,
    /// hipblasLtMatmulAlgoGetHeuristic(handle, desc, A, B, C, D, pref, requested, results, &returned)
    pub algo_get_heuristic: unsafe extern "C" fn(Handle, Desc, Desc, Desc, Desc, Desc, Desc, c_int, *mut Heuristic, *mut c_int) -> Status,
    /// hipblasLtMatmul(handle, desc, alpha, A, Adesc, B, Bdesc, beta, C, Cdesc, D, Ddesc, algo, workspace, bytes, stream)
    matmul: unsafe extern "C" fn(Handle, Desc, *const c_void, *const c_void, Desc, *const c_void, Desc, *const c_void,
                                 *const c_void, Desc, *mut c_void, Desc, *const Algo, *mut c_void, usize,
                                 *mut c_void) -> Status,
    pub get_version: unsafe extern "C" fn(Handle, *mut c_int) -> Status,
    pub handle: Handle,
}

unsafe impl Send for BlasLt {}
unsafe impl Sync for BlasLt {}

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
    let mut lt = unsafe {
        BlasLt {
            create: std::mem::transmute(sym("hipblasLtCreate")?),
            matmul_desc_create: std::mem::transmute(sym("hipblasLtMatmulDescCreate")?),
            matmul_desc_set_attribute: std::mem::transmute(sym("hipblasLtMatmulDescSetAttribute")?),
            matrix_layout_create: std::mem::transmute(sym("hipblasLtMatrixLayoutCreate")?),
            preference_create: std::mem::transmute(sym("hipblasLtMatmulPreferenceCreate")?),
            preference_set_attribute: std::mem::transmute(sym("hipblasLtMatmulPreferenceSetAttribute")?),
            algo_get_heuristic: std::mem::transmute(sym("hipblasLtMatmulAlgoGetHeuristic")?),
            matmul: std::mem::transmute(sym("hipblasLtMatmul")?),
            get_version: std::mem::transmute(sym("hipblasLtGetVersion")?),
            handle: std::ptr::null_mut(),
            path,
        }
    };
    let mut handle = std::ptr::null_mut();
    lt.check(unsafe { (lt.create)(&mut handle) }, "hipblasLtCreate")?;
    lt.handle = handle;
    Ok(lt)
}

/// hipBLASLt, resolved once (after the GPU `Backend` exists).
pub fn get() -> Result<&'static BlasLt, String> {
    hip::get()?; // its Err, before a HIP runtime is loaded, is not kept
    static LT: OnceLock<Result<BlasLt, String>> = OnceLock::new();
    LT.get_or_init(load).as_ref().map_err(|e| e.clone())
}

impl BlasLt {
    pub fn check(&self, s: Status, what: &str) -> Result<(), String> {
        if s == 0 { Ok(()) } else { Err(format!("{what}: hipblasStatus {s}")) }
    }
}

/// One dense linear's GEMM in ggml's terms: y `[n][m]` f32 = x `[m][k]` f16 · W, W ggml `[k, n]` f16 (k fastest).
/// Column-major for the library: D (n × m, ld n) = Aᵀ · B with A = W (k × n, ld k) and B = x (k × m, ld k).
pub struct Gemm {
    pub desc: Desc,
    pub a: Desc,
    pub b: Desc,
    pub d: Desc,
    /// the shape, which the descriptors hold where only the library reads it: for the launch capture's line
    shape: [u64; 3],
}

impl Gemm {
    pub fn new(lt: &BlasLt, k: u64, n: u64, m: u64) -> Result<Gemm, String> {
        let mut g = Gemm { desc: std::ptr::null_mut(), a: std::ptr::null_mut(), b: std::ptr::null_mut(),
                           d: std::ptr::null_mut(), shape: [k, n, m] };
        unsafe {
            lt.check((lt.matmul_desc_create)(&mut g.desc, COMPUTE_32F, R_32F), "hipblasLtMatmulDescCreate")?;
            lt.check((lt.matmul_desc_set_attribute)(g.desc, DESC_TRANSA, &OP_T as *const i32 as *const c_void, 4), "TRANSA")?;
            lt.check((lt.matmul_desc_set_attribute)(g.desc, DESC_TRANSB, &OP_N as *const i32 as *const c_void, 4), "TRANSB")?;
            lt.check((lt.matrix_layout_create)(&mut g.a, R_16F, k, n, k as i64), "layout A")?;
            lt.check((lt.matrix_layout_create)(&mut g.b, R_16F, k, m, k as i64), "layout B")?;
            lt.check((lt.matrix_layout_create)(&mut g.d, R_32F, n, m, n as i64), "layout D")?;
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
            lt.check((lt.preference_create)(&mut pref), "hipblasLtMatmulPreferenceCreate")?;
            lt.check((lt.preference_set_attribute)(pref, PREF_MAX_WORKSPACE_BYTES, &ws as *const u64 as *const c_void, 8), "workspace")?;
            lt.check((lt.algo_get_heuristic)(lt.handle, self.desc, self.a, self.b, self.d, self.d, pref, want as c_int, out.as_mut_ptr(), &mut got),
                     "hipblasLtMatmulAlgoGetHeuristic")?;
        }
        out.truncate(got.max(0) as usize);
        Ok(out.into_iter().filter(|h| h.state == 0).collect())
    }

    /// y = x · W on `stream` with `algo`.
    pub unsafe fn run(&self, lt: &BlasLt, algo: &Algo, w: *const c_void, x: *const c_void, y: *mut c_void, workspace: *mut c_void,
                      ws_bytes: usize, stream: *mut c_void) -> Result<(), String> {
        let (alpha, beta) = (1f32, 0f32);
        if capture::on() {
            self.capture(algo, &alpha.to_le_bytes(), w, x, &beta.to_le_bytes(), y, workspace, ws_bytes);
        }
        lt.check((lt.matmul)(lt.handle, self.desc, &alpha as *const f32 as *const c_void, w, self.a, x, self.b,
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

/// A shape's GEMM with its algorithm: tuned at load (`tune_in_model`) for the ubatch's rows, else the library's first
/// candidate.
struct Plan {
    gemm: Gemm,
    algo: Algo,
}

unsafe impl Send for Plan {}
unsafe impl Sync for Plan {}

/// Workspace the plans may use: allocated once, at load (static memory: nothing on the device after startup).
pub const WORKSPACE: usize = 32 << 20;

/// Bytes written before each timed run to empty the 32 MB last-level cache (twice its size).
pub const FLUSH: usize = 64 << 20;

struct State {
    plans: HashMap<(u64, u64, u64), Arc<Plan>>,
    workspace: usize, // device pointer, 0 until `tune_in_model`
}

fn state() -> &'static Mutex<State> {
    static S: OnceLock<Mutex<State>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(State { plans: HashMap::new(), workspace: 0 }))
}

/// y `[n][m]` f32 = x `[m][k]` f16 · w (ggml `[k, n]` f16) on `stream`, with the shape's plan (made on first use if
/// `tune_in_model` did not tune it: the library's first candidate; host-side only, no allocation).
pub unsafe fn run(k: u64, n: u64, m: u64, w: *const c_void, x: *const c_void, y: *mut c_void, stream: *mut c_void) -> Result<(), String> {
    let lt = get()?;
    let (plan, ws) = {
        let mut st = state().lock().map_err(|e| e.to_string())?;
        if st.workspace == 0 { return Err("hipBLASLt: no workspace (blaslt::tune_in_model runs at load)".into()); }
        let ws = st.workspace;
        let plan = match st.plans.get(&(k, n, m)) {
            Some(p) => p.clone(),
            None => {
                let gemm = Gemm::new(lt, k, n, m)?;
                let algo = gemm.candidates(lt, WORKSPACE, 1)?.first().map(|h| h.algo)
                    .ok_or_else(|| format!("hipBLASLt: no candidate for {k} -> {n} at {m} rows"))?;
                let p = Arc::new(Plan { gemm, algo });
                st.plans.insert((k, n, m), p.clone());
                p
            }
        };
        (plan, ws)
    };
    plan.gemm.run(lt, &plan.algo, w, x, y, ws as *mut c_void, WORKSPACE, stream)
}


/// native/blaslt_ext.cpp: hipBLASLt's C++ extension behind a C ABI.
pub struct Ext {
    /// inspiral_lt_all_algos(handle, opA, opB, typeA, typeB, typeC, typeD, compute, out, cap) -> how many exist, or < 0
    pub all_algos: unsafe extern "C" fn(Handle, c_int, c_int, c_int, c_int, c_int, c_int, c_int, *mut Heuristic, c_int) -> c_int,
    pub index: unsafe extern "C" fn(*mut Algo) -> c_int,
    pub from_index: unsafe extern "C" fn(Handle, c_int, *mut Heuristic) -> c_int,
    /// inspiral_lt_supported(handle, desc, alpha, A, B, beta, C, D, algo, &workspace) -> status (binds the problem)
    pub supported: unsafe extern "C" fn(Handle, Desc, *const c_void, Desc, Desc, *const c_void, Desc, Desc, *mut Algo, *mut usize) -> Status,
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

pub fn ext() -> Result<&'static Ext, String> {
    static EXT: OnceLock<Result<Ext, String>> = OnceLock::new();
    EXT.get_or_init(load_ext).as_ref().map_err(|e| e.clone())
}

/// A dense linear to tune in the model: its shape and a way to put its weight, freshly dequantized, into `w` on `stream`.
pub struct Shape<'a> {
    pub k: u64,
    pub n: u64,
    pub dequant: Box<dyn Fn(*mut c_void, *mut c_void) -> Result<(), String> + 'a>,
}

/// At load: each shape's GEMM at `m` rows over EVERY algorithm the library has (the extension), timed as the
/// model runs it -- the weight dequantized right before (the graph dequantizes each weight just before its GEMM, so it
/// is partly still in cache). One run each, then the 8
/// fastest the median of 5. The choices are cached in `cache` (library version, k, n, m, algorithm index, ms), so a
/// later start only binds them. Returns one line per shape.
pub fn tune_in_model(shapes: &[Shape], m: u64, cache: &Path) -> Result<Vec<String>, String> {
    let lt = get()?;
    let ex = ext()?;
    let hip = hip::get()?;
    let mut version: c_int = 0;
    lt.check(unsafe { (lt.get_version)(lt.handle, &mut version) }, "hipblasLtGetVersion")?;
    let cached: HashMap<(u64, u64, u64), c_int> = std::fs::read_to_string(cache).unwrap_or_default().lines().filter_map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        (f.len() >= 5 && f[0].parse::<c_int>().ok()? == version)
            .then(|| Some(((f[1].parse().ok()?, f[2].parse().ok()?, f[3].parse().ok()?), f[4].parse().ok()?))).flatten()
    }).collect();
    let mut st = state().lock().map_err(|e| e.to_string())?;
    if st.workspace == 0 {
        // the process's, never freed: `run` gives it to every hipBLASLt GEMM
        let p = ManuallyDrop::new(hip::alloc(WORKSPACE, "hipMalloc (hipBLASLt workspace)")?).ptr();
        st.workspace = p as usize;
        // to a dump's registry: every hipBLASLt GEMM after this is given it
        registry::add(format_args!("blaslt.ws"), p as usize, WORKSPACE);
    }
    let ws = st.workspace as *mut c_void;
    let (mw, mx, my) = shapes.iter().fold((0, 0, 0), |a, s| (a.0.max(s.k * s.n), a.1.max(s.k * m), a.2.max(s.n * m)));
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
    let (alpha, beta) = (1f32, 0f32);
    let mut lines = Vec::new();
    let mut fresh = Vec::new();
    let result = (|| -> Result<(), String> {
        for s in shapes {
            let gemm = Gemm::new(lt, s.k, s.n, m)?;
            // bind an algorithm to this problem; None if it does not run it within the workspace
            let bind = |mut algo: Algo| -> Option<Algo> {
                let mut need = 0usize;
                let st = unsafe { (ex.supported)(lt.handle, gemm.desc, &alpha as *const f32 as *const c_void, gemm.a, gemm.b,
                                                 &beta as *const f32 as *const c_void, gemm.d, gemm.d, &mut algo, &mut need) };
                (st == 0 && need <= WORKSPACE).then_some(algo)
            };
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
                if unsafe { (ex.from_index)(lt.handle, idx, &mut h) } == 0 {
                    if let Some(algo) = bind(h.algo) {
                        lines.push(format!("{} -> {}: algorithm {idx} (cached)", s.k, s.n));
                        st.plans.insert((s.k, s.n, m), Arc::new(Plan { gemm, algo }));
                        continue;
                    }
                }
            }
            let mut all = vec![Heuristic::default(); 4096];
            let total = unsafe { (ex.all_algos)(lt.handle, OP_T, OP_N, R_16F, R_16F, R_32F, R_32F, COMPUTE_32F, all.as_mut_ptr(), all.len() as c_int) };
            if total < 0 { return Err(format!("hipBLASLt getAllAlgos: status {}", -total - 1)); }
            all.truncate((total as usize).min(all.len()));
            let algos: Vec<Algo> = all.iter().filter_map(|h| bind(h.algo)).collect();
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
            lines.push(format!("{} -> {}: {ms:.3} ms, algorithm {idx} of {} that run ({} in the library)", s.k, s.n, algos.len(), total));
            fresh.push(format!("{version}\t{}\t{}\t{m}\t{idx}\t{ms:.4}", s.k, s.n));
            st.plans.insert((s.k, s.n, m), Arc::new(Plan { gemm, algo }));
        }
        Ok(())
    })();
    // out of the registry, then freed: the loop drops each
    for b in bufs {
        registry::remove(b.ptr() as usize, 1);
    }
    if !fresh.is_empty() && capture::on() {
        eprintln!("{}: {} shapes timed at load, so this capture's tuning differs from run to run: pin \
                   the tuning cache to a file that holds every shape", capture::LAUNCH_DUMP, fresh.len());
    }
    if !fresh.is_empty() {
        use std::io::Write;
        let f = std::fs::OpenOptions::new().create(true).append(true).open(cache);
        match f {
            Ok(mut f) => { for l in &fresh { let _ = writeln!(f, "{l}"); } }
            Err(e) => lines.push(format!("(the choices not cached: {}: {e})", cache.display())),
        }
    }
    result.map(|_| lines)
}
