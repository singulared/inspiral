//! Dense linear layers call rocBLAS directly. As in Kyojin's hgemm.cu, `tune_in_model` times the available
//! solutions for each shape. The library is opened from the HIP runtime's directory and the loader checks that
//! the process still has just one HIP runtime, and the BLAS libraries beside it (`hip::still_one`). When launch
//! capture is enabled, each GEMM produces one record.
//! Only this module calls `rocblas_gemm_ex` (checked by `one_funnel` in lib.rs). The library has one handle here, which
//! the threads and streams of the process take in turn (src/shared.rs).

use std::collections::HashMap;
use std::ffi::{c_void, CStr, CString};
use std::os::raw::{c_char, c_int};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::capture::{self, Field};
use crate::registry;
use crate::hip::{self, DevBuf};
use crate::shared::{Host, On, Product, Shared, Switch};

pub type Status = c_int;

/// rocblas_operation
pub const OP_N: c_int = 111;
pub const OP_T: c_int = 112;
/// rocblas_datatype
pub const F16: c_int = 150;
pub const F32: c_int = 151;
/// rocblas_gemm_algo
pub const ALGO_STANDARD: c_int = 0;
pub const ALGO_SOLUTION_INDEX: c_int = 1;
/// rocblas_gemm_flags_check_solution_index (0x8) only validates the index and returns without computing: not a run flag
/// rocblas_atomics_mode: split-K solutions then reduce in a fixed order (deterministic)
pub const ATOMICS_NOT_ALLOWED: c_int = 0;

pub struct RocBlas {
    pub path: String,
    set_stream: unsafe extern "C" fn(Switch<'_>, *mut c_void) -> Status,
    /// rocblas_gemm_ex(handle, transA, transB, m, n, k, alpha, a, a_type, lda, b, b_type, ldb, beta, c, c_type, ldc, d,
    /// d_type, ldd, compute_type, algo, solution_index, flags)
    gemm_ex: unsafe extern "C" fn(Product<'_>, c_int, c_int, i32, i32, i32, *const c_void, *const c_void, c_int, i32,
                                  *const c_void, c_int, i32, *const c_void, *const c_void, c_int, i32, *mut c_void,
                                  c_int, i32, c_int, c_int, i32, u32) -> Status,
    /// rocblas_gemm_ex_get_solutions(the same operands up to compute_type, algo, flags, list, &size); list null: the count
    get_solutions: unsafe extern "C" fn(Host<'_>, c_int, c_int, i32, i32, i32, *const c_void, *const c_void, c_int,
                                        i32, *const c_void, c_int, i32, *const c_void, *const c_void, c_int, i32,
                                        *mut c_void, c_int, i32, c_int, c_int, u32, *mut i32, *mut i32) -> Status,
    pub version: String,
    handle: Shared,
}

extern "C" {
    fn dlopen(file: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
const RTLD_NOW: c_int = 2;

fn load() -> Result<RocBlas, String> {
    let rt = hip::get()?;
    let dir = Path::new(&rt.path).parent().ok_or("the HIP runtime's directory")?;
    let path = dir.join(hip::ROCBLAS).to_string_lossy().into_owned();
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
    let version_size: unsafe extern "C" fn(*mut usize) -> Status = unsafe { std::mem::transmute(sym("rocblas_get_version_string_size")?) };
    let version_string: unsafe extern "C" fn(*mut c_char, usize) -> Status = unsafe { std::mem::transmute(sym("rocblas_get_version_string")?) };
    let mut size = 0usize;
    let mut version = String::new();
    if unsafe { version_size(&mut size) } == 0 && size > 0 {
        let mut buf = vec![0u8; size];
        if unsafe { version_string(buf.as_mut_ptr() as *mut c_char, size) } == 0 {
            version = CStr::from_bytes_until_nul(&buf).map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        }
    }
    type Create = unsafe extern "C" fn(*mut *mut c_void) -> Status;
    type SetMode = unsafe extern "C" fn(*mut c_void, c_int) -> Status;
    type SetSize = unsafe extern "C" fn(*mut c_void, usize) -> Status;
    let (create, set_atomics_mode, set_device_memory_size) = unsafe {
        (std::mem::transmute::<*mut c_void, Create>(sym("rocblas_create_handle")?),
         std::mem::transmute::<*mut c_void, SetMode>(sym("rocblas_set_atomics_mode")?),
         std::mem::transmute::<*mut c_void, SetSize>(sym("rocblas_set_device_memory_size")?))
    };
    let (set_stream, gemm_ex, get_solutions) =
        (sym("rocblas_set_stream")?, sym("rocblas_gemm_ex")?, sym("rocblas_gemm_ex_get_solutions")?);
    let mut handle = std::ptr::null_mut();
    check(unsafe { create(&mut handle) }, "rocblas_create_handle")?;
    check(unsafe { set_atomics_mode(handle, ATOMICS_NOT_ALLOWED) }, "rocblas_set_atomics_mode")?;
    // the handle's device memory allocated here, once, and never grown: no GEMM allocates after startup
    check(unsafe { set_device_memory_size(handle, WORKSPACE) }, "rocblas_set_device_memory_size")?;
    Ok(unsafe {
        RocBlas {
            set_stream: std::mem::transmute(set_stream),
            gemm_ex: std::mem::transmute(gemm_ex),
            get_solutions: std::mem::transmute(get_solutions),
            version,
            handle: Shared::new(handle),
            path,
        }
    })
}

/// Device memory the handle owns (its workspace), fixed at load: static memory, nothing on the device after startup.
pub const WORKSPACE: usize = 32 << 20;

/// rocBLAS with its own handle (atomics off, the workspace fixed), resolved once (after the GPU `Backend` exists).
pub fn get() -> Result<&'static RocBlas, String> {
    hip::get()?; // its Err, before a HIP runtime is loaded, is not kept
    static RB: OnceLock<Result<RocBlas, String>> = OnceLock::new();
    RB.get_or_init(load).as_ref().map_err(|e| e.clone())
}

fn check(s: Status, what: &str) -> Result<(), String> {
    if s == 0 { Ok(()) } else { Err(format!("{what}: rocblas_status {s}")) }
}

impl RocBlas {
    /// The handle for products on `stream`, which it is set to.
    fn on(&self, stream: *mut c_void) -> Result<On<'_>, String> {
        self.handle.on(stream, |h| check(unsafe { (self.set_stream)(h, stream) }, "rocblas_set_stream"))
    }
}

/// One dense linear's GEMM in ggml's terms: y `[m][n]` (n fastest, `out` F16 or F32) = x `[m][k]` f16 (rows `ldx`
/// apart, at least k) · W, accumulated in `compute` (F16 or F32). W f16 is ggml's `[k, n]` (k fastest: column-major
/// D (n × m, ld n) = Aᵀ · B, A = W k × n ld k, TN), or with `w_nk` stored `[k][n]` (n fastest, Kyojin's layout:
/// D = A · B, A = W n × k ld n, NN); B = x (k × m, ld ldx).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Gemm {
    pub k: i32,
    pub n: i32,
    pub m: i32,
    pub ldx: i32,
    pub out: c_int,
    pub compute: c_int,
    pub w_nk: bool,
}

impl Gemm {
    /// transA and lda for the weight's layout
    fn a(&self) -> (c_int, i32) { if self.w_nk { (OP_N, self.n) } else { (OP_T, self.k) } }

    /// alpha 1 and beta 0 in the compute type (rocBLAS reads them as that type; host pointer mode)
    fn scalars(&self) -> ([u8; 4], [u8; 4]) {
        if self.compute == F16 { ([0x00, 0x3c, 0, 0], [0; 4]) } else { (1f32.to_le_bytes(), 0f32.to_le_bytes()) }
    }

    /// Every solution the library has for this problem (the operands' pointers bind it). Computes nothing.
    ///
    /// # Safety
    /// `w`, `x` and `y` are device addresses of this product's operands, as `run` takes them.
    pub unsafe fn solutions(&self, rb: &RocBlas, w: *const c_void, x: *const c_void, y: *mut c_void) -> Result<Vec<i32>, String> {
        let (alpha, beta) = self.scalars();
        let (ta, lda) = self.a();
        let held = rb.handle.lock();
        let call = |list: *mut i32, size: *mut i32| (rb.get_solutions)(held.host(), ta, OP_N, self.n, self.m, self.k,
            alpha.as_ptr() as *const c_void, w, F16, lda, x, F16, self.ldx, beta.as_ptr() as *const c_void, y, self.out, self.n,
            y, self.out, self.n, self.compute, ALGO_SOLUTION_INDEX, 0, list, size);
        let mut size = 0i32;
        check(call(std::ptr::null_mut(), &mut size), "rocblas_gemm_ex_get_solutions (count)")?;
        let mut list = vec![0i32; size.max(0) as usize];
        check(call(list.as_mut_ptr(), &mut size), "rocblas_gemm_ex_get_solutions")?;
        list.truncate(size.max(0) as usize);
        Ok(list)
    }

    /// y = x · W on `stream`; `solution` None is the library's default heuristic. Returns once the product is launched.
    /// Where rocBLAS's last product here went to another stream, the device's work is waited for first.
    ///
    /// # Safety
    /// `w`, `x` and `y` are device memory of the sizes above, `y` apart from the others. Until the product is done they
    /// stay allocated, nothing writes `w` or `x`, and nothing else reads or writes `y`.
    /// `stream` is null or a stream that HIP made on the calling thread's current device (not `hipStreamPerThread`,
    /// which is another stream on each thread), and it is destroyed only after its work is done.
    pub unsafe fn run(&self, rb: &RocBlas, solution: Option<i32>, w: *const c_void, x: *const c_void, y: *mut c_void,
                      stream: *mut c_void) -> Result<(), String> {
        let (alpha, beta) = self.scalars();
        let on = rb.on(stream)?;
        let (algo, idx) = match solution { Some(s) => (ALGO_SOLUTION_INDEX, s), None => (ALGO_STANDARD, 0) };
        let (ta, lda) = self.a();
        if capture::on() {
            capture::blas("rocblas_gemm_ex", &[
                Field::N("trans_a", ta as i64), Field::N("trans_b", OP_N as i64), Field::N("m", self.n as i64),
                Field::N("n", self.m as i64), Field::N("k", self.k as i64), Field::X("alpha", &alpha),
                Field::P("a", w), Field::N("a_type", F16 as i64), Field::N("lda", lda as i64), Field::P("b", x),
                Field::N("b_type", F16 as i64), Field::N("ldb", self.ldx as i64), Field::X("beta", &beta),
                Field::P("c", y), Field::N("c_type", self.out as i64), Field::N("ldc", self.n as i64),
                Field::P("d", y), Field::N("d_type", self.out as i64), Field::N("ldd", self.n as i64),
                Field::N("compute_type", self.compute as i64), Field::N("algo", algo as i64),
                Field::N("solution_index", idx as i64), Field::N("flags", 0),
            ]);
        }
        check((rb.gemm_ex)(on.product(), ta, OP_N, self.n, self.m, self.k, alpha.as_ptr() as *const c_void, w, F16,
                           lda, x, F16, self.ldx, beta.as_ptr() as *const c_void, y, self.out, self.n, y, self.out,
                           self.n, self.compute, algo, idx, 0), "rocblas_gemm_ex")
    }
}

impl Gemm {
    /// Dense prefill GEMM with ggml's precision. Inputs, weights, accumulation and output all use f16.
    pub fn half(k: i32, n: i32, m: i32) -> Gemm { Gemm { k, n, m, ldx: k, out: F16, compute: F16, w_nk: false } }
}

/// Each tuned shape's solution, keyed (k, n, m): tuned at the ubatch's rows for the TN layout with f16 accumulation;
/// any other row count (a prompt's last, shorter chunk) or GEMM takes the library's default heuristic.
fn plans() -> &'static Mutex<HashMap<(i32, i32, i32), i32>> {
    static P: OnceLock<Mutex<HashMap<(i32, i32, i32), i32>>> = OnceLock::new();
    P.get_or_init(|| Mutex::new(HashMap::new()))
}

/// `run`'s log, off until a caller turns it on (`set_log`): the crate reads no environment, it is given its flags.
static LOG: AtomicBool = AtomicBool::new(false);

/// Log the first 64 `run`s' shapes and what they ran, or not.
pub fn set_log(on: bool) {
    LOG.store(on, Relaxed);
}

/// The GEMM `g` on `stream`, with its shape's tuned solution if it has one.
///
/// # Safety
/// As `Gemm::run`'s.
pub unsafe fn run(g: Gemm, w: *const c_void, x: *const c_void, y: *mut c_void, stream: *mut c_void) -> Result<(), String> {
    let rb = get()?;
    let tuned = !g.w_nk && g.compute == F16 && g.out == F16;
    let sol = if tuned { plans().lock().map_err(|e| e.to_string())?.get(&(g.k, g.n, g.m)).copied() } else { None };
    // the first 64 calls' shapes and what they ran (`set_log`)
    static LOGGED: AtomicUsize = AtomicUsize::new(0);
    if LOG.load(Relaxed) && LOGGED.fetch_add(1, Relaxed) < 64 {
        eprintln!("rocBLAS run {} -> {} at {} rows, {}{}: {}", g.k, g.n, g.m, if g.w_nk { "NN" } else { "TN" },
                  if g.compute == F32 { " f32 accumulation" } else { "" }, sol.map_or("default".into(), |v| format!("solution {v}")));
    }
    g.run(rb, sol, w, x, y, stream)
}

/// A dense linear to tune in the model: its shape and a way to rebuild its weight, as the graph does just before the
/// GEMM, into `w` on `stream`.
pub struct Shape<'a> {
    pub k: i32,
    pub n: i32,
    pub rebuild: Box<dyn Fn(*mut c_void, *mut c_void) -> Result<(), String> + 'a>,
}

/// At load: each shape's GEMM at `m` rows over every solution rocBLAS lists, timed as the model runs it (the
/// weight rebuilt right before, so partly in cache): one run each, then the 8 fastest and the default heuristic the
/// median of 5. A solution is kept only if it beats the default by 3% (Kyojin's margin), else the shape keeps the
/// default. The choices are cached in `cache` (rocBLAS version, k, n, m, solution or `default`, ms), so a later
/// start times no shape again: it lists the solutions of each and runs a cached one once, and tunes again only where
/// that fails. Returns a line per shape, one more where a cached solution does not run or `cache` cannot be written.
/// A size below 1 is an Err. A `rebuild` must launch kernels alone: a product there may wait for ever.
pub fn tune_in_model(shapes: &[Shape], m: i32, cache: &Path) -> Result<Vec<String>, String> {
    if let Some(s) = shapes.iter().find(|s| s.k.min(s.n).min(m) < 1) {
        return Err(format!("rocBLAS: no product to tune, {} -> {} at {m} rows", s.k, s.n));
    }
    let rb = get()?;
    let hip = hip::get()?;
    // a line: version, k, n, m, the solution or `default`, ms
    let cached: HashMap<(i32, i32, i32), Option<i32>> = std::fs::read_to_string(cache).unwrap_or_default().lines().filter_map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        if f.len() < 5 || f[0] != rb.version { return None; }
        let sol = if f[4] == "default" { None } else { Some(f[4].parse().ok()?) };
        Some(((f[1].parse().ok()?, f[2].parse().ok()?, f[3].parse().ok()?), sol))
    }).collect();
    if shapes.is_empty() { return Ok(Vec::new()); }
    let (mw, mx, my) = shapes.iter().fold((0usize, 0usize, 0usize), |a, s| {
        let (k, n, m) = (s.k as usize, s.n as usize, m as usize);
        (a.0.max(k * n), a.1.max(k * m), a.2.max(n * m))
    });
    let alloc = |halves: usize| -> Result<DevBuf, String> {
        let b = hip::alloc(halves * 2, "hipMalloc (tuning)")?;
        hip.check(unsafe { (hip.memset)(b.ptr(), 0x3c, halves * 2) }, "hipMemset (tuning)")?;
        Ok(b)
    };
    let bufs = [alloc(mw)?, alloc(mx)?, alloc(my)?];
    let [w, x, y] = bufs.each_ref().map(DevBuf::ptr);
    // the tuning's buffers to a dump's registry while they live (the launch capture sees the rebuild into w)
    for (name, p, halves) in [("w", w, mw), ("x", x, mx), ("y", y, my)] {
        registry::add(format_args!("region:rocblas.tune.{name}"), p as usize, halves * 2);
    }
    let mut stream = std::ptr::null_mut();
    hip.check(unsafe { (hip.stream_create)(&mut stream) }, "hipStreamCreate")?;
    let mut lines = Vec::new();
    let mut fresh = Vec::new();
    let mut plans = plans().lock().map_err(|e| e.to_string())?;
    let result = (|| -> Result<(), String> {
        for s in shapes {
            let g = Gemm::half(s.k, s.n, m);
            let time = |sol: Option<i32>| -> Result<f64, String> {
                (s.rebuild)(w, stream)?;
                hip.check(unsafe { (hip.stream_synchronize)(stream) }, "sync")?;
                let t0 = Instant::now();
                unsafe { g.run(rb, sol, w, x, y, stream) }?;
                hip.check(unsafe { (hip.stream_synchronize)(stream) }, "sync")?;
                Ok(t0.elapsed().as_secs_f64() * 1e3)
            };
            // listing the problem's solutions is what makes the hipBLASLt-backed ones (negative indices) runnable in this
            // process: a cached index alone fails with internal_error. Listed, it must be among them and run once.
            let sols = unsafe { g.solutions(rb, w, x, y) }?;
            if let Some(&sol) = cached.get(&(s.k, s.n, m)) {
                match sol {
                    None => {
                        lines.push(format!("{} -> {}: default (cached)", s.k, s.n));
                        continue;
                    }
                    Some(v) if sols.contains(&v) && time(Some(v)).is_ok() => {
                        plans.insert((s.k, s.n, m), v);
                        lines.push(format!("{} -> {}: solution {v} (cached)", s.k, s.n));
                        continue;
                    }
                    Some(v) => lines.push(format!("{} -> {}: cached solution {v} does not run here, tuning again", s.k, s.n)),
                }
            }
            let median5 = |sol: Option<i32>| -> Result<f64, String> {
                let mut v: Vec<f64> = (0..5).map(|_| time(sol)).collect::<Result<_, _>>()?;
                v.sort_by(|a, b| a.total_cmp(b));
                Ok(v[2])
            };
            // stage 1: one run each (a solution that fails, e.g. wanting more than the fixed workspace, is skipped)
            let mut first: Vec<(f64, i32)> = sols.iter().filter_map(|&sol| time(Some(sol)).ok().map(|ms| (ms, sol))).collect();
            first.sort_by(|a, b| a.0.total_cmp(&b.0));
            // stage 2: the 8 fastest against the default
            let base = median5(None)?;
            let mut best: Option<(f64, i32)> = None;
            for &(_, sol) in first.iter().take(8) {
                let ms = median5(Some(sol))?;
                if best.is_none_or(|b| ms < b.0) { best = Some((ms, sol)); }
            }
            let keep = best.filter(|&(ms, _)| ms < 0.97 * base);
            match keep {
                Some((ms, sol)) => {
                    lines.push(format!("{} -> {}: {ms:.3} ms, solution {sol} of {} that run (default {base:.3})", s.k, s.n, first.len()));
                    fresh.push(format!("{}\t{}\t{}\t{m}\t{sol}\t{ms:.4}", rb.version, s.k, s.n));
                    plans.insert((s.k, s.n, m), sol);
                }
                None => {
                    lines.push(format!("{} -> {}: default {base:.3} ms (best of {} {:.3})", s.k, s.n, first.len(), best.map_or(f64::NAN, |b| b.0)));
                    fresh.push(format!("{}\t{}\t{}\t{m}\tdefault\t{base:.4}", rb.version, s.k, s.n));
                }
            }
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
        match std::fs::OpenOptions::new().create(true).append(true).open(cache) {
            Ok(mut f) => { for l in &fresh { let _ = writeln!(f, "{l}"); } }
            Err(e) => lines.push(format!("(the choices not cached: {}: {e})", cache.display())),
        }
    }
    result.map(|_| lines)
}
