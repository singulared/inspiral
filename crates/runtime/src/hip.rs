//! The HIP runtime of the process: the one it has mapped, or the one that [`open`] loads.
//!
//! inspiral does not link libamdhip64. Its path differs between ROCm 7.2 and ROCm 10, and a library that brings it in,
//! as ggml's HIP backend does, may leave it out of the global symbol scope. Above all there must be ONE runtime in the
//! process: a second instance would have its own streams, contexts and allocations, and a kernel launched through it
//! would know nothing of the streams and buffers of the first. The table is therefore always made of the library in
//! /proc/self/maps -- exactly one libamdhip64 must be mapped -- opened with RTLD_NOLOAD, which returns that very
//! instance or nothing, and never loads a second one.
//!
//! Where none is mapped, [`open`] loads one. It chooses no version of HIP. It opens hipBLASLt, and the HIP that the
//! dynamic linker brings with it is the one that fits ROCm's BLAS libraries: a system can have two versions of HIP, and
//! its BLAS libraries need one of them, not always the newer. `Backend::new` calls `open(None)`; [`get`] never loads a
//! library, so a program or a test that makes no GPU backend does not bring one in by accident. None is ever closed.
//!
//! Opening launch capture before the first call to [`open`] or [`get`] installs a trampoline that records each launch
//! before calling HIP. With capture off the table holds HIP's own hipModuleLaunchKernel.

use std::ffi::{c_void, CStr, CString};
use std::fs;
use std::io::ErrorKind;
use std::mem::{transmute, ManuallyDrop};
use std::os::raw::{c_char, c_int};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr::null_mut;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, OnceLock, PoisonError};

use tracing::{info, warn};

use crate::capture;

pub type HipError = c_int;
pub const MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
/// hipStreamNonBlocking: no implicit synchronization with the null stream
pub const STREAM_NON_BLOCKING: u32 = 1;

/// hipModuleLaunchKernel(f, grid xyz, block xyz, dynamic LDS bytes, stream, kernelParams, extra)
pub type LaunchKernel = unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32, u32, u32, u32, *mut c_void,
                                             *mut *mut c_void, *mut *mut c_void) -> HipError;

/// hipMemsetAsync(dst, value, bytes, stream)
pub type MemsetAsync = unsafe extern "C" fn(*mut c_void, c_int, usize, *mut c_void) -> HipError;

/// hipGetDeviceCount(&count) and hipSetDevice(device): `device`'s
type GetDeviceCount = unsafe extern "C" fn(*mut c_int) -> HipError;
type SetDevice = unsafe extern "C" fn(c_int) -> HipError;

/// The HIP entry points inspiral calls, and the library they came from.
pub struct Hip {
    pub path: String,
    /// hipMemcpyAsync(dst, src, bytes, kind, stream)
    pub memcpy_async: unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, *mut c_void) -> HipError,
    /// hipDeviceSynchronize(): host-side only; in a run only before a product, where its library's last one went to
    /// another stream (src/shared.rs)
    pub device_synchronize: unsafe extern "C" fn() -> HipError,
    pub get_error_string: unsafe extern "C" fn(HipError) -> *const c_char,
    /// hipModuleLoadData(&module, image)
    pub module_load_data: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> HipError,
    /// hipModuleGetFunction(&function, module, name)
    pub module_get_function: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> HipError,
    /// hipModuleLaunchKernel or the capture trampoline. Only the funnel and LEGACY's launchers call it.
    pub(super) module_launch_kernel: LaunchKernel,
    /// hipStreamCreate / hipStreamSynchronize: for launches on a stream of their own
    pub stream_create: unsafe extern "C" fn(*mut *mut c_void) -> HipError,
    pub stream_synchronize: unsafe extern "C" fn(*mut c_void) -> HipError,
    /// hipStreamCreateWithFlags / hipStreamDestroy: the executor's own stream
    pub stream_create_with_flags: unsafe extern "C" fn(*mut *mut c_void, u32) -> HipError,
    pub stream_destroy: unsafe extern "C" fn(*mut c_void) -> HipError,
    /// hipMalloc / hipFree / hipMemset / hipMemcpy: host-side setup and read-back only — never inside
    /// a launch. hipMalloc and hipFree are this file's alone, read by `alloc` and
    /// `DevBuf::freed`, which count them (lib.rs's test `one_allocation_funnel` holds it)
    malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> HipError,
    free: unsafe extern "C" fn(*mut c_void) -> HipError,
    pub memset: unsafe extern "C" fn(*mut c_void, c_int, usize) -> HipError,
    pub memcpy: unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> HipError,
    /// hipMemsetAsync: shift mode's poison of a vacated window (plan.rs's `vacate`) and a persistent tensor's fill
    /// (mem.rs's `fill`), on the executor's stream, host-side only
    pub memset_async: MemsetAsync,
    /// hipGetDeviceCount / hipSetDevice: the device check `device` makes, this file's alone
    get_device_count: GetDeviceCount,
    set_device: SetDevice,
}

extern "C" {
    fn dlopen(file: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
const RTLD_LAZY: c_int = 1;
const RTLD_NOW: c_int = 2;
const RTLD_NOLOAD: c_int = 4;

/// The BLAS libraries that the crate opens from the HIP runtime's directory (blaslt.rs, rocblas.rs, hipblas.rs), by
/// their sonames
pub(crate) const HIPBLASLT: &str = "libhipblaslt.so.1";
pub(crate) const ROCBLAS: &str = "librocblas.so.5";
pub(crate) const HIPBLAS: &str = "libhipblas.so.3";
/// The HIP runtime, of any version
const AMDHIP: &str = "libamdhip64";
/// HIP by its soname, which `open` asks for only where neither hipBLASLt nor rocBLAS can be opened
const AMDHIP7: &str = "libamdhip64.so.7";
/// Where ROCm's own packages and images put its libraries, not always known to the dynamic linker
const ROCM: &str = "/opt/rocm/lib";

/// The files of `library` mapped into this process, each once, of any version and with any suffix that a packager gave
/// (`libamdhip64-1a2b.so`). A line's path begins at its first `/`, may hold spaces and any bytes, and is marked where
/// its file was deleted since.
fn mapped(library: &str) -> Result<Vec<String>, String> {
    let stem = library.split_once(".so").map_or(library, |(stem, _)| stem);
    let ours = |p: &&str| {
        let rest = p.rsplit_once('/').and_then(|(_, file)| file.strip_prefix(stem));
        // libhipblaslt is not libhipblas, nor librocblas_fortran librocblas
        rest.is_some_and(|rest| !rest.starts_with(|c: char| c.is_alphanumeric() || c == '_'))
    };
    let maps = fs::read("/proc/self/maps").map_err(|e| format!("/proc/self/maps: {e}"))?;
    let mut v: Vec<String> = String::from_utf8_lossy(&maps).lines()
        .filter_map(|l| l.find('/').map(|at| &l[at..])).map(|p| p.strip_suffix(" (deleted)").unwrap_or(p))
        .filter(ours).map(String::from).collect();
    v.sort();
    v.dedup();
    Ok(v)
}

fn load() -> Result<Hip, String> {
    let libs = mapped(AMDHIP)?;
    let path = match libs.as_slice() {
        [one] => one.clone(),
        [] => return Err("no HIP runtime in the process: `hip::open` or a GPU `Backend` loads it".into()),
        many => return Err(format!("{} HIP runtimes mapped, expected one: {many:?}", many.len())),
    };
    let c = CString::new(path.clone()).map_err(|e| e.to_string())?;
    let h = unsafe { dlopen(c.as_ptr(), RTLD_LAZY | RTLD_NOLOAD) };
    if h.is_null() { return Err(format!("{path} is mapped but cannot be opened again: was the file replaced?")); }
    let sym = |name: &str| -> Result<*mut c_void, String> {
        let n = CString::new(name).unwrap();
        let p = unsafe { dlsym(h, n.as_ptr()) };
        if p.is_null() { Err(format!("{name} not found in {path}")) } else { Ok(p) }
    };
    // The capture trampoline forwards calls to this function when capture is enabled.
    let launch: LaunchKernel = unsafe { transmute(sym("hipModuleLaunchKernel")?) };
    unsafe {
        Ok(Hip {
            memcpy_async: transmute(sym("hipMemcpyAsync")?),
            device_synchronize: transmute(sym("hipDeviceSynchronize")?),
            get_error_string: transmute(sym("hipGetErrorString")?),
            module_load_data: transmute(sym("hipModuleLoadData")?),
            module_get_function: transmute(sym("hipModuleGetFunction")?),
            module_launch_kernel: capture::launcher(launch),
            stream_create: transmute(sym("hipStreamCreate")?),
            stream_synchronize: transmute(sym("hipStreamSynchronize")?),
            stream_create_with_flags: transmute(sym("hipStreamCreateWithFlags")?),
            stream_destroy: transmute(sym("hipStreamDestroy")?),
            malloc: transmute(sym("hipMalloc")?),
            free: transmute(sym("hipFree")?),
            memset: transmute(sym("hipMemset")?),
            memcpy: transmute(sym("hipMemcpy")?),
            memset_async: transmute::<*mut c_void, MemsetAsync>(sym("hipMemsetAsync")?),
            get_device_count: transmute::<*mut c_void, GetDeviceCount>(sym("hipGetDeviceCount")?),
            set_device: transmute::<*mut c_void, SetDevice>(sym("hipSetDevice")?),
            path,
        })
    }
}

/// The table, once it is made; an Err is not kept, so that a `get` before `open` spoils nothing
static HIP: OnceLock<Hip> = OnceLock::new();
/// Held while a library is loaded and the table is made, never while that is logged: a log's subscriber may ask `get`
static LOADING: Mutex<()> = Mutex::new(());

/// The table, made if it is not yet: of the HIP that is mapped or, where none is, of one that `bring` finds in
/// `places`.
fn table(places: Option<&[Option<&Path>]>) -> Result<&'static Hip, String> {
    if let Some(hip) = HIP.get() { return Ok(hip); }
    let held = LOADING.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(hip) = HIP.get() { return Ok(hip); }
    let tried = match places {
        Some(places) if mapped(AMDHIP)?.is_empty() => Some(bring(places)?),
        _ => None,
    };
    let hip = load()?;
    let hip = HIP.get_or_init(|| hip);
    drop(held);
    info!(path = %hip.path, "HIP runtime");
    if let Some(tried) = tried {
        for t in tried { info!("tried before it: {t}"); }
        if beside(hip, HIPBLASLT)?.is_none() { warn!("no {HIPBLASLT} beside it: products that need it will fail"); }
    }
    // for the kernels alone it does no harm; the BLAS libraries' loaders and `libraries` refuse it
    if let Err(e) = one_set(hip, false) { warn!("{e}"); }
    Ok(hip)
}

/// The HIP runtime that the process has mapped, resolved once. It loads none: an Err until something has.
pub fn get() -> Result<&'static Hip, String> { table(None) }

/// The HIP runtime of the process, loaded if there is none; a later call returns the same. No function of HIP is
/// called, and the GPU is not opened. `rocm` names the directory of ROCm's libraries; with None they are looked for
/// where the dynamic linker looks, then in /opt/rocm/lib. Err: no HIP found, with every library tried; more than one in
/// the process; or `rocm` does not hold the process's HIP: a process keeps the first it has, one that this call loaded
/// too.
pub fn open(rocm: Option<&Path>) -> Result<&'static Hip, String> { open_from(rocm, &[None, Some(Path::new(ROCM))]) }

/// `open`, with the places to look in where `rocm` is None: a directory, or None for the dynamic linker's own.
fn open_from(rocm: Option<&Path>, places: &[Option<&Path>]) -> Result<&'static Hip, String> {
    let rocm = rocm.map(|dir| dir.canonicalize().map_err(|e| format!("ROCm's libraries in {dir:?}: {e}")))
        .transpose()?;
    let named = [rocm.as_deref()];
    let hip = table(Some(if rocm.is_some() { &named } else { places }))?;
    if let Some(dir) = rocm.filter(|dir| !holds(dir, hip)) {
        return Err(format!("the process's HIP runtime is {}, and {} does not hold it", hip.path, dir.display()));
    }
    Ok(hip)
}

/// A HIP runtime into the process, which has none: the one that the first hipBLASLt of `places` brings, else the first
/// rocBLAS, else HIP alone, for a program that launches kernels only. The libraries tried before it, each with the
/// linker's reason; an Err holds them all.
fn bring(places: &[Option<&Path>]) -> Result<Vec<String>, String> {
    let mut tried = Vec::new();
    for name in [HIPBLASLT, ROCBLAS, AMDHIP7] {
        for dir in places {
            let file = dir.map_or(PathBuf::from(name), |d| d.join(name));
            match load_library(&file) {
                Ok(()) if mapped(AMDHIP)?.is_empty() => {
                    tried.push(format!("{}: brings no HIP runtime", file.display()));
                }
                Ok(()) => return Ok(tried),
                Err(e) => tried.push(e),
            }
        }
    }
    Err(format!("no HIP runtime found: {}", tried.join("; ")))
}

/// `file` opened, as itself or, with no `/` in it, by the dynamic linker's search. Every function it needs is looked up
/// now, so that a library that does not fit its HIP is refused here. Opened lazily, it would end the process at the
/// first call of a missing one, and its loader's own RTLD_NOW would come too late to see it.
fn load_library(file: &Path) -> Result<(), String> {
    let c = CString::new(file.as_os_str().as_bytes()).map_err(|e| format!("{}: {e}", file.display()))?;
    if !unsafe { dlopen(c.as_ptr(), RTLD_NOW) }.is_null() { return Ok(()); }
    // the linker names the file that failed: `file`, or one that it needs
    let (e, file) = (unsafe { CStr::from_ptr(dlerror()) }.to_string_lossy(), file.display().to_string());
    Err(if e.starts_with(&file) { e.into_owned() } else { format!("{file}: {e}") })
}

/// Whether `dir` holds `hip`'s file, by itself or by a link.
fn holds(dir: &Path, hip: &Hip) -> bool {
    fs::read_dir(dir).into_iter().flatten().flatten()
        .filter(|e| e.file_name().as_bytes().starts_with(AMDHIP.as_bytes()))
        .any(|e| e.path().canonicalize().is_ok_and(|file| file == Path::new(&hip.path)))
}

/// The file `name` in `hip`'s directory, with every link resolved; None where there is none.
fn beside(hip: &Hip, name: &str) -> Result<Option<PathBuf>, String> {
    let file = Path::new(&hip.path).with_file_name(name);
    match file.canonicalize() {
        Ok(file) => Ok(Some(file)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{}: {e}", file.display())),
    }
}

/// Err where a BLAS library is mapped that is not the one in `hip`'s directory, which the crate opens: another
/// installation's, or this one's from before an update. Two copies would work in one process, and `libraries` would
/// name the wrong one. One that the directory lacks is an Err only with `whole`.
fn one_set(hip: &Hip, whole: bool) -> Result<(), String> {
    for name in [HIPBLASLT, ROCBLAS, HIPBLAS] {
        let own = beside(hip, name)?;
        if own.is_none() && !whole { continue; }
        if let Some(other) = mapped(name)?.into_iter().find(|f| own.as_deref() != Some(Path::new(f))) {
            return Err(format!("{other} is open, but it is not the {name} beside HIP, {}", hip.path));
        }
    }
    Ok(())
}

/// Err where `path`, a BLAS library just opened, brought a second HIP runtime, or a BLAS library is not HIP's
/// (`one_set`).
pub(crate) fn still_one(path: &str) -> Result<(), String> {
    let runtimes = mapped(AMDHIP)?;
    if runtimes.len() != 1 { return Err(format!("{path} brought a second HIP runtime: {runtimes:?}")); }
    one_set(get()?, false)
}

/// A library of ROCm that the crate uses
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Library {
    /// what it is asked for by: a BLAS library's soname, and libamdhip64
    pub name: &'static str,
    /// its file, with every link resolved; None where it is not in HIP's directory
    pub file: Option<PathBuf>,
}

/// The process's HIP runtime, and the BLAS libraries that the crate opens from its directory: always these four in this
/// order, whether a BLAS library is open yet or not, so that two programs on one installation see the same. Err where
/// `get`'s is, where the process has another file open for one of them (`one_set`), or where a file that is there
/// cannot be resolved.
pub fn libraries() -> Result<[Library; 4], String> {
    let hip = get()?;
    one_set(hip, true)?;
    let blas = |name| beside(hip, name).map(|file| Library { name, file });
    Ok([Library { name: AMDHIP, file: Some(PathBuf::from(&hip.path)) }, blas(HIPBLASLT)?, blas(ROCBLAS)?,
        blas(HIPBLAS)?])
}

/// The device the crate runs on, device 0, made current on the calling thread: one or more devices counted, then
/// hipSetDevice(0). ggml's device init takes its first GPU and sets no device (a thread's current device is 0
/// until set). Err: the runtime's, or none counted.
pub fn device() -> Result<(), String> {
    let hip = get()?;
    let mut n = 0;
    hip.check(unsafe { (hip.get_device_count)(&mut n) }, "hipGetDeviceCount")?;
    if n < 1 { return Err(format!("hipGetDeviceCount: {n} devices")); }
    hip.check(unsafe { (hip.set_device)(0) }, "hipSetDevice")
}

impl Hip {
    /// Ok, or the runtime's name for the error.
    pub fn check(&self, e: HipError, what: &str) -> Result<(), String> {
        if e == 0 { Ok(()) } else { Err(format!("{what}: {}", self.error(e))) }
    }

    pub fn error(&self, e: HipError) -> String {
        unsafe { CStr::from_ptr((self.get_error_string)(e)).to_string_lossy().into_owned() }
    }
}

/// The funnel's counts since start: allocations and their bytes, counted where hipMalloc succeeds; and hipFree calls,
/// apart
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);
static FREES: AtomicU64 = AtomicU64::new(0);

/// Device memory from `alloc`, freed by `release` or by its drop: the crate's one hipMalloc and its one hipFree
pub struct DevBuf {
    ptr: *mut c_void,
}

/// `bytes` of device memory, counted. Err: "{what}: " and the runtime's name for the error.
pub fn alloc(bytes: usize, what: &str) -> Result<DevBuf, String> {
    let hip = get()?;
    let mut ptr = null_mut();
    hip.check(unsafe { (hip.malloc)(&mut ptr, bytes) }, what)?;
    ALLOCS.fetch_add(1, Relaxed);
    ALLOC_BYTES.fetch_add(bytes as u64, Relaxed);
    Ok(DevBuf { ptr })
}

/// The funnel's counts since start: allocations and their bytes (`alloc`'s), frees (`DevBuf`'s `release` and drop)
pub fn allocated() -> [u64; 3] { [ALLOCS.load(Relaxed), ALLOC_BYTES.load(Relaxed), FREES.load(Relaxed)] }

impl DevBuf {
    pub fn ptr(&self) -> *mut c_void { self.ptr }

    /// Freed here, with hipFree's Err, which a drop can only log
    pub fn release(self) -> Result<(), String> { ManuallyDrop::new(self).freed() }

    /// hipFree, called once: by `release` or by the drop
    fn freed(&self) -> Result<(), String> {
        FREES.fetch_add(1, Relaxed);
        // `alloc` found the runtime, which `get` keeps
        let hip = get()?;
        hip.check(unsafe { (hip.free)(self.ptr) }, "hipFree")
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        if let Err(e) = self.freed() { warn!("{e}"); }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use std::cell::Cell;
    use std::ffi::OsStr;
    use std::fs::read_link;
    use std::io::{stdin, Write};
    use std::os::unix::fs::symlink;
    use std::os::unix::process::parent_id;
    use std::process::{id, Child, Command, Stdio};
    use std::ptr;
    use std::sync::Arc;
    use std::thread;

    use tracing::span::{Attributes, Id, Record};
    use tracing::subscriber::with_default;
    use tracing::{Event, Metadata, Subscriber};

    use super::*;
    use crate::backend::{Backend, Checks, ExecOpts, Shift};
    use crate::corpus::tests::corpus_dir;
    use crate::lk::{DstEff, Eff, Lk};
    use crate::mem::{d2d, d2h, fill, h2d, in_table, owners_in_table, Unreleased};
    use crate::ops::copy;
    use crate::plan::Scratch;
    use crate::rec::{Desc, Ext, ExtKey, Out, Rec};
    use crate::tensor::Ty;
    use crate::{blaslt, hipblas, kernels, rocblas};

    /// A false HIP: every function `load` looks up counts its call and fails, hipGetErrorString names itself. `SHORT`
    /// leaves one out. The names are pasted, so that this file names no allocation entry (lib.rs's
    /// `one_allocation_funnel`).
    const HIP_SOURCE: &str = r#"
        static int calls;
        extern "C" int false_calls() { return calls; }
        extern "C" const char* hipGetErrorString(int) { return "a false HIP"; }
        #define F(name) extern "C" int hip##name() { calls++; return 1; }
        F(MemcpyAsync) F(DeviceSynchronize) F(ModuleLoadData) F(ModuleGetFunction) F(ModuleLaunchKernel)
        F(StreamCreate) F(StreamSynchronize) F(StreamCreateWithFlags) F(StreamDestroy) F(Malloc) F(Free) F(Memcpy)
        F(MemsetAsync) F(GetDeviceCount) F(SetDevice)
        #ifndef SHORT
        F(Memset)
        #endif
    "#;

    /// A false hipBLASLt that needs a function which no false HIP has
    const UNBOUND: &str = r#"
        extern "C" int hipOfAnotherVersion();
        extern "C" int hipblasLtCreate() { return hipOfAnotherVersion(); }
    "#;

    /// A library that `c++` makes of `source` in `file` under `root`, with a link of its `soname` beside it
    pub(crate) fn cxx(root: &Path, file: &str, soname: &str, source: &str, args: &[&str]) -> Child {
        let file = root.join(file);
        fs::create_dir_all(file.parent().expect("its directory")).expect("a directory");
        symlink(file.file_name().expect("a file"), file.with_file_name(soname)).expect("its soname's link");
        let mut c = Command::new("c++");
        c.args(["-shared", "-fPIC", "-nostdlib", "-fno-exceptions", "-x", "c++", "-", "-x", "none"])
            .args(["-Wl,--no-as-needed", "-Wl,-rpath,$ORIGIN", &format!("-Wl,-soname,{soname}"), "-o"]).arg(&file)
            .args(args).current_dir(root).stdin(Stdio::piped());
        let mut c = c.spawn().expect("c++");
        c.stdin.take().expect("its stdin").write_all(source.as_bytes()).expect("the source");
        c
    }

    /// False ROCm directories under `root`, as real ones are: a library's file and a link of its soname.
    /// - `both`: HIP 6 and HIP 7, and a hipBLASLt and a hipBLAS that need 6
    /// - `whole set`: HIP 7, a hipBLASLt that needs it, and rocBLAS, without hipBLAS; `link` leads to it, and `view`
    ///   holds a link to each of its files
    /// - `old`: HIP 6 and HIP 7, a rocBLAS that needs 6, and no hipBLASLt
    /// - `seven`: HIP 7 alone
    /// - `short`: HIP 7 without one function
    /// - `unbound`: HIP 7, and a hipBLASLt that needs a function it lacks
    /// - `mixed` and `lone`: a hipBLASLt and a rocBLAS, whose HIP is the one in `whole set`, and in `seven`
    /// - `bare`: a hipBLASLt that needs no HIP, and a library whose name is no UTF-8
    /// - `needy`: a hipBLASLt that needs a library which is gone
    /// - `gone`: HIP 7, for the case that deletes it
    /// - `empty`
    fn false_rocm(root: &Path) {
        let cxx = |file: &str, soname: &str, source: &str, args: &[&str]| cxx(root, file, soname, source, args);
        let built = |all: Vec<Child>| {
            for mut c in all { assert!(c.wait().expect("c++").success(), "a false library"); }
        };
        fs::create_dir_all(root.join("empty")).expect("a directory");
        let six = "libamdhip64.so.6";
        built(vec![cxx("both/libamdhip64.so.6.4", six, HIP_SOURCE, &[]),
                   cxx("both/libamdhip64.so.7.2", AMDHIP7, HIP_SOURCE, &[]),
                   cxx("old/libamdhip64.so.6.4", six, HIP_SOURCE, &[]),
                   cxx("old/libamdhip64.so.7.2", AMDHIP7, HIP_SOURCE, &[]),
                   cxx("whole set/libamdhip64.so.7.2", AMDHIP7, HIP_SOURCE, &[]),
                   cxx("seven/libamdhip64.so.7.2", AMDHIP7, HIP_SOURCE, &[]),
                   cxx("unbound/libamdhip64.so.7.2", AMDHIP7, HIP_SOURCE, &[]),
                   cxx("gone/libamdhip64.so.7.2", AMDHIP7, HIP_SOURCE, &[]),
                   cxx("short/libamdhip64.so.7.2", AMDHIP7, HIP_SOURCE, &["-DSHORT"]),
                   cxx("needy/libgone.so.1.0", "libgone.so.1", "", &[])]);
        let (whole, seven) = ("whole set/libamdhip64.so.7.2", "seven/libamdhip64.so.7.2");
        built(vec![cxx("both/libhipblaslt.so.1.2", HIPBLASLT, "", &["both/libamdhip64.so.6.4"]),
                   cxx("both/libhipblas.so.3.2", HIPBLAS, "", &["both/libamdhip64.so.6.4"]),
                   cxx("old/librocblas.so.5.2", ROCBLAS, "", &["old/libamdhip64.so.6.4"]),
                   cxx("whole set/libhipblaslt.so.1.4", HIPBLASLT, "", &[whole]),
                   cxx("whole set/librocblas.so.5.6", ROCBLAS, "", &[whole]),
                   cxx("unbound/libhipblaslt.so.1.4", HIPBLASLT, UNBOUND, &["unbound/libamdhip64.so.7.2"]),
                   cxx("mixed/libhipblaslt.so.1.3", HIPBLASLT, "", &[whole, "-Wl,-rpath,$ORIGIN/../whole set"]),
                   cxx("mixed/librocblas.so.5.3", ROCBLAS, "", &[whole, "-Wl,-rpath,$ORIGIN/../whole set"]),
                   cxx("lone/libhipblaslt.so.1.3", HIPBLASLT, "", &[seven, "-Wl,-rpath,$ORIGIN/../seven"]),
                   cxx("lone/librocblas.so.5.3", ROCBLAS, "", &[seven, "-Wl,-rpath,$ORIGIN/../seven"]),
                   cxx("bare/libhipblaslt.so.1.4", HIPBLASLT, "", &[]),
                   cxx("needy/libhipblaslt.so.1.4", HIPBLASLT, "", &["needy/libgone.so.1.0"])]);
        fs::remove_file(root.join("needy/libgone.so.1.0")).expect("a library gone");
        let bare = root.join("bare");
        fs::copy(bare.join("libhipblaslt.so.1.4"), bare.join(OsStr::from_bytes(NO_UTF8))).expect("a copy");
        fs::copy(bare.join("libhipblaslt.so.1.4"), root.join("whole set/librocblas_fortran.so")).expect("a copy");
        symlink("whole set", root.join("link")).expect("a link");
        fs::create_dir(root.join("view")).expect("a directory");
        for name in [AMDHIP7, HIPBLASLT, ROCBLAS] {
            symlink(Path::new("../whole set").join(name), root.join("view").join(name)).expect("a link");
        }
    }

    /// The name of a library in `bare`
    const NO_UTF8: &[u8] = b"lib\xFF.so";

    /// How often a function of a false HIP was called in this process, over all that are mapped
    fn calls() -> c_int {
        mapped(AMDHIP).expect("the maps").iter().map(|path| unsafe {
            let c = CString::new(path.as_str()).expect("a path");
            let f = dlsym(dlopen(c.as_ptr(), RTLD_LAZY | RTLD_NOLOAD), c"false_calls".as_ptr());
            assert!(!f.is_null(), "{path} is no false HIP");
            transmute::<*mut c_void, unsafe extern "C" fn() -> c_int>(f)()
        }).sum()
    }

    /// What `open`, `get` and `libraries` do in each case, against false libraries, each case in a process of its own
    /// (`child_open`), because a library stays: the HIP that they give or their Err, then every HIP mapped, then how
    /// often a function of HIP was called, which is never but by the kernels' load.
    #[test]
    fn open_brings_the_hip_that_fits() {
        let root = corpus_dir("hip", id());
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("a directory");
        let root = root.canonicalize().expect("its real path");
        false_rocm(&root);
        let gone = "cannot open shared object file: No such file or directory";
        let none = |dir: &str| [ROCBLAS, AMDHIP7].map(|name| format!("{dir}/{name}: {gone}")).join("; ");
        let (six, seven) = ("both/libamdhip64.so.6.4", "seven/libamdhip64.so.7.2");
        let whole = "whole set/libamdhip64.so.7.2";
        let nowhere = "Err no HIP runtime in the process: `hip::open` or a GPU `Backend` loads it";
        let files = "libamdhip64 whole set/libamdhip64.so.7.2, libhipblaslt.so.1 whole set/libhipblaslt.so.1.4, \
                     librocblas.so.5 whole set/librocblas.so.5.6, libhipblas.so.3 missing";
        let not_beside = |file: &str, name: &str, hip: &str| {
            format!("Err {file} is open, but it is not the {name} beside HIP, {hip}")
        };
        let mixed = not_beside("mixed/libhipblaslt.so.1.3", HIPBLASLT, whole);
        let cases = [
            ("both", format!("{six} [{six}] 0")),
            ("seven", format!("{seven} [{seven}] 0")),
            ("old", "old/libamdhip64.so.6.4 [old/libamdhip64.so.6.4] 0".into()),
            ("view", format!("{whole} [{whole}] 0")),
            ("empty", format!("Err no HIP runtime found: empty/{HIPBLASLT}: {gone}; {} [] 0", none("empty"))),
            ("bare", format!("Err no HIP runtime found: bare/{HIPBLASLT}: brings no HIP runtime; {} [] 0",
                             none("bare"))),
            ("needy", format!("Err no HIP runtime found: needy/{HIPBLASLT}: libgone.so.1: {gone}; {} [] 0",
                              none("needy"))),
            ("absent", "Err ROCm's libraries in \"absent\": No such file or directory (os error 2) [] 0".into()),
            ("short", format!("Err hipMemset not found in {0} [{0}] 0", "short/libamdhip64.so.7.2")),
            ("unbound", format!("{0} [{0}] 0, true", "unbound/libamdhip64.so.7.2")),
            ("mixed", format!("{whole} [{whole}] 0, INFO WARN, {mixed}, {mixed}")),
            ("custom", format!("{whole} [{whole}] 0, {}", not_beside("mixed/librocblas.so.5.3", ROCBLAS, whole))),
            ("lacks", format!("{seven} [{seven}] 0, {}", not_beside("lone/librocblas.so.5.3", ROCBLAS, seven))),
            ("a second", "Err old/librocblas.so.5 brought a second HIP runtime: [\"old/libamdhip64.so.6.4\", \
                          \"old/libamdhip64.so.7.2\"]".into()),
            ("lone", format!("{seven} [{seven}] 0, Err the process's HIP runtime is {seven}, and lone does not hold it \
                              [{seven}] 0")),
            ("mapped", format!("{whole} [{whole}] 0")),
            ("gone", format!("{0} [{0}] 0", "gone/libamdhip64.so.7.2")),
            ("two", format!("Err 2 HIP runtimes mapped, expected one: [\"{six}\", \"{seven}\"] \
                             [{six}, {seven}] 0")),
            ("get", format!("{nowhere} [] 0, {six} [{six}] 0, true")),
            ("early", format!("[true, true, true, true] [] 0, [false, false, false, false] [{whole}] 1")),
            ("again", format!("{whole} [{whole}] 0, true, true, Err the process's HIP runtime is {whole}, and both \
                               does not hold it [{whole}] 0, true")),
            ("second", format!("{whole} [{whole}] 0")),
            ("order", format!("{six} [{six}] 0")),
            ("threads", format!("true [{whole}] 0")),
            ("libraries", format!("{nowhere}, {files}, Err rocblas_get_version_string_size not found in \
                                   whole set/librocblas.so.5, {files} [{whole}] 0")),
            ("log", format!("{seven} [{seven}] 0, INFO WARN, true")),
            ("linker", format!("{whole} [{whole}] 0")),
            ("backend", format!("Err hipModuleLoadData: a false HIP [{whole}] 1")),
        ];
        let tests = module_path!().split_once("::").map_or("", |(_, path)| path);
        let exe = read_link("/proc/self/exe").expect("the test binary");
        let children: Vec<Child> = cases.iter().map(|(case, _)| {
            // the linker's own search is a process's from its start; the variable is set by the shell, for these two
            let dir = if ["linker", "backend"].contains(case) { root.join("whole set") } else { PathBuf::new() };
            let mut c = Command::new("sh");
            c.args(["-c", "HIP_VISIBLE_DEVICES=-1 LD_LIBRARY_PATH=\"$0\" exec \"$@\""]).arg(dir).arg(&exe)
                .args(["--exact", &format!("{tests}::child_open"), "--ignored", "--nocapture"]).current_dir(&root)
                .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
            let mut c = c.spawn().expect("a child");
            writeln!(c.stdin.take().expect("its stdin"), "{case}").expect("the case");
            c
        }).collect();
        let ended: Vec<_> = children.into_iter().map(|c| c.wait_with_output().expect("a child's end")).collect();
        fs::remove_dir_all(&root).expect("the directory removed");
        for ((case, want), out) in cases.iter().zip(ended) {
            let text = String::from_utf8_lossy(&out.stdout).replace(&format!("{}/", root.display()), "");
            let said = text.lines().find_map(|l| l.split_once(SAID)).map(|(_, said)| said);
            assert_eq!(said, Some(want.as_str()), "{case}: {text}{}", String::from_utf8_lossy(&out.stderr));
        }
    }

    /// A false HIP that works, on host memory. It counts its calls, each kind by a letter, and the operations begun
    /// that no wait came after, on each stream (`left`) and on the null stream (`null_left`), for which a wait for
    /// another stream is none. Each stream is one of its own: `lost` counts what is asked of one that was destroyed,
    /// and `held` the allocations there when one was last destroyed. The `nth` call of the kind `which` fails, and the
    /// operation it was to begin counts as begun, since an Err does not say that nothing was. Before a free it calls
    /// `told`. Threads call it one at a time. For a false BLAS library (shared.rs's tests) it begins a product, tells
    /// how often a stream was waited for, and whether a stream is the calling thread's own.
    pub(crate) const WORKING: &str = r#"
        static char room[1 << 26] __attribute__((aligned(4096)));
        static long used;
        static char queue[1 << 16], dead[1 << 16];
        static int left[1 << 16], waits[1 << 16], queues, lost, held, live, null_left, nth, which, at[128];
        static void (*told)();
        static int call(int c) { return ++at[c] == nth && c == which; }
        static int on(void* s) { int q = (char*)s - queue; lost += dead[q]; return q; }
        static int begun(int c, void* s) { left[on(s)]++; return call(c); }
        static void put(void* to, const void* from, long n) {
            for (long i = 0; i < n; i++) ((char*)to)[i] = ((const char*)from)[i];
        }
        static void set(void* to, int v, long n) { for (long i = 0; i < n; i++) ((char*)to)[i] = v; }
        extern "C" int false_calls(int c) { return at[c]; }
        extern "C" int false_left() {
            int all = null_left;
            for (int q = 0; q < queues; q++) all += left[q];
            return all;
        }
        extern "C" int false_lost() { return lost; }
        extern "C" int false_held() { return held; }
        extern "C" void false_start(int c, int n, void (*f)()) {
            which = c; nth = n; told = f; null_left = 0;
            for (int& l : left) l = 0;
            for (int& a : at) a = 0;
        }
        extern "C" const char* hipGetErrorString(int) { return "a false HIP"; }
        static int gate;
        struct Alone {
            Alone() { while (__sync_lock_test_and_set(&gate, 1)); }
            ~Alone() { __sync_lock_release(&gate); }
        };
        #define F(name, args, ...) extern "C" int hip##name args { Alone alone; __VA_ARGS__ }
        F(MemcpyAsync, (void* to, const void* from, long n, int, void* s), put(to, from, n); return begun('C', s);)
        F(MemsetAsync, (void* to, int v, long n, void* s), set(to, v, n); return begun('A', s);)
        F(Memset, (void* to, int v, long n), set(to, v, n); null_left++; return call('M');)
        F(Memcpy, (void* to, const void* from, long n, int), put(to, from, n); return 0;)
        F(ModuleLaunchKernel, (void*, int, int, int, int, int, int, int, void* s, void**, void**),
          return begun('K', s);)
        F(StreamSynchronize, (void* s), int q = on(s); if (call('S')) return 1; left[q] = 0; waits[q]++; return 0;)
        F(DeviceSynchronize, (), if (call('D')) return 1; null_left = 0;
          for (int q = 0; q < queues; q++) left[q] = 0, waits[q]++; return 0;)
        F(Malloc, (void** p, long n),
          if (call('N') || used + n > (long)sizeof room) return 1;
          *p = room + used; used += (n + 4095) / 4096 * 4096; live++; return 0;)
        F(Free, (void*), told(); if (--live == 0) used = 0; return call('F');)
        F(ModuleLoadData, (void** m, const void*), *m = room; return 0;)
        F(ModuleGetFunction, (void** f, void*, const char*), *f = room; return 0;)
        F(StreamCreate, (void** s), *s = queue + queues++; return 0;)
        F(StreamCreateWithFlags, (void** s, unsigned), *s = queue + queues++; return 0;)
        F(StreamDestroy, (void* s), dead[on(s)] = 1; held = live; return call('X');)
        F(GetDeviceCount, (int* n), *n = 1; return 0;)
        F(SetDevice, (int), return 0;)
        static __thread void* own;
        F(FalseOwn, (void* s), own = s; return 0;)
        F(FalseIsOwn, (void* s), return own == s;)
        F(FalseWaits, (void* s), return waits[on(s)];)
        F(FalseProduct, (void* s), return begun('B', s);)
    "#;

    /// The device's code against a false HIP that works, in a process of its own (`child_working`), since a library
    /// stays. In four modes, each with the calls it is there for: everything is Ok while no call fails; then, with
    /// each call failed in turn, no call of a Backend returns with an operation begun and not waited for, but where a
    /// wait is what failed; and each allocation is freed once. Then a scratch's end: its memory freed once, after its
    /// region left the table, by `release` and by a drop, and `release` gives hipFree's Err. Then persistent tensors: a
    /// copy waits as a run does; their memory and their Backend's stream live as long as the last that holds them, the
    /// memory freed first; and tensors of two Backends, or of host and device memory, are kept apart.
    #[test]
    fn every_call_waits_and_every_region_is_freed_once() {
        let root = corpus_dir("working", id());
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("a directory");
        assert!(cxx(&root, "libamdhip64.so.7.2", AMDHIP7, WORKING, &[]).wait().expect("c++").success());
        let tests = module_path!().split_once("::").map_or("", |(_, path)| path);
        let out = Command::new(read_link("/proc/self/exe").expect("the test binary"))
            .args(["--exact", &format!("{tests}::child_working"), "--ignored", "--nocapture"]).current_dir(&root)
            .output().expect("a child");
        fs::remove_dir_all(&root).expect("the directory removed");
        let [said, err] = [&out.stdout, &out.stderr].map(|b| String::from_utf8_lossy(b));
        assert!(out.status.success() && said.contains(SAID), "the child ended {}: {said}{err}", out.status);
    }

    /// The regions and the persistent owners in the table when the false HIP was last asked to free
    static AT_FREE: AtomicU64 = AtomicU64::new(0);
    extern "C" fn freeing() { AT_FREE.store((in_table() + owners_in_table()) as u64, Relaxed); }

    /// every_call_waits_and_every_region_is_freed_once's child; in a test run that is not its child, it returns at once
    #[test]
    #[ignore = "a child of every_call_waits_and_every_region_is_freed_once"]
    fn child_working() {
        let parent = read_link(format!("/proc/{}/exe", parent_id()));
        if !matches!((read_link("/proc/self/exe"), parent), (Ok(me), Ok(parent)) if me == parent) {
            return;
        }
        let path = CString::new(open(Some(Path::new("."))).expect("the false HIP").path.as_str()).expect("a path");
        let of = |name: &CStr| unsafe { dlsym(dlopen(path.as_ptr(), RTLD_LAZY | RTLD_NOLOAD), name.as_ptr()) };
        let (calls, left, start) = unsafe {
            (transmute::<*mut c_void, extern "C" fn(c_int) -> c_int>(of(c"false_calls")),
             transmute::<*mut c_void, extern "C" fn() -> c_int>(of(c"false_left")),
             transmute::<*mut c_void, extern "C" fn(c_int, c_int, extern "C" fn())>(of(c"false_start")))
        };
        let fail = |kind: char, n: c_int| start(kind as c_int, n, freeing);
        let calls = |kind: char| calls(kind as c_int);
        let rec = || {
            let r = Rec::new();
            let x = r.input(Ty::F32, &[64]).expect("x");
            r.out(r.made(Lk::Copy, Ty::F32, &[64], &[(x, Eff::In)], Out::New, DstEff::Full, "y").expect("y"));
            (r, x)
        };
        // plans run with a feed and with none, read, moved and run again, a one-off and two chunks; `seen` after each,
        // with what it gave
        let all = |opts: ExecOpts, seen: &dyn Fn(&str, Result<(), String>)| {
            let (be, fed) = (Backend::new(true, opts).expect("a Backend"), [0u8; 256]);
            let (mut plans, mut xs) = (Vec::new(), Vec::new());
            for (r, x) in [rec(), rec()] {
                seen("a plan", be.plan_with(r).map(|p| { plans.push(p); xs.push(x); }));
            }
            for moved in [false, true] {
                if moved { seen("a move", be.share(&mut plans.iter_mut().collect::<Vec<_>>(), "arena").map(drop)); }
                for (p, &x) in plans.iter().zip(&xs) {
                    for feeds in [&[(x, &fed[..])][..], &[]] {
                        seen("a run", be.run(p, feeds).map(drop));
                    }
                    seen("a read", be.read(p, x).map(drop));
                }
            }
            let (r, x) = rec();
            seen("a one-off", be.compute_full_with(&r, &[(x, &fed)]).map(drop));
            let chunks = |s: Scratch| for _ in 0..2 {
                seen("a chunk", be.compute_in_into(&s, &r, &[(x, &fed)], &mut [&mut [0.0; 64]]).map(drop));
            };
            seen("a scratch", be.reserve(&r).map(chunks));
        };
        let (shift, plain) = (Shift::On { fault: false }, ExecOpts::default());
        let mut failed = 0;
        for (opts, kinds) in [(plain, "CKSNF"), (ExecOpts { shift, ..plain }, "CAKSNF"),
                              (ExecOpts { poison: true, shift, ..plain }, "CAMKSDNF"),
                              (ExecOpts { checks: Checks::Audit { plant: false }, ..plain }, "CKSNF")] {
            fail(' ', 0);
            all(opts, &|what, gave| assert_eq!((gave, left()), (Ok(()), 0), "{what} in {opts:?}"));
            assert!(calls('N') > 4 && calls('N') == calls('F'), "{} allocations, {} freed", calls('N'), calls('F'));
            assert_eq!(kinds.chars().find(|&kind| calls(kind) == 0), None, "no such call in {opts:?}");
            for (kind, n) in "CAMKSDNF".chars().map(|kind| (kind, calls(kind))).collect::<Vec<_>>() {
                for k in 1..=n {
                    fail(kind, k);
                    let waits = "SD".contains(kind);
                    all(opts, &|what, _| assert!(left() == 0 || waits, "{what}, {kind} {k} failed, in {opts:?}"));
                    assert_eq!(calls('N') - (kind == 'N') as c_int, calls('F'), "{kind} {k} failed, in {opts:?}");
                    failed += 1;
                }
            }
        }
        let be = Backend::new(true, ExecOpts { checks: Checks::Effects, ..plain }).expect("a Backend");
        for (kind, err) in [(' ', None), ('F', Some(concat!("release 'scratch': hip", "Free: a false HIP")))] {
            for released in [true, false] {
                let s = be.reserve(&rec().0).expect("a scratch");
                assert_eq!(in_table(), 1, "its region in the table");
                fail(kind, 1);
                if released { assert_eq!(s.release().err().map(|e| e.to_string()).as_deref(), err); } else { drop(s); }
                assert_eq!((calls('F'), AT_FREE.load(Relaxed)), (1, 0), "freed once, out of the table: {released}");
            }
        }
        drop(be);
        weights(&fail, &calls, &|| left(), of);
        println!("{SAID}{failed} calls failed in turn");
    }

    /// child_working's persistent tensors
    fn weights(fail: &dyn Fn(char, c_int), calls: &dyn Fn(char) -> c_int, left: &dyn Fn() -> c_int,
               of: impl Fn(&CStr) -> *mut c_void) {
        let count = |name| unsafe { transmute::<*mut c_void, extern "C" fn() -> c_int>(of(name)) };
        let (lost, held) = (count(c"false_lost"), count(c"false_held"));
        let (d, gpu) = (Desc::new(Ty::F32, &[64]), || Backend::new(true, ExecOpts::default()).expect("a Backend"));
        let made = |be: &Backend, what: &str| {
            let p = be.packed([d, d], what, true).expect("an owner");
            let es = p.exts([d, d]);
            (p, es)
        };
        // each copy, and each call of it failed in turn: nothing left in flight but where the wait failed
        let be = gpu();
        let (p, [a, b]) = made(&be, "w");
        let copies = |ok: &dyn Fn(Result<(), String>)| {
            ok(fill(&a, 0, 256, 7));
            ok(h2d(&a, 4, &[1; 8]));
            ok(d2d((&a, 0), (&b, 0), 256));
            ok(d2h(&b, 0, &mut [0; 256]));
        };
        fail(' ', 0);
        copies(&|gave| assert_eq!((gave, left()), (Ok(()), 0)));
        assert_eq!((calls('A'), calls('C'), calls('S')), (1, 3, 4), "each copy, and a wait after it");
        for (kind, n) in [('A', 1), ('C', 3), ('S', 4)] {
            for k in 1..=n {
                fail(kind, k);
                let failed = Cell::new(0);
                copies(&|gave| {
                    failed.set(failed.get() + gave.is_err() as i32);
                    assert!(left() == 0 || kind == 'S', "{kind} {k} failed");
                });
                assert_eq!(failed.get(), 1, "{kind} {k}'s Err, given back");
            }
        }
        // a plan's launch reads `a`: it holds the memory without the Packed, the Exts and the Backend that made them,
        // and so does the last Ext, whose copies find their stream
        let r = Rec::new();
        let x = r.external(&a);
        r.out(unsafe { copy::cast(&r, x, Ty::F32) }.expect("a cast"));
        let plan = be.plan_with(r).expect("a plan");
        fail(' ', 0);
        drop((p, a));
        assert_eq!(be.run(&plan, &[]).map(drop), Ok(()), "a run without its Packed");
        drop(plan);
        assert_eq!((calls('F'), calls('X')), (1, 0), "the plan's region alone freed");
        drop(be);
        let mut got = [0; 256];
        assert_eq!((d2h(&b, 0, &mut got), got[..12].to_vec()), (Ok(()), [&[7; 4][..], &[1; 8]].concat()));
        assert_eq!((calls('F'), calls('X'), lost()), (1, 0, 0), "the owner and its stream live");
        drop(b);
        assert_eq!((calls('F'), calls('X'), held(), lost()), (2, 1, 0, 0), "both gone, the memory first");
        // a stream is destroyed only after its work: a wait that failed is made again, and where that one fails too the
        // stream is left
        let run_failed = || {
            let be = gpu();
            let r = Rec::new();
            r.out(unsafe { copy::cast(&r, r.input(Ty::F16, &[64]).expect("x"), Ty::F32) }.expect("a cast"));
            let plan = be.plan_with(r).expect("a plan");
            fail('S', 1);
            assert!(be.run(&plan, &[]).is_err() && left() == 1, "a launch that nothing waited for");
        };
        run_failed();
        assert_eq!((calls('S'), calls('X'), left()), (2, 1, 0), "waited for, then destroyed");
        let be = gpu();
        fail('S', 1);
        drop(be);
        assert_eq!((calls('S'), calls('X')), (1, 0), "not waited for, not destroyed");
        // the same order by release, where the owner is the stream's last holder
        let be = gpu();
        let (p, es) = made(&be, "w");
        drop((es, be));
        fail(' ', 0);
        p.release().expect("no one else");
        assert_eq!((calls('F'), calls('X'), held(), lost()), (1, 1, 0, 0), "both gone by release, the memory first");
        // release: refused while an Ext lives, then hipFree's own Err, freed once
        let (be, other) = (gpu(), gpu());
        let (p, [a, b]) = made(&be, "w");
        fail('F', 1);
        drop(a);
        let Err(Unreleased::Held { owner, why }) = p.release() else { panic!("released under an Ext") };
        assert_eq!((why.as_str(), calls('F')), ("release 'w': its 0 KiB are held by others too, 1 of them", 0));
        drop(b);
        let failed = owner.release().err().map(|e| e.to_string());
        assert_eq!((failed.as_deref(), calls('F')), (Some(concat!("release 'w': hip", "Free: a false HIP")), 1));
        // under the effect checks an owner is in the table until just before its memory is freed, either way
        let opts = ExecOpts { checks: Checks::Effects, ..ExecOpts::default() };
        let checked = Backend::new(true, opts).expect("a Backend");
        for released in [true, false] {
            let (p, es) = made(&checked, "w");
            drop(es);
            fail(' ', 0);
            assert_eq!(owners_in_table(), 1, "the owner in the table");
            if released { p.release().expect("no one else") } else { drop(p) }
            assert_eq!((calls('F'), AT_FREE.load(Relaxed)), (1, 0), "freed once, out of the table: {released}");
        }
        // memory that is not the runtime's goes on the stream of the Backend its caller names
        let (_p, [a, _b]) = made(&be, "w");
        // SAFETY: the bytes are `a`'s, which lives past this one's use
        let f = unsafe { Ext::foreign(&be, ExtKey::fresh(), d, a.at, "f") };
        fail(' ', 0);
        assert_eq!((h2d(&f, 0, &[5; 4]), d2d((&a, 0), (&f, 128), 64)), (Ok(()), Ok(())));
        assert_eq!((calls('C'), calls('S'), left(), lost()), (2, 2, 0, 0), "its copies, and one with its Backend's");
        // tensors of two Backends, one of them a host's: no copy between them begins, and no plan holds the other kind
        let host = Backend::new(false, ExecOpts::default()).expect("a CPU Backend");
        let [(_p, [a, _]), (_q, [b, _]), (_h, [c, _])] = [(&be, "a"), (&other, "b"), (&host, "c")].map(|(be, n)| {
            let (p, es) = made(be, n);
            (p, es.map(|e| e.named(n)))
        });
        fail(' ', 0);
        for (from, to) in [(&a, &b), (&b, &a), (&a, &c), (&c, &a)] {
            let err = format!("d2d: '{}' and '{}' are not of one Backend", from.name, to.name);
            assert_eq!(d2d((from, 0), (to, 0), 4), Err(err));
        }
        assert_eq!((calls('C'), calls('S')), (0, 0), "no copy of theirs");
        let reads = |e: &Ext| {
            let r = Rec::new();
            let x = r.external(e);
            r.out(unsafe { copy::cast(&r, x, Ty::F32) }.expect("a cast"));
            r
        };
        assert_eq!(other.measure(&reads(&a)).map(drop), Ok(()), "two Backends on one GPU share a tensor");
        let apart = |be: &Backend, e: &Ext, is: &str, on: &str| {
            let want = format!("layout: measure '': '{}' at {:#x}: {is} memory, for a plan on {on} memory", e.name,
                               e.at.0.get());
            assert_eq!(be.measure(&reads(e)).map(drop), Err(want));
        };
        apart(&be, &c, "host", "device");
        apart(&host, &a, "device", "host");
        // a reader's too
        let r = Rec::new();
        let x = r.input(Ty::F32, &[64]).expect("x");
        let y = unsafe { copy::cast(&r, x, Ty::F32) }.expect("a cast");
        r.out(y);
        let producer = host.plan_with(r).expect("a producer");
        let r = Rec::new();
        let (from, to) = (r.import(&producer.export(y).expect("an export")), r.external(&a));
        let put = unsafe { copy::copy(&r, from, to) }.expect("a copy");
        let at = a.at.0.get();
        let want = format!("layout: plan_nodes '': 'a' at {at:#x}: device memory, for a plan on host memory");
        assert_eq!(host.plan_nodes(r, &[put], &producer).map(drop), Err(want));
    }

    /// The ROCm installed here, found as a program finds it, with its three BLAS libraries. By hand, where one is
    /// installed (`--ignored --exact --nocapture`): it needs no GPU and opens none, since it calls no function of HIP.
    #[test]
    #[ignore = "needs an installed ROCm"]
    fn open_finds_the_installed_rocm() {
        let hip = open(None).expect("a HIP runtime");
        assert_eq!(mapped(AMDHIP).as_deref(), Ok(&[hip.path.clone()][..]), "one HIP runtime");
        let all = libraries().expect("its libraries");
        println!("{all:#?}");
        assert!(all.iter().all(|l| l.file.is_some()), "a library is missing");
    }

    /// Before what a child says
    pub(crate) const SAID: &str = "said: ";

    /// A log that keeps each line's level, and whether `LOADING` was open then, which a subscriber that asks `get`
    /// needs
    #[derive(Clone, Default)]
    struct Levels(Arc<Mutex<Vec<(String, bool)>>>);

    impl Subscriber for Levels {
        fn enabled(&self, _: &Metadata<'_>) -> bool { true }
        fn new_span(&self, _: &Attributes<'_>) -> Id { Id::from_u64(1) }
        fn record(&self, _: &Id, _: &Record<'_>) {}
        fn record_follows_from(&self, _: &Id, _: &Id) {}
        fn event(&self, e: &Event<'_>) {
            let line = (e.metadata().level().to_string(), LOADING.try_lock().is_ok());
            self.0.lock().expect("the lines").push(line);
        }
        fn enter(&self, _: &Id) {}
        fn exit(&self, _: &Id) {}
    }

    /// One case of `open_brings_the_hip_that_fits`, its name on stdin and the false directories in the working one. As
    /// the other children, nothing but in a child of this test binary.
    #[test]
    #[ignore = "a child of open_brings_the_hip_that_fits"]
    fn child_open() {
        let parent = read_link(format!("/proc/{}/exe", parent_id()));
        if !matches!((read_link("/proc/self/exe"), parent), (Ok(me), Ok(parent)) if me == parent) {
            return;
        }
        let mut case = String::new();
        stdin().read_line(&mut case).expect("the case");
        let at = |r: Result<&Hip, String>| r.map_or_else(|e| format!("Err {e}"), |hip| hip.path.clone());
        let all = || mapped(AMDHIP).expect("the maps").join(", ");
        let now = |said: String| format!("{said} [{}] {}", all(), calls());
        let same = |a: &Hip, b: Result<&Hip, String>| b.is_ok_and(|b| ptr::eq(a, b));
        let dir = |name: &'static str| Some(Path::new(name));
        let load = |file: &str| load_library(&Path::new(file).canonicalize().expect(file)).expect("a false library");
        let files = || match libraries() {
            Err(e) => format!("Err {e}"),
            Ok(all) => all.map(|l| {
                format!("{} {}", l.name, l.file.map_or("missing".into(), |f| f.display().to_string()))
            }).join(", "),
        };
        // what `f` gives, the levels of its lines, and whether `LOADING` was open at each
        let logged = |f: &dyn Fn() -> Result<&'static Hip, String>| {
            let lines = Levels::default();
            let hip = now(at(with_default(lines.clone(), f)));
            let lines = lines.0.lock().expect("the lines");
            let mut levels: Vec<_> = lines.iter().map(|(level, _)| level.as_str()).collect();
            levels.dedup();
            (hip, levels.join(" "), lines.iter().all(|&(_, open)| open))
        };
        let said = match case.trim() {
            "both" => now(at(open(dir("both")))),
            "seven" => now(at(open(dir("seven")))),
            "empty" => now(at(open(dir("empty")))),
            "bare" => now(at(open(dir("bare")))),
            "absent" => now(at(open(dir("absent")))),
            "short" => now(at(open(dir("short")))),
            "old" => now(at(open(dir("old")))),
            "view" => now(at(open(dir("view")))),
            "needy" => now(at(open(dir("needy")))),
            "unbound" => {
                let hip = now(at(open(dir("unbound"))));
                let named = blaslt::get().is_err_and(|e| e.contains("undefined symbol: hipOfAnotherVersion"));
                format!("{hip}, {named}")
            }
            "mixed" => {
                let (hip, levels, _) = logged(&|| open_from(None, &[dir("mixed")]));
                format!("{hip}, {levels}, Err {}, {}", blaslt::get().err().unwrap_or_default(), files())
            }
            "custom" => {
                load(&format!("mixed/{ROCBLAS}"));
                format!("{}, {}", now(at(open(None))), files())
            }
            "lacks" => {
                load(&format!("lone/{ROCBLAS}"));
                format!("{}, {}", now(at(open(None))), files())
            }
            "a second" => {
                load(&format!("old/{AMDHIP7}"));
                format!("Err {}", rocblas::get().err().unwrap_or_default())
            }
            "lone" => {
                let first = now(at(open_from(None, &[dir("lone")])));
                format!("{first}, {}", now(at(open(dir("lone")))))
            }
            "gone" => {
                load(&format!("gone/{AMDHIP7}"));
                fs::remove_file("gone/libamdhip64.so.7.2").expect("the file removed");
                now(at(get()))
            }
            "early" => {
                let nowhere = || {
                    let all = [kernels::load().err(), blaslt::get().err(), rocblas::get().err(), hipblas::get().err()];
                    format!("{:?}", all.map(|e| e.expect("an Err").starts_with("no HIP runtime in the process")))
                };
                let before = now(nowhere());
                open(dir("whole set")).expect("the whole set's");
                format!("{before}, {}", now(nowhere()))
            }
            "log" => {
                let (hip, levels, open) = logged(&|| open(dir("seven")));
                format!("{hip}, {levels}, {open}")
            }
            "mapped" => {
                load_library(&Path::new("bare").join(OsStr::from_bytes(NO_UTF8))).expect("a library");
                load(&format!("whole set/{AMDHIP7}"));
                now(at(open_from(None, &[dir("both")])))
            }
            "two" => {
                load(&format!("seven/{AMDHIP7}"));
                load("both/libamdhip64.so.6");
                now(at(open_from(None, &[dir("both")])))
            }
            "get" => {
                let before = now(at(get()));
                let hip = open(dir("both"));
                format!("{before}, {}, {}", now(at(hip.clone())), same(hip.expect("both's"), get()))
            }
            "again" => {
                let hip = open(dir("whole set")).expect("the whole set's");
                let other = open(dir("both"));
                format!("{}, {}, {}, {}, {}", now(at(Ok(hip))), same(hip, open(None)), same(hip, open(dir("link"))),
                        now(at(other)), same(hip, get()))
            }
            "second" => now(at(open_from(None, &[dir("empty"), dir("whole set")]))),
            "order" => now(at(open_from(None, &[dir("seven"), dir("both")]))),
            "threads" => {
                let all: Vec<_> = (0..8).map(|_| thread::spawn(|| open(Some(Path::new("whole set"))))).collect();
                let all: Vec<_> = all.into_iter().map(|t| t.join().expect("a thread").expect("a HIP")).collect();
                now(all.iter().all(|hip| ptr::eq(*hip, all[0])).to_string())
            }
            "libraries" => {
                let before = files();
                open(dir("whole set")).expect("the whole set's");
                load("whole set/librocblas_fortran.so"); // no rocBLAS
                let opened = files();
                let rocblas = rocblas::get().err().unwrap_or_default();
                now(format!("{before}, {opened}, Err {rocblas}, {}", files()))
            }
            "linker" => now(at(open(None))),
            "backend" => now(Backend::new(true, ExecOpts::default()).err().map_or("Ok".into(), |e| format!("Err {e}"))),
            other => panic!("no case {other:?}"),
        };
        println!("{SAID}{said}");
    }
}
