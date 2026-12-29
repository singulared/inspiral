//! The HIP runtime that the process has mapped.
//!
//! inspiral does not link libamdhip64. Its path differs between ROCm 7.2 and ROCm 10, and a library that brings it in,
//! as ggml's HIP backend does, may leave it out of the global symbol scope. Above all there must be ONE runtime in the
//! process: a second instance would have its own streams, contexts and allocations, and a kernel launched through it
//! would know nothing of the streams and buffers of the first. The library is therefore taken from /proc/self/maps --
//! exactly one libamdhip64 must be mapped -- and opened with RTLD_NOLOAD, which returns that very instance or nothing,
//! and never loads a second one. So the process must have it mapped already, as a program linked to
//! libggml.so has at exec time through that library's NEEDED chain (libggml-hip NEEDS it); an `--as-needed` link keeps
//! libggml.so only while the program names a symbol of it. This crate names none: it makes no ggml backend, and its
//! device is set here (`device`).
//!
//! Opening launch capture before the first call to [`get`] installs a trampoline that records each launch
//! before calling HIP. With capture off the table holds HIP's own hipModuleLaunchKernel.

use std::ffi::{c_void, CStr, CString};
use std::mem::transmute;
use std::os::raw::{c_char, c_int};
use std::ptr::null_mut;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::OnceLock;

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
    /// hipDeviceSynchronize(): host-side only, never inside a launch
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
    /// a launch (no allocation, no host sync there). hipMalloc and hipFree are this file's alone, read by `alloc` and
    /// `DevBuf`'s drop, which count them (lib.rs's test `one_allocation_funnel` holds it)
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
}
const RTLD_LAZY: c_int = 1;
const RTLD_NOLOAD: c_int = 4;

/// Every distinct libamdhip64 mapped into this process.
pub fn mapped() -> Vec<String> {
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
    let mut v: Vec<String> = maps.lines().filter_map(|l| l.split_whitespace().nth(5))
        .filter(|p| p.contains("libamdhip64")).map(String::from).collect();
    v.sort();
    v.dedup();
    v
}

fn load() -> Result<Hip, String> {
    let libs = mapped();
    let path = match libs.as_slice() {
        [one] => one.clone(),
        [] => return Err("no libamdhip64 mapped: the program must link or load the HIP runtime first".into()),
        many => return Err(format!("{} HIP runtimes mapped, expected one: {many:?}", many.len())),
    };
    let c = CString::new(path.clone()).map_err(|e| e.to_string())?;
    let h = unsafe { dlopen(c.as_ptr(), RTLD_LAZY | RTLD_NOLOAD) };
    if h.is_null() { return Err(format!("{path} is mapped but dlopen(RTLD_NOLOAD) refused it")); }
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

/// The HIP runtime that the process has mapped, resolved once.
pub fn get() -> Result<&'static Hip, String> {
    static HIP: OnceLock<Result<Hip, String>> = OnceLock::new();
    HIP.get_or_init(load).as_ref().map_err(|e| e.clone())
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

/// Device memory from `alloc`, freed by its drop: the crate's one hipMalloc and its one hipFree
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

/// The funnel's counts since start: allocations and their bytes (`alloc`'s), frees (`DevBuf`'s drop)
pub fn allocated() -> [u64; 3] { [ALLOCS.load(Relaxed), ALLOC_BYTES.load(Relaxed), FREES.load(Relaxed)] }

impl DevBuf {
    pub fn ptr(&self) -> *mut c_void { self.ptr }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        // `alloc` found the runtime, which `get` keeps
        if let Ok(hip) = get() { unsafe { (hip.free)(self.ptr) }; }
        FREES.fetch_add(1, Relaxed);
    }
}
