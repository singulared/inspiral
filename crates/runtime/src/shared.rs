//! A BLAS library's one handle, which every thread and every stream of the process shares: `rocblas`'s, `hipblas`'s
//! and `blaslt`'s.
//!
//! Who shares a handle has two rules to keep. One thread at a time uses it: a call changes what the handle holds, its
//! stream among it. And it goes to another stream only once its work on the last one is done, because all its products
//! work in the same device memory: the handle's own, and with hipBLASLt also the one workspace that `blaslt` gives to
//! each. hipblaslt.h has the second rule, at `hipblasLtHandle_t`. It holds for the other two as well, since a rocBLAS
//! handle has one device memory for all its calls, and hipBLAS's handle is one of rocBLAS's.
//!
//! So the handle is given out only under a lock (`Shared`), for a product only on a stream that is named, and after a
//! wait for the device where the last product went to another one. While all products go to one stream there is no
//! wait. The types that a library's functions take hold them to it: a product's takes a `Product` and the one that sets
//! the stream a `Switch`, which `Shared::on` alone gives, and any other a `Host`. None outlives the lock it was given
//! under.

use std::ffi::c_void;
use std::marker::PhantomData;
use std::sync::{Mutex, MutexGuard, PoisonError};

use super::hip;

/// A library's handle, shared by the process.
pub(super) struct Shared(Mutex<State>);

struct State {
    handle: *mut c_void,
    /// the stream of the handle's last product, None before the first: the only one that may still have work of the
    /// handle's. A stream made at a destroyed one's address is taken for it, so a stream is destroyed only after its
    /// work is done (mem.rs's `OwnedStream`, and for others the `# Safety` of the products).
    last: Option<*mut c_void>,
}

// SAFETY: a library's handle is no thread's own, it is only used by one at a time, as the lock has it; the stream's
// address is compared, never used
unsafe impl Send for State {}

/// The handle for a library's function that puts nothing on the device, while this thread holds the lock.
#[repr(transparent)]
pub(super) struct Host<'a>(*mut c_void, PhantomData<&'a State>);

/// The handle for the library's function that sets its stream, under the lock of the products that go there.
#[repr(transparent)]
pub(super) struct Switch<'a>(*mut c_void, PhantomData<&'a State>);

/// The handle for a library's product, while this thread holds the lock, on the stream `Shared::on` was given.
#[repr(transparent)]
pub(super) struct Product<'a>(*mut c_void, PhantomData<&'a State>);

/// The handle locked, for the host's calls.
pub(super) struct Held<'a>(MutexGuard<'a, State>);

/// The handle locked, for products on one stream.
pub(super) struct On<'a>(MutexGuard<'a, State>);

impl Held<'_> {
    pub(super) fn host(&self) -> Host<'_> { Host(self.0.handle, PhantomData) }
}

impl On<'_> {
    pub(super) fn product(&self) -> Product<'_> { Product(self.0.handle, PhantomData) }
}

impl Shared {
    /// `handle`, just made: no product of it was ever launched.
    pub(super) fn new(handle: *mut c_void) -> Shared { Shared(Mutex::new(State { handle, last: None })) }

    /// Nothing is left half done where a thread panics with the lock: `last` is set before what it tells of.
    fn state(&self) -> MutexGuard<'_, State> { self.0.lock().unwrap_or_else(PoisonError::into_inner) }

    pub(super) fn lock(&self) -> Held<'_> { Held(self.state()) }

    /// For products on `stream`, after the device's work is done if the last product went to another; `set` tells the
    /// library the stream, where it keeps it in the handle. An Err, of the wait or of `set`, launches nothing, and the
    /// next call waits again if this one's wait failed.
    pub(super) fn on(&self, stream: *mut c_void, set: impl FnOnce(Switch<'_>) -> Result<(), String>)
                     -> Result<On<'_>, String> {
        self.on_after(stream, set, || {
            let hip = hip::get()?;
            hip.check(unsafe { (hip.device_synchronize)() }, "hipDeviceSynchronize (a BLAS handle's last stream)")
        })
    }

    /// `on`, with `wait` for the device's work.
    fn on_after(&self, stream: *mut c_void, set: impl FnOnce(Switch<'_>) -> Result<(), String>,
                wait: impl FnOnce() -> Result<(), String>) -> Result<On<'_>, String> {
        let mut state = self.state();
        if state.last.is_some_and(|last| last != stream) { wait()?; }
        state.last = Some(stream);
        set(Switch(state.handle, PhantomData))?;
        Ok(On(state))
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::ffi::{c_int, CStr, CString};
    use std::fs;
    use std::mem::transmute;
    use std::os::unix::process::parent_id;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::path::Path;
    use std::process::{id, Command};
    use std::ptr::{null, null_mut};
    use std::slice::from_ref;
    use std::thread;

    use super::*;
    use crate::backend::{Backend, ExecOpts};
    use crate::blaslt::{Shape, Untuned};
    use crate::corpus::tests::corpus_dir;
    use crate::hip::tests::{cxx, SAID, WORKING};
    use crate::hip::{HIPBLAS, HIPBLASLT, ROCBLAS};
    use crate::ops::blas;
    use crate::ops::copy::widen;
    use crate::rec::Rec;
    use crate::tensor::Ty;
    use crate::tests::{engine_thread, mid_tally};
    use crate::{blaslt, hipblas, registry, rocblas};

    /// The wait comes where the stream is another than the last product's, before the library is told of it, and only
    /// there; a wait that fails is made again; the host's calls and a library's refusal of a stream change nothing.
    #[test]
    fn a_wait_comes_before_another_stream() {
        let [a, b, handle] = [0x10, 0x20, 0x30].map(|at: usize| at as *mut c_void);
        let (shared, said) = (Shared::new(handle), RefCell::new(String::new()));
        let on = |stream: *mut c_void, wait: Result<(), String>, set: Result<(), String>| {
            said.borrow_mut().clear();
            let on = shared.on_after(stream, |h| {
                assert_eq!(h.0, handle);
                said.borrow_mut().push_str("set ");
                set
            }, || {
                said.borrow_mut().push_str("wait ");
                wait
            });
            let gave = on.map(|on| assert_eq!(on.product().0, handle)).err().unwrap_or("ok".into());
            format!("{}{gave}", said.borrow())
        };
        let no = |what: &str| Err(what.to_string());
        assert_eq!(on(a, Ok(()), Ok(())), "set ok", "the first");
        assert_eq!(on(a, Ok(()), Ok(())), "set ok", "the same");
        assert_eq!(on(b, Ok(()), Ok(())), "wait set ok", "another");
        assert_eq!(on(b, Ok(()), Ok(())), "set ok", "that one again");
        assert_eq!(shared.lock().host().0, handle);
        assert_eq!(on(b, Ok(()), Ok(())), "set ok", "after a call of the host's");
        assert_eq!(on(a, no("no wait"), Ok(())), "wait no wait", "nothing after a wait that failed");
        assert_eq!(on(a, Ok(()), no("no stream")), "wait set no stream", "waited for again");
        assert_eq!(on(a, Ok(()), Ok(())), "set ok", "nothing was launched since the wait");
        assert_eq!(on(null_mut(), Ok(()), Ok(())), "wait set ok", "the null stream is one too");
        assert_eq!(on(a, Ok(()), Ok(())), "wait set ok", "and is left as any");
        // a thread that panics with the lock leaves it, and what the handle last did, to the next
        let panics = AssertUnwindSafe(|| shared.on_after(b, |_| panic!("in the library's call"), || Ok(())).map(drop));
        assert!(catch_unwind(panics).is_err());
        assert_eq!(on(b, Ok(()), Ok(())), "set ok", "after a panic");
        assert_eq!(on(a, Ok(()), Ok(())), "wait set ok", "after a panic, another");
    }

    /// A shape with no product, or one whose buffers' sizes could wrap around, is refused before a library is opened.
    #[test]
    fn a_tuning_refuses_sizes_that_are_none() {
        let nowhere = Path::new("/nowhere");
        for (k, n, m) in [(0, 1, 1), (1, -1, 1), (1, 1, 0), (i32::MIN, 1, 1)] {
            let s = rocblas::Shape { k, n, rebuild: Box::new(|_, _| unreachable!()) };
            let want = format!("rocBLAS: no product to tune, {k} -> {n} at {m} rows");
            assert_eq!(rocblas::tune_in_model(&[s], m, nowhere), Err(want));
        }
        for (k, n, m) in [(0, 1, 1), (1, 0, 1), (1, 1, 0), (1 << 33, 1 << 31, 1), (1, 1 << 31, 1), (1, 1, u64::MAX)] {
            let s = Shape { k, n, dequant: Box::new(|_, _| unreachable!()) };
            let want = format!("hipBLASLt: no product to tune, {k} -> {n} at {m} rows");
            for rows in [&[m][..], &[1, m], &[m, 1]] {
                assert_eq!(blaslt::tune_in_model(from_ref(&s), rows, Untuned::First, nowhere), Err(want.clone()));
            }
        }
        let no_rows = blaslt::tune_in_model(&[], &[], Untuned::First, nowhere);
        assert_eq!(no_rows, Err("hipBLASLt: no number of rows to tune".into()));
        // the largest is one, for which the library is asked, and there is none here
        let most = i32::MAX as u64;
        let s = Shape { k: most, n: most, dequant: Box::new(|_, _| unreachable!()) };
        let asked = blaslt::tune_in_model(&[s], &[most], Untuned::Nearest, nowhere).expect_err("no HIP");
        assert!(asked.starts_with("no HIP runtime in the process"), "{asked}");
    }

    /// The three BLAS libraries, false, each with one handle. A library counts the calls made while another was in its
    /// handle (`twice`), and of its products those on a stream that is not the calling thread's own (`astray`), those
    /// launched on another stream than the last one's, which nothing waited for since (`shared`), the calls without
    /// what they need (`wrong`): the library's handle, and for a product rocBLAS's memory of a fixed size or
    /// hipBLASLt's one workspace; and all products.
    const BLAS: &str = r#"
        extern "C" int hipFalseIsOwn(void*);
        extern "C" int hipFalseWaits(void*);
        extern "C" int hipFalseProduct(void*);
        extern "C" int usleep(unsigned);
        static void *stream, *last;
        static void* workspace;
        static long memory;
        static int waits, inside, calls, twice, astray, shared, wrong, all, algorithm, rows;
        struct In {
            In(void* handle) {
                __sync_fetch_and_add(&calls, 1);
                if (__sync_lock_test_and_set(&inside, 1)) __sync_fetch_and_add(&twice, 1);
                if (handle != &stream) __sync_fetch_and_add(&wrong, 1);
                usleep(20);
            }
            ~In() { __sync_lock_release(&inside); }
        };
        static int product(void* h, void* s, bool ready = true) {
            In in(h);
            wrong += !ready;
            astray += !hipFalseIsOwn(s);
            shared += last && last != s && hipFalseWaits(last) == waits;
            last = s;
            waits = hipFalseWaits(s);
            all++;
            return hipFalseProduct(s);
        }
        static int make(void** h) { *h = &stream; return 0; }
        static int set(void* h, void* s) { In in(h); stream = s; return 0; }
        extern "C" int false_blas(int what) {
            int said[] = {twice, astray, shared, wrong, all, algorithm, rows, calls};
            return said[what];
        }

        extern "C" int rocblas_get_version_string_size(long* n) { *n = 2; return 0; }
        extern "C" int rocblas_get_version_string(char* v, long) { v[0] = '5'; v[1] = 0; return 0; }
        extern "C" int rocblas_create_handle(void** h) { return make(h); }
        extern "C" int rocblas_set_stream(void* h, void* s) { return set(h, s); }
        extern "C" int rocblas_set_atomics_mode(void*, int) { return 0; }
        extern "C" int rocblas_set_device_memory_size(void*, long n) { memory = n; return 0; }
        extern "C" int rocblas_gemm_ex(void* h) { return product(h, stream, memory > 0); }
        extern "C" int rocblas_gemm_ex_get_solutions(void* h, int, int, int, int, int, void*, void*, int, int, void*,
            int, int, void*, void*, int, int, void*, int, int, int, int, unsigned, int* list, int* n) {
            In in(h);
            *n = 3;
            for (int i = 0; list && i < 3; i++) list[i] = i + 1;
            return 0;
        }

        extern "C" int hipblasCreate(void** h) { return make(h); }
        extern "C" int hipblasSetStream(void* h, void* s) { return set(h, s); }
        extern "C" int hipblasSgemm(void* h) { return product(h, stream); }
        extern "C" int hipblasGemmEx(void* h) { return product(h, stream); }
        extern "C" int hipblasGemmStridedBatchedEx(void* h) { return product(h, stream); }

        extern "C" int hipblasLtCreate(void** h) { return make(h); }
        extern "C" int hipblasLtGetVersion(void* h, int* v) { In in(h); *v = 1; return 0; }
        extern "C" int hipblasLtMatmulDescCreate(void** d) { *d = &last; return 0; }
        extern "C" int hipblasLtMatmulDescSetAttribute() { return 0; }
        struct Layout { long rows, columns; };
        static Layout layout(void* d) { return {(long)d >> 32, (long)d & 0xffffffff}; }
        extern "C" int hipblasLtMatrixLayoutCreate(void** d, int, long rows, long columns, long) {
            *d = (void*)(rows << 32 | columns);
            return 0;
        }
        extern "C" int hipblasLtMatmulPreferenceCreate(void** d) { *d = &last; return 0; }
        extern "C" int hipblasLtMatmulPreferenceSetAttribute() { return 0; }
        // an algorithm: its number and the rows it is bound to. The first candidate is number 9
        extern "C" int hipblasLtMatmulAlgoGetHeuristic(void* h, void*, void*, void* b, void*, void*, void*, int,
                                                       int* algo, int* n) {
            In in(h);
            algo[0] = 9;
            algo[1] = layout(b).columns;
            *n = 1;
            return 0;
        }
        // right with the one workspace, operands that fit each other, and an algorithm bound to their rows. At 1,024
        // rows number 2 is the fastest
        extern "C" int hipblasLtMatmul(void* h, void*, void*, void*, void* a, void*, void* b, void*, void*, void* c,
                                       void*, void* d, int* algo, void* w, long n, void* s) {
            void* first = __sync_val_compare_and_swap(&workspace, nullptr, w);
            Layout A = layout(a), B = layout(b), D = layout(d);
            bool fit = A.rows == B.rows && A.columns == D.rows && B.columns == D.columns && c == d;
            algorithm = algo[0];
            rows = D.columns;
            if (rows == 1024 && algorithm != 2) usleep(5000);
            return product(h, s, w && n == 1 << 25 && (!first || first == w) && fit && algo[1] == rows);
        }
    "#;

    /// hipBLASLt's C++ extension, false: three algorithms. Each runs any product once it is bound to its rows. But the
    /// second needs more than the workspace at 1,000 rows and does not run at 1,001, and none runs at 1,002. A call
    /// that takes the handle asks the false library for its version, which counts it as one in the handle.
    const EXT: &str = r#"
        #include <hipblaslt/hipblaslt.h>
        #include <hipblaslt/hipblaslt-ext.hpp>
        #include <vector>
        using Status = hipblasStatus_t;
        using Found = std::vector<hipblasLtMatmulHeuristicResult_t>;
        static Status in(hipblasLtHandle_t h) { int v; return hipblasLtGetVersion(h, &v); }
        namespace hipblaslt_ext {
            Status getAllAlgos(hipblasLtHandle_t h, GemmType, hipblasOperation_t, hipblasOperation_t, hipDataType,
                               hipDataType, hipDataType, hipDataType, hipblasComputeType_t, Found& found) {
                found.resize(3);
                for (int i = 0; i < 3; i++) found[i].algo.data[0] = i + 1;
                return in(h);
            }
            int getIndexFromAlgo(hipblasLtMatmulAlgo_t& algo) { return algo.data[0]; }
            Status getAlgosFromIndex(hipblasLtHandle_t h, std::vector<int>& index, Found& found) {
                found.resize(1);
                found[0].algo.data[0] = index[0];
                return in(h);
            }
            Status matmulIsAlgoSupported(hipblasLtHandle_t h, hipblasLtMatmulDesc_t, const void*,
                                         hipblasLtMatrixLayout_t, hipblasLtMatrixLayout_t b, const void*,
                                         hipblasLtMatrixLayout_t, hipblasLtMatrixLayout_t, hipblasLtMatmulAlgo_t& algo,
                                         size_t& workspace) {
                int rows = (long)b & 0xffffffff;
                bool second = algo.data[0] == 2;
                workspace = second && rows == 1000 ? (1 << 25) + 1 : 1 << 25;
                if ((second && rows == 1001) || rows == 1002) return HIPBLAS_STATUS_INVALID_VALUE;
                ((int*)algo.data)[1] = rows;
                return in(h);
            }
        }
    "#;

    /// The products of the three libraries against false ones, in a process of its own (`child_shared`), since a
    /// library stays: by one thread on two streams, by several threads at once, each on its own stream, also beside
    /// each library's tuning, and by two Backends on two threads. No call finds another in the handle, each product is
    /// on its caller's stream with the memory it needs, and none begins while work of the last one's stream may be in
    /// that memory.
    #[test]
    fn a_handle_is_one_threads_and_one_streams_at_a_time() { with_false_libraries("shared", "child_shared") }

    /// Which algorithm a product of hipBLASLt takes at rows that were not tuned, against a false library, in a process
    /// of its own (`child_untuned`).
    #[test]
    fn untuned_rows_take_the_algorithm_that_was_asked_for() { with_false_libraries("untuned", "child_untuned") }

    /// The ignored test `child` of this module in a process of its own, in a directory with HIP and the three BLAS
    /// libraries, all false.
    fn with_false_libraries(what: &str, child: &str) {
        let root = corpus_dir(what, id());
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("a directory");
        let hip = "libamdhip64.so.7.2";
        assert!(cxx(&root, hip, "libamdhip64.so.7", WORKING, &[]).wait().expect("c++").success());
        let files = [("libhipblaslt.so.1.4", HIPBLASLT), ("librocblas.so.5.6", ROCBLAS),
                     ("libhipblas.so.3.6", HIPBLAS)];
        let (ext, include) = ("libfalse_ext.so.1.0", concat!("-I", env!("INSPIRAL_LT_INCLUDE")));
        let args = ["-std=c++17", "-D__HIP_PLATFORM_AMD__", include, "-lstdc++", "-lc"];
        assert!(cxx(&root, ext, "libfalse_ext.so.1", EXT, &args).wait().expect("c++").success());
        for mut c in files.map(|(file, name)| cxx(&root, file, name, BLAS, &[hip, ext])) {
            assert!(c.wait().expect("c++").success());
        }
        let tests = module_path!().split_once("::").map_or("", |(_, path)| path);
        let out = Command::new(fs::read_link("/proc/self/exe").expect("the test binary"))
            .args(["--exact", &format!("{tests}::{child}"), "--ignored", "--nocapture"]).current_dir(&root)
            .output().expect("a child");
        fs::remove_dir_all(&root).expect("the directory removed");
        let [said, err] = [&out.stdout, &out.stderr].map(|b| String::from_utf8_lossy(b));
        assert!(out.status.success() && said.contains(SAID), "the child ended {}: {said}{err}", out.status);
    }

    extern "C" {
        fn dlopen(file: *const i8, mode: c_int) -> *mut c_void;
        fn dlsym(library: *mut c_void, name: *const i8) -> *mut c_void;
    }
    /// RTLD_LAZY | RTLD_NOLOAD: a library that is open
    const OPEN: c_int = 1 | 4;

    /// `name` of the library `file`, which is open
    fn of(file: &str, name: &CStr) -> *mut c_void {
        let file = CString::new(file).expect("a path");
        let f = unsafe { dlsym(dlopen(file.as_ptr(), OPEN), name.as_ptr()) };
        assert!(!f.is_null(), "{name:?} in {file:?}");
        f
    }

    const NO: *const c_void = null();

    /// A product launched on a stream
    type Launch = unsafe fn(*mut c_void) -> Result<(), String>;

    /// Each way a product goes to a library, over no memory, as a false one reads none
    const PRODUCTS: [(&str, Launch); 6] = [
        (ROCBLAS, |s| unsafe { rocblas::run(rocblas::Gemm::half(1, 1, 1), NO, NO, null_mut(), s) }),
        (HIPBLASLT, |s| unsafe { blaslt::run(1, 1, 1, NO, NO, null_mut(), s) }),
        (HIPBLAS, |s| unsafe { hipblas::sgemm_like_ggml(s, 1, 1, 1, null(), 1, 1, null(), 1, 1, null_mut(), 1) }),
        (HIPBLAS, |s| unsafe { hipblas::sgemm_like_ggml(s, 1, 1, 1, null(), 1, 1, null(), 1, 1, null_mut(), 2) }),
        (HIPBLAS, |s| unsafe { hipblas::hgemm_like_ggml(s, 1, 1, 1, null(), 1, 1, null(), 1, 1, null_mut(), 1) }),
        (HIPBLAS, |s| unsafe { hipblas::hgemm_like_ggml(s, 1, 1, 1, null(), 1, 1, null(), 1, 1, null_mut(), 2) }),
    ];

    /// Whether this process is a test's child: its parent is the same program.
    fn is_child() -> bool {
        let parent = fs::read_link(format!("/proc/{}/exe", parent_id()));
        matches!((fs::read_link("/proc/self/exe"), parent), (Ok(me), Ok(parent)) if me == parent)
    }

    /// untuned_rows_take_the_algorithm_that_was_asked_for's child; in a test run that is not its child, it returns at
    /// once
    #[test]
    #[ignore = "a child of untuned_rows_take_the_algorithm_that_was_asked_for"]
    fn child_untuned() {
        if !is_child() { return; }
        extern "C" fn nothing() {}
        let hip = hip::open(Some(Path::new("."))).expect("the false HIP");
        let start = of(&hip.path, c"false_start");
        let start = unsafe { transmute::<*mut c_void, extern "C" fn(c_int, c_int, extern "C" fn())>(start) };
        start(' ' as c_int, 0, nothing);
        let mut stream = null_mut();
        hip.check(unsafe { (hip.stream_create)(&mut stream) }, "a stream").expect("a stream");
        blaslt::get().expect("hipBLASLt");
        let of_blas = of(Path::new(&hip.path).with_file_name(HIPBLASLT).to_str().expect("a path"), c"false_blas");
        let said = unsafe { transmute::<*mut c_void, extern "C" fn(c_int) -> c_int>(of_blas) };
        // the algorithm of a product at these rows: 1 to 3, or 9, the library's first candidate
        let taken = |k: u64, n: u64, m: u64| {
            unsafe { blaslt::run(k, n, m, NO, NO, null_mut(), stream) }.expect("a product");
            assert_eq!((said(6), said(3)), (m as c_int, 0), "{k} -> {n} at {m} rows: its rows, and wrong calls");
            said(5)
        };
        // the cache has the choices, so nothing is timed; the library's version is 1, and another's are not read
        let cache = ["1\t5\t2\t64\t1\t0.1", "1\t5\t2\t512\t2\t0.1", "1\t5\t2\t2048\t3\t0.1", "1\t5\t2\t128\t3\t0.1",
                     "2\t5\t2\t64\t3\t0.1", "1\t5\t7\t512\t3\t0.1"];
        fs::write("choices", cache.join("\n")).expect("the cache");
        let tune = |ns: &[u64], rows: &[u64], untuned: Untuned| {
            let shape = |&n: &u64| Shape { k: 5, n, dequant: Box::new(|_, _| Ok(())) };
            blaslt::tune_in_model(&ns.iter().map(shape).collect::<Vec<_>>(), rows, untuned, Path::new("choices"))
        };
        let cached = |ns: &[u64], rows: &[u64], untuned: Untuned| {
            let lines = tune(ns, rows, untuned).expect("a tuning");
            assert!(lines.len() == ns.len() * rows.len() && lines.iter().all(|l| l.ends_with("(cached)")), "{lines:?}");
        };

        const ROWS: [u64; 11] = [1, 64, 100, 181, 182, 512, 1000, 1001, 1023, 1024, 5000];
        let all = |n: u64| ROWS.map(|m| taken(5, n, m));
        let first = [9, 1, 9, 9, 9, 2, 9, 9, 9, 9, 9];
        cached(&[2], &[2048, 64, 512], Untuned::First);
        assert_eq!(all(2), first, "the first candidate but where it was tuned");
        // the same rows again: what was chosen before does not stay
        cached(&[2], &[2048, 64, 512], Untuned::Nearest);
        // at 1,000 and 1,001 rows the algorithm of 512 does not run
        let near = [1, 1, 1, 1, 2, 2, 9, 9, 2, 3, 3];
        assert_eq!(all(2), near, "the nearest, and the first candidate where that does not run");
        let before = said(7);
        assert_eq!((all(2), said(7) - before), (near, 11), "and again, with no call but the products");
        assert_eq!(all(7), [9; 11], "another shape, which was not tuned");
        cached(&[7], &[512], Untuned::Nearest);
        assert_eq!((all(7), all(2)), ([3; 11], near), "tuned at one number of rows, and the other shape as it was");
        // a tuning that fails at its last number of rows, or its last shape, changes nothing
        for (ns, rows) in [(&[2][..], &[128, 1002][..]), (&[2, 7], &[1002]), (&[7, 2], &[512, 1002])] {
            let none = tune(ns, rows, Untuned::First).expect_err("no algorithm runs");
            assert!(none.ends_with("at 1002 rows"), "{none}");
            assert_eq!((all(7), all(2)), ([3; 11], near), "after an Err");
        }
        // one more number of rows, in a tuning of its own
        cached(&[2], &[128], Untuned::Nearest);
        assert_eq!(all(2), [1, 1, 3, 3, 3, 2, 9, 9, 2, 3, 3], "nearer to what was tuned last");
        // a shape's last tuning has the say, for each of its shapes
        cached(&[2, 7], &[512], Untuned::First);
        assert_eq!((all(2), all(7)), (first, [9, 9, 9, 9, 9, 3, 9, 9, 9, 9, 9]));
        cached(&[7, 2], &[512], Untuned::Nearest);
        assert_eq!((all(2), all(7)), ([1, 1, 3, 3, 3, 2, 9, 9, 2, 3, 3], [3; 11]));
        // as many plans as there are rows, and no block of 64 KiB or more on the host
        engine_thread();
        let before = mid_tally();
        for m in 1..=2048 { taken(5, 7, m); }
        assert_eq!(mid_tally() - before, 0, "large blocks");

        // a tuning that is timed: its buffers hold the most rows, whichever come first, and the fastest is taken, kept
        // and written to the cache
        registry::set_on(true);
        for rows in [[8, 1024], [1024, 8]] {
            let looked = Cell::new(false);
            let dequant = Box::new(|w: *mut c_void, _| {
                if looked.replace(true) { return Ok(()); }
                // the false HIP gives out one room from its start on, whole pages of 4 KiB: x, y and the next lie
                // behind w. 64 x 128 and 64 x 1,024 halves, 128 x 1,024 floats
                let end = hip::alloc(1, "what comes next").expect("a page").ptr() as usize;
                let named = registry::global();
                let at = |page: usize| named.find(w as usize + page * 4096).map(|(name, at)| (name.to_string(), at));
                let want = |name: &str| Some((format!("region:blaslt.tune.{name}"), 0));
                assert_eq!([at(0), at(4), at(36), at(164)], [want("w"), want("x"), want("y"), None]);
                assert_eq!(end - w as usize, 164 * 4096, "the memory they have");
                Ok(())
            });
            let _ = fs::remove_file("timed");
            let shape = Shape { k: 64, n: 128, dequant };
            let lines = blaslt::tune_in_model(&[shape], &rows, Untuned::Nearest, Path::new("timed")).expect("a tuning");
            let slow = lines.iter().find(|l| l.contains("at 1024 rows")).expect("its line");
            assert!(slow.contains("algorithm 2 of 3 that run (3 in the library)"), "{slow}");
            let kept = fs::read_to_string("timed").expect("the cache");
            assert!(kept.lines().count() == 2 && kept.contains("1\t64\t128\t1024\t2\t"), "{kept}");
            assert_eq!(taken(64, 128, 1024), 2);
        }
        println!("{SAID}{}", said(4));
    }

    /// a_handle_is_one_threads_and_one_streams_at_a_time's child; in a test run that is not its child, it returns at
    /// once
    #[test]
    #[ignore = "a child of a_handle_is_one_threads_and_one_streams_at_a_time"]
    fn child_shared() {
        if !is_child() { return; }
        extern "C" fn nothing() {}
        let hip = hip::open(Some(Path::new("."))).expect("the false HIP");
        let (calls, start, own) = unsafe {
            (transmute::<*mut c_void, extern "C" fn(c_int) -> c_int>(of(&hip.path, c"false_calls")),
             transmute::<*mut c_void, extern "C" fn(c_int, c_int, extern "C" fn())>(of(&hip.path, c"false_start")),
             transmute::<*mut c_void, extern "C" fn(*mut c_void) -> c_int>(of(&hip.path, c"hipFalseOwn")))
        };
        let fail = |kind: char, n: c_int| start(kind as c_int, n, nothing);
        let calls = |kind: char| calls(kind as c_int);
        let stream = || {
            let mut s = null_mut();
            hip.check(unsafe { (hip.stream_create)(&mut s) }, "a stream").map(|()| s).expect("a stream")
        };
        let wait = |s| hip.check(unsafe { (hip.stream_synchronize)(s) }, "a wait").expect("a wait");
        fail(' ', 0);
        for _ in 0..2 { blaslt::ready().expect("hipBLASLt's workspace"); }
        assert_eq!(calls('N'), 1, "one workspace");
        rocblas::get().expect("rocBLAS");
        hipblas::get().expect("hipBLAS");
        let of_blas = [ROCBLAS, HIPBLASLT, HIPBLAS].map(|name| {
            let path = Path::new(&hip.path).with_file_name(name);
            let f = of(path.to_str().expect("a path"), c"false_blas");
            (name, unsafe { transmute::<*mut c_void, extern "C" fn(c_int) -> c_int>(f) })
        });
        // the products of each library so far, and no call of it wrong
        let made = |what: &str| {
            of_blas.map(|(name, f)| {
                assert_eq!([f(0), f(1), f(2), f(3)], [0; 4],
                           "{what}, {name}: calls at once, products on another's stream, products in memory that \
                            another stream still uses, calls without their handle or memory");
                f(4)
            })
        };

        // one thread, two streams, nothing waited for between: a wait for the device where the stream changes
        let [a, b] = [stream(), stream()];
        for (name, product) in PRODUCTS {
            let on = |s| {
                own(s);
                fail(' ', 0);
                (unsafe { product(s) }, calls('B'), calls('D'))
            };
            on(a).0.expect("a product");
            assert_eq!([on(a), on(b), on(b), on(a)], [(Ok(()), 1, 0), (Ok(()), 1, 1), (Ok(()), 1, 0), (Ok(()), 1, 1)],
                       "{name}: a product, and a wait for another stream");
            // `on` again, but a wait that fails: no product, and the next call waits
            own(b);
            fail('D', 1);
            let failed = Err("hipDeviceSynchronize (a BLAS handle's last stream): a false HIP".to_string());
            assert_eq!((unsafe { product(b) }, calls('B')), (failed, 0), "{name}: no product where the wait failed");
            assert_eq!(on(b), (Ok(()), 1, 1), "{name}: waited for again");
            // a product that failed may have begun: it is waited for as any
            own(a);
            fail('B', 1);
            assert!(unsafe { product(a) }.is_err(), "{name}'s own Err");
            assert_eq!(on(b), (Ok(()), 1, 1), "{name}: after a product that failed");
        }
        let before = made("one thread");
        fail(' ', 0);

        // threads, each on its own stream, one of them tuning, which lists and runs rocBLAS's solutions
        const ROUNDS: c_int = 40;
        const TUNED: c_int = 10;
        thread::scope(|all| {
            all.spawn(|| {
                for _ in 0..TUNED {
                    let rebuild = Box::new(|_, s| { own(s); Ok(()) });
                    let shape = rocblas::Shape { k: 2, n: 2, rebuild };
                    let lines = rocblas::tune_in_model(&[shape], 2, Path::new("/nowhere/tuned")).expect("a tuning");
                    assert!(lines[0].starts_with("2 -> 2: "), "{lines:?}");
                }
            });
            for _ in 0..3 {
                all.spawn(|| {
                    let s = stream();
                    own(s);
                    // all at one library at a time, so that they meet there
                    for (name, product) in PRODUCTS {
                        for _ in 0..ROUNDS / 2 {
                            for _ in 0..2 { unsafe { product(s) }.expect(name); }
                            wait(s);
                        }
                    }
                });
            }
        });
        let after = made("threads");
        // each tuning runs the 3 solutions once, then each and the default 5 times
        let all = [3 * ROUNDS + 23 * TUNED, 3 * ROUNDS, 3 * 4 * ROUNDS];
        assert_eq!([0, 1, 2].map(|i| after[i] - before[i]), all, "every product launched");

        // hipBLASLt's tunings, which keep its products waiting: first all algorithms, then the choice from the cache
        for (cached, runs) in [(false, 2 * (3 + 3 * 5)), (true, 0)] {
            let before = made("before a tuning")[1];
            thread::scope(|all| {
                for k in [2, 3] {
                    all.spawn(move || {
                        let dequant = Box::new(|_, s| { own(s); Ok(()) });
                        let shape = Shape { k, n: 2, dequant };
                        let lines = blaslt::tune_in_model(&[shape], &[2, 9], Untuned::Nearest, Path::new("tuned"));
                        let lines = lines.expect("a tuning");
                        assert_eq!(lines.len(), 2, "{lines:?}");
                        for (line, m) in lines.iter().zip([2, 9]) {
                            let right = line.starts_with(&format!("{k} -> 2 at {m} rows: "));
                            assert!(right && line.contains("algorithm "), "{lines:?}");
                            assert_eq!(line.ends_with("(cached)"), cached, "{lines:?}");
                        }
                    });
                    all.spawn(move || {
                        let s = stream();
                        own(s);
                        // the shape that is tuned, at its rows and at others
                        for m in 1..=ROUNDS as u64 {
                            unsafe { blaslt::run(k, 2, m, NO, NO, null_mut(), s) }.expect("a product");
                        }
                    });
                }
            });
            assert_eq!(made("hipBLASLt's tunings")[1] - before, 2 * (runs + ROUNDS), "cached: {cached}");
        }
        let after = made("tunings");

        // Backends, each on its own thread
        thread::scope(|all| for _ in 0..2 {
            all.spawn(|| {
                let be = Backend::new(true, ExecOpts::default()).expect("a Backend");
                own(be.queue().expect("its stream").as_ptr());
                let r = Rec::new();
                let x = |ty, ne: &[i64]| r.input(ty, ne).expect("an input");
                let (x32, x16, w) = (x(Ty::F32, &[64, 16]), x(Ty::F16, &[64, 16]), x(Ty::F16, &[64, 32]));
                // SAFETY: no kernel runs, and a false library reads nothing
                unsafe {
                    r.out(blas::sgemm(&r, x32, x32).expect("sgemm"));
                    r.out(widen(&r, blas::hgemm(&r, w, x16).expect("hgemm")).expect("hgemm's f32"));
                    r.out(blas::dense_gemm(&r, w, x16).expect("dense_gemm"));
                    let y = blas::dense_gemm_rb(&r, w, x16, false, false).expect("dense_gemm_rb");
                    r.out(widen(&r, y).expect("dense_gemm_rb's f32"));
                }
                let plan = be.plan_with(r).expect("a plan");
                for _ in 0..ROUNDS { be.run(&plan, &[]).map(drop).expect("a run"); }
            });
        });
        let last = made("Backends");
        assert_eq!([0, 1, 2].map(|i| last[i] - after[i]), [2, 2, 4].map(|n| n * ROUNDS));
        println!("{SAID}{last:?} products");
    }
}
