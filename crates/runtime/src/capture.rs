//! The launch capture: below every launcher, each kernel launch and each BLAS call as a line, so that two versions of
//! the code can be compared launch for launch, across processes. A launch is its kernel's name, grid, block and LDS
//! bytes, and its arguments, read by the table build.rs writes from the code object's metadata (`KERNELS`). A BLAS call
//! is its function, shapes, leading dimensions, transposes, types and scalars. A device pointer is a registry name and
//! an offset (registry.rs), never an address.
//!
//! Call [`open`] before resolving HIP, then enable [`registry::set_on`] before allocating buffers.
//! `launches.txt` groups launches by run (a plan or a chunk) and records launches outside runs, such as tuning
//! at load. Each unit has a row in `launch-index.tsv` with its sequence number, kind, FNV-64 digest, counts and
//! label. The files include caller-supplied labels and buffer names. Keep sensitive text out of both.
//!
//! Off, `hip::get` hands out the runtime's own hipModuleLaunchKernel, so a launch costs nothing more; a BLAS call and a
//! run pass one cached flag check, and nothing allocates. A test instrument, not for use in a service.

use std::ffi::c_void;
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write as _};
use std::mem;
use std::os::raw::c_int;
use std::path::PathBuf;
use std::ptr;
use std::slice;
use std::str;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, TryLockError};

use crate::corpus::{fnv64_more, index_row, FNV_START, HEADER};
use crate::registry::{self, Registry};
use crate::hip::{HipError, LaunchKernel};

/// Conventional environment variable for callers that take the capture directory from the environment.
/// This crate uses the name in diagnostics and takes the directory from [`open`].
pub const LAUNCH_DUMP: &str = "INSPIRAL_LAUNCH_DUMP";
/// A line per unit, as the corpus's index.
const INDEX: &str = "launch-index.tsv";
/// Every line, under its unit's header.
const TEXT: &str = "launches.txt";

/// hipErrorInvalidValue: the trampoline's answer if the runtime's launcher were missing, which it never is.
const INVALID_VALUE: HipError = 1;

/// A kernel's explicit arguments as its code object declares them.
pub struct Kernel {
    pub name: &'static str,
    /// the kernarg segment's bytes: where the last argument ends (build.rs checks it)
    #[allow(dead_code)] // the table's test reads it; build.rs checked it
    pub kernarg: u32,
    pub args: &'static [Arg],
}

/// One argument: its offset and size in the kernarg segment, and whether it is a pointer (else a value).
pub struct Arg {
    #[allow(dead_code)] // the table's test reads it; build.rs checked it
    pub at: u32,
    pub size: u32,
    pub ptr: bool,
}

/// Every kernel of the code object, sorted by name (build.rs's `kernel_args`).
pub static KERNELS: &[Kernel] = include!(concat!(env!("OUT_DIR"), "/kernel_args.rs"));

/// `name`'s arguments.
pub fn kernel_args(name: &str) -> Option<&'static Kernel> {
    KERNELS.binary_search_by(|k| k.name.cmp(name)).ok().map(|i| &KERNELS[i])
}

/// A field of a BLAS call's line.
pub enum Field<'a> {
    /// a number: a dimension, a leading dimension or stride, a count, a code (an operation, a type, an algorithm)
    N(&'a str, i64),
    /// a device pointer
    P(&'a str, *const c_void),
    /// host bytes the library reads: a scalar
    X(&'a str, &'a [u8]),
}

struct Capture {
    log: Mutex<Log>,
}

/// The capture's files and the unit being written.
struct Log {
    index: File,
    text: BufWriter<File>,
    /// units so far
    seq: u64,
    unit: Option<Open>,
    /// every kernel function loaded, by handle (sorted): which kernel a launch's function is
    kernels: Vec<(usize, &'static Kernel)>,
    /// the line being made, kept for its capacity
    line: String,
    /// a write failed (said once on stderr; a comparison of two captures then names what is missing)
    failed: bool,
}

/// A unit being written: its digest so far and its counts.
struct Open {
    seq: u64,
    run: bool,
    label: String,
    fnv: u64,
    launches: u64,
    calls: u64,
    /// values the tables could not name, each written `?`: 0 in a sound capture
    unk: u64,
}

static CAPTURE: OnceLock<Capture> = OnceLock::new();
/// The runtime's hipModuleLaunchKernel, which the trampoline calls once the launch is written.
static REAL: OnceLock<LaunchKernel> = OnceLock::new();
/// `launcher` was asked: the HIP table is made, so a capture opened after it would see no launch.
static ASKED: AtomicBool = AtomicBool::new(false);

extern "C" {
    fn atexit(f: extern "C" fn()) -> c_int;
}

/// Open the capture in `dir` before resolving HIP. Creates the directory if needed and refuses one that
/// already holds a capture to keep the runs separate.
pub fn open(dir: PathBuf) -> Result<(), String> {
    if ASKED.load(Ordering::Relaxed) {
        return Err(format!("{LAUNCH_DUMP}: opened after the HIP runtime was resolved, so no launch would be seen"));
    }
    CAPTURE.set(Capture { log: Mutex::new(Log::create(dir)?) }).map_err(|_| format!("{LAUNCH_DUMP}: opened twice"))?;
    // the last unit's index line and the text's tail are written at exit: a static is never dropped
    if unsafe { atexit(finish) } != 0 { return Err(format!("{LAUNCH_DUMP}: atexit refused")); }
    Ok(())
}

/// Whether the capture is being written.
pub fn on() -> bool { CAPTURE.get().is_some() }

/// The launcher `hip::get`'s table holds: `real` itself, or with the capture on the trampoline that writes each launch
/// and then calls `real`.
pub fn launcher(real: LaunchKernel) -> LaunchKernel {
    ASKED.store(true, Ordering::Relaxed);
    if !on() { return real; }
    let _ = REAL.set(real);
    logged
}

/// The function `f` the module gave for kernel `name` (NUL-terminated, as kernels.rs asks for it): the name its
/// launches are written under. A kernel the argument table lacks is said on stderr, and its launches are written `?`.
pub fn kernel(f: *mut c_void, name: &[u8]) {
    let Some(c) = CAPTURE.get() else { return };
    let name = name.strip_suffix(b"\0").unwrap_or(name);
    let Some(k) = str::from_utf8(name).ok().and_then(kernel_args) else {
        eprintln!("{LAUNCH_DUMP}: kernel {} is not in the argument table", String::from_utf8_lossy(name));
        return;
    };
    let mut log = c.lock();
    let at = log.kernels.partition_point(|&(g, _)| g < f as usize);
    if log.kernels.get(at).is_some_and(|&(g, _)| g == f as usize) {
        log.kernels[at].1 = k;
    } else {
        log.kernels.insert(at, (f as usize, k));
    }
}

/// A run's unit: the launches and calls made until the guard drops, under the run's `label`. None, with nothing done,
/// when the capture is off.
pub fn unit(label: &str) -> Option<Unit> {
    let c = CAPTURE.get()?;
    Some(Unit(c.lock().begin(true, label)))
}

/// An open run's unit (`unit`), closed when this drops.
pub struct Unit(u64);

impl Drop for Unit {
    fn drop(&mut self) {
        if let Some(c) = CAPTURE.get() { c.lock().end(Some(self.0)); }
    }
}

/// A BLAS call's line: `function` and its fields. Behind `on()` at the call site, so the fields are not even made when
/// the capture is off.
pub fn blas(function: &str, fields: &[Field]) {
    let Some(c) = CAPTURE.get() else { return };
    c.lock().write(false, |reg, out| blas_line(reg, function, fields, out));
}

impl Capture {
    fn lock(&self) -> MutexGuard<'_, Log> { self.log.lock().unwrap_or_else(|e| e.into_inner()) }
}

/// hipModuleLaunchKernel as the capture hands it out: the launch's line, then the launch.
#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn logged(f: *mut c_void, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32, lds: u32,
                            stream: *mut c_void, params: *mut *mut c_void, extra: *mut *mut c_void) -> HipError {
    if let Some(c) = CAPTURE.get() {
        let mut log = c.lock();
        let k = log.function(f);
        log.write(true, |reg, out| unsafe { launch_line(reg, k, [gx, gy, gz], [bx, by, bz], lds, params, extra, out) });
    }
    match REAL.get() {
        Some(real) => unsafe { real(f, gx, gy, gz, bx, by, bz, lds, stream, params, extra) },
        None => INVALID_VALUE,
    }
}

/// At exit: the open unit's index line and the text's tail. A thread still inside a launch holds the log; its unit is
/// then left open rather than the exit waiting for it.
extern "C" fn finish() {
    let Some(c) = CAPTURE.get() else { return };
    let mut log = match c.log.try_lock() {
        Ok(log) => log,
        Err(TryLockError::Poisoned(e)) => e.into_inner(),
        Err(TryLockError::WouldBlock) => return,
    };
    log.end(None);
    if let Err(e) = log.text.flush() { log.fail(e); }
}

impl Log {
    /// A capture in `dir` (made if it is not there): the index with its header, and the text. A directory holding
    /// either already is refused.
    fn create(dir: PathBuf) -> Result<Log, String> {
        let at = |p: &PathBuf, e: io::Error| format!("{LAUNCH_DUMP}: {}: {e}", p.display());
        let (index, text) = (dir.join(INDEX), dir.join(TEXT));
        if index.exists() || text.exists() {
            return Err(format!("{LAUNCH_DUMP}: {} holds a capture already (a fresh directory for each run)",
                               dir.display()));
        }
        fs::create_dir_all(&dir).map_err(|e| at(&dir, e))?;
        let new = |p: &PathBuf| OpenOptions::new().write(true).create_new(true).open(p).map_err(|e| at(p, e));
        let mut file = new(&index)?;
        file.write_all(HEADER.as_bytes()).map_err(|e| at(&index, e))?;
        Ok(Log { index: file, text: BufWriter::new(new(&text)?), seq: 0, unit: None, kernels: Vec::new(),
                 line: String::new(), failed: false })
    }

    /// The kernel loaded as `f`.
    fn function(&self, f: *mut c_void) -> Option<&'static Kernel> {
        let at = self.kernels.partition_point(|&(g, _)| g < f as usize);
        self.kernels.get(at).filter(|&&(g, _)| g == f as usize).map(|&(_, k)| k)
    }

    /// A unit begins: a run's under `label`, or one for launches outside any run. The one open ends first.
    fn begin(&mut self, run: bool, label: &str) -> u64 {
        self.end(None);
        self.seq += 1;
        let header = format!("== {} {}\n", kind(run), if label.is_empty() { "-" } else { label });
        self.put(&header);
        self.unit = Some(Open { seq: self.seq, run, label: label.to_string(), fnv: FNV_START, launches: 0, calls: 0,
                                unk: 0 });
        self.seq
    }

    /// The open unit ends -- unit `only` (a guard's), or whichever is open -- with its line in the index, and the text
    /// so far goes to its file.
    fn end(&mut self, only: Option<u64>) {
        if only.is_some_and(|s| self.unit.as_ref().is_none_or(|u| u.seq != s)) { return; }
        let Some(u) = self.unit.take() else { return };
        let facts = format!("launches={} calls={} unk={}", u.launches, u.calls, u.unk);
        let row = index_row(u.seq, kind(u.run), u.fnv, &facts, &u.label);
        if let Err(e) = self.index.write_all(row.as_bytes()).and_then(|_| self.text.flush()) { self.fail(e); }
        if u.unk > 0 {
            let label = if u.label.is_empty() { "-" } else { &u.label };
            eprintln!("{LAUNCH_DUMP}: {} values in no registry range or table ({} {label})", u.unk, kind(u.run));
        }
    }

    /// A line made by `make` (from the registry, into the line given), in the open unit: a launch's or a call's.
    fn write(&mut self, launch: bool, make: impl FnOnce(&Registry, &mut String)) {
        let mut line = mem::take(&mut self.line);
        line.clear();
        let unk = {
            let reg = registry::global();
            let before = reg.misses();
            make(&reg, &mut line);
            reg.misses() - before
        };
        line.push('\n');
        self.push(launch, unk, &line);
        self.line = line;
    }

    /// `line` in the open unit (one for launches outside any run if none is open): its digest, its counts, its text.
    fn push(&mut self, launch: bool, unk: u64, line: &str) {
        if self.unit.is_none() { self.begin(false, ""); }
        let Some(u) = self.unit.as_mut() else { return };
        u.fnv = fnv64_more(u.fnv, line.as_bytes());
        if launch { u.launches += 1 } else { u.calls += 1 }
        u.unk += unk;
        self.put(line);
    }

    fn put(&mut self, s: &str) {
        if let Err(e) = self.text.write_all(s.as_bytes()) { self.fail(e); }
    }

    fn fail(&mut self, e: io::Error) {
        if !mem::replace(&mut self.failed, true) { eprintln!("{LAUNCH_DUMP}: {e} (the capture is incomplete)"); }
    }
}

/// A unit's kind: a run, or the launches outside any run.
fn kind(run: bool) -> &'static str { if run { "run" } else { "outside" } }

/// A launch's line: `<kernel> g=<x>,<y>,<z> b=<x>,<y>,<z> lds=<bytes>`, then each argument the kernel's table lists,
/// read from `params` -- a pointer as the registry names it (`null` for none), a value as hex. A function no kernel
/// was loaded as is `?` with its arguments left out; arguments that cannot be read (passed in `extra`, or a null
/// argument pointer) are `?`. Each `?` is counted by `reg`.
#[allow(clippy::too_many_arguments)]
unsafe fn launch_line(reg: &Registry, k: Option<&Kernel>, grid: [u32; 3], block: [u32; 3], lds: u32,
                      params: *mut *mut c_void, extra: *mut *mut c_void, out: &mut String) {
    let ([gx, gy, gz], [bx, by, bz]) = (grid, block);
    let Some(k) = k else {
        reg.miss();
        let _ = write!(out, "? g={gx},{gy},{gz} b={bx},{by},{bz} lds={lds}");
        return;
    };
    let _ = write!(out, "{} g={gx},{gy},{gz} b={bx},{by},{bz} lds={lds}", k.name);
    if k.args.is_empty() { return; }
    if params.is_null() || !extra.is_null() {
        reg.miss();
        out.push_str(" ?");
        return;
    }
    for (i, a) in k.args.iter().enumerate() {
        out.push(' ');
        let p = unsafe { *params.add(i) } as *const u8;
        if p.is_null() {
            reg.miss();
            out.push('?');
        } else if a.ptr {
            // a pointer argument is 8 bytes (build.rs checks)
            pointer(reg, unsafe { ptr::read_unaligned(p as *const u64) } as usize, out);
        } else {
            hex(unsafe { slice::from_raw_parts(p, a.size as usize) }, out);
        }
    }
}

/// A BLAS call's line: `function`, then each field as `name=value` -- a number in decimal, a device pointer as the
/// registry names it (`null` for none), host bytes as hex.
fn blas_line(reg: &Registry, function: &str, fields: &[Field], out: &mut String) {
    out.push_str(function);
    for f in fields {
        match *f {
            Field::N(name, v) => { let _ = write!(out, " {name}={v}"); }
            Field::P(name, p) => {
                let _ = write!(out, " {name}=");
                pointer(reg, p as usize, out);
            }
            Field::X(name, b) => {
                let _ = write!(out, " {name}=");
                hex(b, out);
            }
        }
    }
}

/// A device pointer: `null`, or the registry's `name+0x<offset>` (`?`, counted, in no range).
fn pointer(reg: &Registry, p: usize, out: &mut String) {
    if p == 0 { out.push_str("null") } else { reg.write(p, out) }
}

/// Bytes as the little-endian number they hold, in hex: `0x3f800000` for an f32 1.0, `0x0` for zeros.
fn hex(b: &[u8], out: &mut String) {
    out.push_str("0x");
    let mut digits = b.iter().rev().skip_while(|&&x| x == 0);
    match digits.next() {
        None => out.push('0'),
        Some(first) => {
            let _ = write!(out, "{first:x}");
            for x in digits { let _ = write!(out, "{x:02x}"); }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::env;
    use std::ffi::c_void;
    use std::fs;
    use std::process;
    use std::ptr::{null, null_mut};

    use super::{blas_line, hex, kernel_args, launch_line, launcher, on, unit, Arg, Field, Kernel, Log, HEADER, INDEX,
                KERNELS, TEXT};
    use crate::corpus::{fnv64, index_row};
    use crate::hip::{HipError, LaunchKernel};
    use crate::registry::Registry;

    fn registry() -> Registry {
        let mut r = Registry::default();
        r.add("w:blk.0.attn_norm.weight".into(), 0x1000_0000, 0x100);
        r.add("region:scratch".into(), 0x7000_0000, 0x1000);
        r
    }

    /// add_f32(a, b, c, n) as its code object declares it
    static ADD: Kernel = Kernel { name: "add_f32", kernarg: 28, args: &[
        Arg { at: 0, size: 8, ptr: true }, Arg { at: 8, size: 8, ptr: true }, Arg { at: 16, size: 8, ptr: true },
        Arg { at: 24, size: 4, ptr: false },
    ] };

    /// A launch of `k` with these argument values, as kernels.rs passes them: an array of pointers to each.
    fn line(reg: &Registry, k: Option<&Kernel>, a: usize, b: usize, c: usize, n: u32, extra: bool) -> String {
        let (mut a, mut b, mut c, mut n) = (a, b, c, n);
        let mut params = [&mut a as *mut _ as *mut c_void, &mut b as *mut _ as *mut c_void,
                          &mut c as *mut _ as *mut c_void, &mut n as *mut _ as *mut c_void];
        let mut out = String::new();
        let mut x = [null_mut::<c_void>(); 1];
        let extra = if extra { x.as_mut_ptr() } else { null_mut() };
        unsafe { launch_line(reg, k, [4, 1, 1], [256, 1, 1], 0, params.as_mut_ptr(), extra, &mut out) };
        out
    }

    #[test]
    fn a_launch_line_names_the_kernel_and_each_argument() {
        let reg = registry();
        assert_eq!(line(&reg, Some(&ADD), 0x7000_0000, 0x1000_0040, 0x7000_0400, 1024, false),
                   "add_f32 g=4,1,1 b=256,1,1 lds=0 region:scratch+0x0 w:blk.0.attn_norm.weight+0x40 \
                    region:scratch+0x400 0x400");
        // an absent tensor is a null pointer, which names nothing and misses nothing
        assert_eq!(line(&reg, Some(&ADD), 0x7000_0000, 0, 0x7000_0400, 0, false),
                   "add_f32 g=4,1,1 b=256,1,1 lds=0 region:scratch+0x0 null region:scratch+0x400 0x0");
        assert_eq!(reg.misses(), 0);
        // the same launch where the scratch is somewhere else: the same line
        let mut moved = Registry::default();
        moved.add("w:blk.0.attn_norm.weight".into(), 0x2000_0000, 0x100);
        moved.add("region:scratch".into(), 0x9100_0000, 0x1000);
        assert_eq!(line(&moved, Some(&ADD), 0x9100_0000, 0x2000_0040, 0x9100_0400, 1024, false),
                   line(&reg, Some(&ADD), 0x7000_0000, 0x1000_0040, 0x7000_0400, 1024, false));
    }

    #[test]
    fn what_the_tables_do_not_know_is_a_counted_question_mark() {
        let reg = registry();
        // a pointer in no range
        assert!(line(&reg, Some(&ADD), 0x7000_1000, 0x1000_0040, 0x7000_0400, 1, false).contains("lds=0 ? w:"));
        assert_eq!(reg.misses(), 1);
        // a function no kernel was loaded as: its arguments cannot be read
        assert_eq!(line(&reg, None, 0x7000_0000, 0, 0, 1, false), "? g=4,1,1 b=256,1,1 lds=0");
        assert_eq!(reg.misses(), 2);
        // arguments passed in `extra`
        assert_eq!(line(&reg, Some(&ADD), 0x7000_0000, 0, 0, 1, true), "add_f32 g=4,1,1 b=256,1,1 lds=0 ?");
        assert_eq!(reg.misses(), 3);
    }

    #[test]
    fn a_blas_line_is_its_fields() {
        let reg = registry();
        let mut out = String::new();
        blas_line(&reg, "hipblasSgemm", &[Field::N("transA", 112), Field::N("m", 8),
                                          Field::X("alpha", &1f32.to_le_bytes()), Field::X("beta", &0f32.to_le_bytes()),
                                          Field::P("A", 0x1000_0010 as *const c_void),
                                          Field::P("C", 0x7000_0800 as *const c_void), Field::P("D", null())],
                  &mut out);
        assert_eq!(out, "hipblasSgemm transA=112 m=8 alpha=0x3f800000 beta=0x0 A=w:blk.0.attn_norm.weight+0x10 \
                         C=region:scratch+0x800 D=null");
        assert_eq!(reg.misses(), 0);
    }

    #[test]
    fn values_are_the_little_endian_numbers_they_hold() {
        let h = |b: &[u8]| { let mut s = String::new(); hex(b, &mut s); s };
        assert_eq!(h(&0u32.to_le_bytes()), "0x0");
        assert_eq!(h(&0x3c00u16.to_le_bytes()), "0x3c00");
        assert_eq!(h(&(-1i32).to_le_bytes()), "0xffffffff");
        assert_eq!(h(&0x0102_0000_0000_0304u64.to_le_bytes()), "0x102000000000304");
        assert_eq!(h(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0xab]), "0xab000000000000000001");
        assert_eq!(h(&[]), "0x0");
    }

    #[test]
    fn the_argument_table_accounts_for_every_kernarg_segment() {
        // what build.rs checked, from the table it wrote: sorted, each kernel's arguments in order and not
        // overlapping, ending where its segment ends, every pointer 8 bytes
        assert!(KERNELS.len() > 50, "{} kernels", KERNELS.len());
        assert!(KERNELS.windows(2).all(|w| w[0].name < w[1].name));
        for k in KERNELS {
            let mut end = 0;
            for a in k.args {
                assert!(a.at >= end && (!a.ptr || a.size == 8), "{}", k.name);
                end = a.at + a.size;
            }
            assert_eq!(end, k.kernarg, "{}", k.name);
        }
        // kernels.rs's launches against it: add_f32(a, b, c, n), and kda_scan's 13 (its mutant's 14, `variant` last)
        let add = kernel_args("add_f32").unwrap();
        assert_eq!(add.args.iter().map(|a| (a.at, a.size, a.ptr)).collect::<Vec<_>>(),
                   ADD.args.iter().map(|a| (a.at, a.size, a.ptr)).collect::<Vec<_>>());
        assert_eq!(kernel_args("kda_scan").unwrap().args.len(), 13);
        assert_eq!(kernel_args("kda_scan_mutant").unwrap().args.len(), 14);
        assert!(kernel_args("no_such_kernel").is_none());
    }

    #[test]
    fn units_digest_their_lines_and_index_like_the_corpus() {
        let dir = env::temp_dir().join(format!("inspiral-capture-test-{}", process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut log = Log::create(dir.clone()).unwrap();
        // a launch outside any run opens a unit for it, which the next run's unit ends
        log.push(true, 0, "exl3_fold2 g=1,1,1 b=256,1,1 lds=0\n");
        let run = log.begin(true, "dec lane=0 rows=1 head=all snaps=1");
        log.push(true, 0, "add_f32 g=1,1,1 b=256,1,1 lds=0 ?\n");
        log.push(false, 1, "hipblasSgemm m=8\n");
        // a guard's end closes only its own unit
        log.end(Some(run + 1));
        log.end(Some(run));
        log.end(None);
        drop(log);
        let index = fs::read_to_string(dir.join(INDEX)).unwrap();
        assert_eq!(index, format!("{HEADER}{}{}",
                                  index_row(1, "outside", fnv64(b"exl3_fold2 g=1,1,1 b=256,1,1 lds=0\n"),
                                            "launches=1 calls=0 unk=0", ""),
                                  index_row(2, "run", fnv64(b"add_f32 g=1,1,1 b=256,1,1 lds=0 ?\nhipblasSgemm m=8\n"),
                                            "launches=1 calls=1 unk=1", "dec lane=0 rows=1 head=all snaps=1")));
        assert_eq!(fs::read_to_string(dir.join(TEXT)).unwrap(),
                   "== outside -\nexl3_fold2 g=1,1,1 b=256,1,1 lds=0\n== run dec lane=0 rows=1 head=all snaps=1\n\
                    add_f32 g=1,1,1 b=256,1,1 lds=0 ?\nhipblasSgemm m=8\n");
        // a second run into the same directory would mix: refused
        assert!(Log::create(dir.clone()).err().unwrap().contains("holds a capture already"));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[allow(clippy::too_many_arguments)]
    unsafe extern "C" fn real(_: *mut c_void, _: u32, _: u32, _: u32, _: u32, _: u32, _: u32, _: u32, _: *mut c_void,
                              _: *mut *mut c_void, _: *mut *mut c_void) -> HipError { 0 }

    #[test]
    fn the_capture_off_hands_out_the_runtime_launcher_and_opens_no_unit() {
        // no capture in a test process
        assert!(!on());
        assert_eq!(launcher(real) as usize, real as LaunchKernel as usize);
        assert!(unit("dec lane=0 rows=1").is_none());
    }
}
