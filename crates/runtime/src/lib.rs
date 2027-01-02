//! inspiral's GPU runtime. It records a forward pass as a graph of launches, finishes the recording into a plan, and
//! runs the plan's launches on a stream of the process's one HIP runtime. It depends on no ggml crate.
//!
//! # Modules
//!
//! From a kernel to its launch:
//! - `hip`: the HIP runtime, found or loaded (`hip::open`), its entry points, the device, and the one place that
//!   allocates device memory (`hip::alloc`).
//! - `kernels`: the code object that build.rs builds from `kernels-rs/gpu`, embedded and loaded once, and a launcher
//!   per listed kernel. A launcher checks its arguments and returns the launch as a `Dispatch`; it issues nothing.
//! - `funnel`: the one place that issues a `Dispatch`, and hands a product to its BLAS library.
//! - `legacy`: the kernels outside the list (abi's `LEGACY`: probes, controls and test-only kernels), launched by hand.
//!   They serve per-operation tests, which hold one operation's result on the device to its reference. No such test is
//!   in this crate: its own tests need no device.
//! - `hipblas`, `blaslt`, `rocblas`: the BLAS libraries, each opened from the HIP runtime's directory, and their GEMMs.
//! - `shared`: the one handle of each BLAS library, which the threads and streams of the process take in turn.
//!
//! From a graph to its run:
//! - `tensor`: a device tensor as a launch sees it.
//! - `lk`: a launch with its typed params, and what it does to each of its sources and to its output.
//! - `rec`: the recorder. It holds a graph's nodes, and finishes them into a `Planned`: their order, the lives and
//!   offsets of the tensors the plan owns, and the tape.
//! - `ops`: the launches behind the nodes, and in ops/ the builders that record them. A launch is lowered where its
//!   plan is finished: to its dispatches, or to one product of a BLAS library.
//! - `layout`: where each tensor a plan owns goes in the plan's memory.
//! - `mem`: device memory: the plans' regions, the persistent tensors' memory, and the copies to and from it.
//! - `exec`: the tape, a plan's lowered launches in order, and its run.
//! - `plan`, `backend`: the plans, and the `Backend` that makes and runs them, with its device, stream and switches
//!   (`ExecOpts`).
//!
//! The instruments, off until the caller turns them on: `capture` writes each launch and BLAS call, `corpus` a record
//! of each plan's layout and tape, and `registry` gives both a name for each device address, so that the dumps of two
//! runs can be compared.
//!
//! # Rules
//!
//! The tests below read the crate's sources as text and hold these rules:
//! - No source file names ggml-sys, and the code names no ggml module (`runtime_names_no_ggml`).
//! - Launches have one funnel (`one_funnel`). hipModuleLaunchKernel's table entry is named in hip.rs, funnel.rs and
//!   legacy.rs only; its type, and the capture's hand-out of it, in hip.rs and capture.rs only. A `LegacyFn` is made in
//!   `Legacy::by_name` only. The BLAS libraries' GEMM entries are read in their wrappers only.
//! - Device memory has one funnel (`one_allocation_funnel`): `hip::alloc` and `DevBuf`'s drop, which count every
//!   hipMalloc and hipFree.
//! - The launchers in kernels.rs issue nothing (`kernels_issue_nothing`), and a launch that is lowered reads no
//!   tensor's address, which is a placeholder until the plan is bound (`lowerings_read_no_address`).
//! - The sources read no environment (`env_ban`). A flag the crate needs is handed to it, as `ExecOpts` to
//!   `Backend::new` and rocBLAS's launch log to `rocblas::set_log`. The caller also opens the dumps, and then sets the
//!   flag that `registry::on` returns; no code of the crate outside its tests does either (registry.rs's test holds
//!   this).

pub mod hip;
pub mod mem;
pub mod kernels;
pub mod funnel;
pub mod legacy;
pub mod ops;
mod exec;
mod layout;
pub mod tensor;
pub mod lk;
pub mod rec;
pub mod plan;
pub mod backend;
mod shared;
mod hipblas;
pub mod blaslt;
pub mod rocblas;
pub mod capture;
pub mod corpus;
pub mod registry;

/// The runtime's sources, this file first: the instruments' (capture.rs, corpus.rs, registry.rs) are read apart.
#[cfg(test)]
pub(crate) const SOURCES: [(&str, &str); 33] = [
    ("lib.rs", include_str!("lib.rs")), ("hip.rs", include_str!("hip.rs")), ("mem.rs", include_str!("mem.rs")),
    ("kernels.rs", include_str!("kernels.rs")),
    ("funnel.rs", include_str!("funnel.rs")), ("legacy.rs", include_str!("legacy.rs")),
    ("ops.rs", include_str!("ops.rs")), ("exec.rs", include_str!("exec.rs")),
    ("layout.rs", include_str!("layout.rs")), ("tensor.rs", include_str!("tensor.rs")),
    ("lk.rs", include_str!("lk.rs")), ("rec.rs", include_str!("rec.rs")),
    ("plan.rs", include_str!("plan.rs")), ("backend.rs", include_str!("backend.rs")),
    ("shared.rs", include_str!("shared.rs")), ("hipblas.rs", include_str!("hipblas.rs")),
    ("blaslt.rs", include_str!("blaslt.rs")),
    ("rocblas.rs", include_str!("rocblas.rs")),
    ("ops/elem.rs", include_str!("ops/elem.rs")), ("ops/norm.rs", include_str!("ops/norm.rs")),
    ("ops/copy.rs", include_str!("ops/copy.rs")), ("ops/counters.rs", include_str!("ops/counters.rs")),
    ("ops/exl3.rs", include_str!("ops/exl3.rs")),
    ("ops/moe.rs", include_str!("ops/moe.rs")), ("ops/weights.rs", include_str!("ops/weights.rs")),
    ("ops/kda.rs", include_str!("ops/kda.rs")),
    ("ops/lid.rs", include_str!("ops/lid.rs")), ("ops/dsa.rs", include_str!("ops/dsa.rs")),
    ("ops/hc.rs", include_str!("ops/hc.rs")), ("ops/residual.rs", include_str!("ops/residual.rs")),
    ("ops/ngram.rs", include_str!("ops/ngram.rs")), ("ops/sparse.rs", include_str!("ops/sparse.rs")),
    ("ops/blas.rs", include_str!("ops/blas.rs")),
];

#[cfg(test)]
pub(crate) mod tests {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;
    use std::fs::{read_dir, read_to_string};
    use std::path::Path;

    use super::SOURCES;

    /// The modules a path in `text` names first: after `crate::`, or after the last `super::` of a chain, a group's
    /// top-level paths included. No module of the crate, at any level, has a name the test below looks for, so a
    /// `super::` path's head of one of them is a finding as a `crate::` path's is.
    fn heads(text: &str) -> Vec<&str> {
        fn ident(s: &str) -> &str {
            let s = s.trim_start();
            s.strip_prefix("r#").unwrap_or(s).split(|c: char| !(c.is_alphanumeric() || c == '_')).next().unwrap_or("")
        }
        let mut starts: Vec<usize> = ["crate::", "super::"].iter()
            .flat_map(|p| text.match_indices(p).map(move |(at, _)| at + p.len())).collect();
        starts.sort_unstable();
        let mut heads = Vec::new();
        for rest in starts.into_iter().map(|at| &text[at..]).filter(|rest| !rest.starts_with("super::")) {
            let Some(group) = rest.strip_prefix('{') else { heads.push(ident(rest)); continue };
            heads.push(ident(group));
            let mut depth = 0;
            for (i, c) in group.char_indices() {
                match c {
                    '{' => depth += 1,
                    '}' if depth == 0 => break,
                    '}' => depth -= 1,
                    ',' if depth == 0 => heads.push(ident(&group[i + 1..])),
                    _ => {}
                }
            }
        }
        heads.retain(|&h| h != "super");
        heads
    }

    /// `text`'s code outside its test modules -- each `#[cfg(test)]` mod, from the attribute to the `}` that closes
    /// it: the first line after it not indented past it -- its comment lines left out. Err where that line is not the
    /// mod's `}` alone, or there is none, rather than read the code after it as the module's.
    pub(crate) fn non_test(text: &str) -> Result<String, String> {
        let lines: Vec<&str> = text.lines().collect();
        let indent = |l: &str| l.len() - l.trim_start().len();
        let (mut out, mut i) = (String::new(), 0);
        while i < lines.len() {
            let next = lines.get(i + 1).copied().unwrap_or_default();
            let opens = next.split_whitespace().any(|w| w == "mod") && next.trim_end().ends_with('{');
            if lines[i].trim() == "#[cfg(test)]" && opens {
                let end = lines[i + 2..].iter().position(|l| !l.trim().is_empty() && indent(l) <= indent(next))
                    .map(|k| i + 2 + k).ok_or_else(|| format!("line {}: a test module with no end", i + 2))?;
                if lines[end] != format!("{}}}", &next[..indent(next)]) {
                    return Err(format!("line {}: {:?} ends the test module of line {}", end + 1, lines[end], i + 2));
                }
                i = end;
            } else if !lines[i].trim_start().starts_with("//") {
                out.extend([lines[i], "\n"]);
            }
            i += 1;
        }
        Ok(out)
    }

    /// The ggml boundary. No source file of the crate names ggml-sys (its name as Rust code spells it), in its tests
    /// and its comments too. The code names no ggml module: no path's head is `ggml` or `ext` (`crate::ggml`, or a
    /// `super::` chain to it), the names this test takes for a binding to ggml. The compiler refuses such a path while
    /// the crate has no such module; this holds the words, in a `#[cfg(test)]` item outside a test module too. Paths,
    /// not the letters: hipblas.rs's `*_like_ggml` names none, `r#ggml` does; nor does it see a blank or a comment
    /// inside a path, or a macro's expansion. And by its letters: `ggml_backend` nowhere in the code, a declaration of
    /// its own included (ggml's backend API, which the crate never calls).
    #[test]
    fn runtime_names_no_ggml() {
        let sys = concat!("ggml", "_sys");
        // the reader, on a probe spelled so that this file does not hold it: the code before, between and after two
        // test modules (one with a test module in it, one a `pub(super) mod`), a comment, a group naming both; and an
        // Err for a test module that a stray line or the file's end closes
        let spell = |lines: &[&str]| lines.join("\n").replace("SYS", sys).replace("CRATE", "crate");
        let probe = spell(&["use SYS::X;", "#[cfg(test)]", "mod tests {", "    use SYS::Y;", "    #[cfg(test)]",
                            "    mod deep {", "    }", "    use CRATE::ggml::Z;", "}", "use CRATE::{ext, ggml::C};",
                            "// CRATE::ggml", "#[cfg(test)]", "pub(super) mod readers {", "    use CRATE::ext::W;", "}",
                            "fn f() { SYS::g() }"]);
        let kept = non_test(&probe).expect("the probe's test modules close");
        assert_eq!(kept, spell(&["use SYS::X;", "use CRATE::{ext, ggml::C};", "fn f() { SYS::g() }", ""]));
        for open in [&["#[cfg(test)]", "mod tests {", "    use SYS::Y;", "} // closed", "use SYS::X;"][..],
                     &["#[cfg(test)]", "mod tests {", "use SYS::X;", "}"], &["#[cfg(test)]", "mod tests {", "    x"]] {
            assert!(non_test(&spell(open)).is_err(), "{open:?}");
        }
        // what code names: ggml-sys as a word, `ggml` and `ext` as the heads of paths, `super::` chains' too
        let names = |code: &str| -> Vec<String> {
            let crates = code.lines().any(|l| words(l, sys).next().is_some()).then_some(sys);
            let mut names: Vec<String> = heads(code).into_iter().filter(|h| ["ggml", "ext"].contains(h))
                .chain(crates).map(String::from).collect();
            names.sort();
            names.dedup();
            names
        };
        assert_eq!(names(&kept), ["ext", "ggml", sys]);
        assert_eq!(names("use super::super::ext::E;\nuse super::super::{ggml::D};"), ["ext", "ggml"]);
        let sources = crate_sources();
        let code: Vec<(&str, String)> = sources.iter()
            .map(|(f, text)| (f.as_str(), non_test(text).unwrap_or_else(|e| panic!("{f}: {e}")))).collect();
        let named: Vec<(&str, Vec<String>)> = code.iter().map(|(f, c)| (*f, names(c))).filter(|(_, n)| !n.is_empty())
            .collect();
        assert!(named.is_empty(), "the crate's code naming ggml: {named:?}");
        let backends: Vec<&str> = code.iter().filter(|(_, c)| c.contains("ggml_backend")).map(|(f, _)| *f).collect();
        assert!(backends.is_empty(), "the crate's code naming ggml's backend API: {backends:?}");
        let tests: Vec<&str> = sources.iter().filter(|(_, t)| t.lines().any(|l| words(l, sys).next().is_some()))
            .map(|(f, _)| f.as_str()).collect();
        assert!(tests.is_empty(), "the files naming {sys}: {tests:?}");
    }

    /// Every source file of the crate, by its path under src/.
    pub(crate) fn crate_sources() -> Vec<(String, String)> {
        fn walk(dir: &Path, under: &str, out: &mut Vec<(String, String)>) {
            for e in read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
                let path = e.expect("a directory entry").path();
                let name = format!("{under}{}", path.file_name().unwrap_or_default().to_string_lossy());
                if path.is_dir() {
                    walk(&path, &format!("{name}/"), out);
                } else if name.ends_with(".rs") {
                    out.push((name, read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))));
                }
            }
        }
        let mut out = Vec::new();
        walk(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), "", &mut out);
        out.sort();
        out
    }

    /// `text`'s code: its lines but the comment lines.
    fn code(text: &str) -> impl Iterator<Item = &str> { text.lines().filter(|l| !l.trim_start().starts_with("//")) }

    /// Where `line` holds `probe` outside a longer identifier.
    fn words<'a>(line: &'a str, probe: &'a str) -> impl Iterator<Item = usize> + 'a {
        let ident = |c: char| c.is_alphanumeric() || c == '_';
        line.match_indices(probe).map(|(at, _)| at)
            .filter(move |&at| !(probe.starts_with(ident) && line[..at].ends_with(ident)))
            .filter(move |&at| !line[at + probe.len()..].starts_with(ident))
    }

    /// One funnel, file by file. The crate's sources whose code names hipModuleLaunchKernel's table
    /// entry are hip.rs (the entry, and where it is resolved), funnel.rs (`issue`, every listed kernel's) and
    /// legacy.rs (LEGACY's five launchers), each as many times as that; the entry's type (a second entry, a resolved
    /// pointer) and the capture's `launcher` (it hands out the trampoline) are named in hip.rs and capture.rs alone, as
    /// often as counted here. A launch anywhere else, or a second one in those files, fails here unless its handle
    /// names none of them (a function type spelled out, a `transmute`). The BLAS libraries' GEMM entries, private to
    /// their wrappers, are read in those wrappers alone; they take a `Product`, and what sets a stream a `Switch`,
    /// which shared.rs alone gives. legacy.rs's launches take a `LegacyFn`, whose field is
    /// private; no other file names the type, and legacy.rs makes one in `Legacy::by_name` alone, from a name on abi's
    /// `LEGACY` (its test).
    #[test]
    fn one_funnel() {
        // the probes, spelled so that this file does not hold them
        let entry = concat!("module_launch", "_kernel");
        let entry_type = concat!("Launch", "Kernel");
        let hand_out = concat!("launch", "er");
        let legacy_fn = concat!("Legacy", "Fn");
        let gemms = [concat!(".", "sgemm"), concat!(".", "gemm_ex"), concat!(".", "gemm_strided_batched_ex"),
                     concat!(".", "matmul")];
        let sources = crate_sources();
        // the files whose code holds one of `probes`, and how many times
        let holding = |probes: &[&str]| -> Vec<(&str, usize)> {
            sources.iter().map(|(f, text)| {
                (f.as_str(), code(text).map(|l| probes.iter().map(|p| words(l, p).count()).sum::<usize>()).sum())
            }).filter(|&(_, n)| n > 0).collect()
        };
        let files = |probes: &[&str]| -> Vec<&str> { holding(probes).into_iter().map(|(f, _)| f).collect() };
        assert_eq!(holding(&[entry]), [("funnel.rs", 1), ("hip.rs", 2), ("legacy.rs", 5)],
                   "hipModuleLaunchKernel's callers");
        assert_eq!(holding(&[entry_type]), [("capture.rs", 6), ("hip.rs", 3)], "{entry_type}'s holders");
        assert_eq!(holding(&[hand_out]), [("capture.rs", 3), ("hip.rs", 1)], "{hand_out}'s holders");
        assert_eq!(files(&gemms), ["blaslt.rs", "hipblas.rs", "rocblas.rs"],
                   "the GEMM entries' readers");
        // each entry's field, whose handle is one that shared.rs gave for the product's stream, and what sets that
        let fields = |names: &[&str], takes: &str| {
            let of: Vec<&str> = sources.iter().flat_map(|(_, text)| code(text)).map(str::trim)
                .filter(|l| names.iter().any(|n| l.starts_with(&format!("{n}: unsafe")))).collect();
            assert!(of.iter().all(|l| l.contains(&format!("extern \"C\" fn({takes}<'_>, "))), "{of:#?}");
            of.len()
        };
        assert_eq!((fields(&gemms.map(|g| &g[1..]), "Product"), fields(&["set_stream"], "Switch")), (5, 2));
        // legacy.rs's code names the type as a field's or a parameter's (`: LegacyFn`), and otherwise only in its
        // definition, its impl and by_name's constructor; `Self` would be a second constructor's, and is not written
        assert_eq!(files(&[legacy_fn]), ["legacy.rs"], "{legacy_fn}'s holders");
        let legacy = sources.iter().find(|(f, _)| f == "legacy.rs").map_or("", |(_, t)| t.as_str());
        let made: Vec<&str> = code(legacy)
            .filter(|l| words(l, legacy_fn).any(|at| !l[..at].ends_with(": ")) || words(l, "Self").next().is_some())
            .map(str::trim).collect();
        assert_eq!(made.len(), 3, "legacy.rs's {legacy_fn} outside a field's or a parameter's type: {made:#?}");
    }

    /// One allocation funnel. hipMalloc's and hipFree's table entries, private to hip.rs,
    /// are read there alone, once each, and named there three times each (the field, its lookup, its read): in
    /// `alloc`, whose code is held line for line (hipMalloc checked, then its two counts: a failed one counts nothing),
    /// and in `DevBuf::freed`, held the same (its count, then hipFree checked), which `release` and the drop call. The
    /// three counters are named three times each
    /// (the static, that write, `allocated`'s load, whose line is held too). hip.rs's code names `DevBuf` five times
    /// (its declaration, `alloc`'s return type and literal, the two impl headers) and `Self` never, so that no other
    /// line of hip.rs makes a `DevBuf` or implements a trait for one, however it is spaced. All of this is read as
    /// text, not as what a name is bound to: `nm -D` shows what a linked program imports. No code line of the crate's
    /// Rust sources or of native/'s C++ names another of HIP's allocation entry points, nor hipMalloc or hipFree but
    /// hip.rs's two lookups, its free's Err label and the Err label a caller hands the funnel (`hip::alloc(..,
    /// "hipMalloc ..")`). Not seen here: an entry's name made at run time (`concat!`, `format!`) and handed to `dlsym`,
    /// a derived trait, a `DevBuf` copied or made by `unsafe` code outside hip.rs (`ptr::read`, `transmute`), and other
    /// crates.
    #[test]
    fn one_allocation_funnel() {
        // the probes, spelled so that this file does not hold them
        let (malloc, free) = (concat!(".", "malloc"), concat!(".", "free"));
        let (malloc_name, free_name) = (concat!("hip", "Malloc"), concat!("hip", "Free"));
        let sources = crate_sources();
        let holding = |probe: &str| -> Vec<(&str, usize)> {
            sources.iter().map(|(f, text)| (f.as_str(), code(text).map(|l| words(l, probe).count()).sum()))
                .filter(|&(_, n)| n > 0).collect()
        };
        assert_eq!(holding(malloc), [("hip.rs", 1)], "{malloc_name}'s callers");
        assert_eq!(holding(free), [("hip.rs", 1)], "{free_name}'s callers");
        let text = |f: &str| sources.iter().find(|(g, _)| g == f).map_or("", |(_, t)| t.as_str());
        let hip = text("hip.rs");
        for (probe, n) in [(&malloc[1..], 3), (&free[1..], 3), ("ALLOCS", 3), ("ALLOC_BYTES", 3), ("FREES", 3),
                           ("DevBuf", 5), ("Self", 0)] {
            assert_eq!(code(hip).map(|l| words(l, probe).count()).sum::<usize>(), n, "hip.rs names {probe}");
        }
        // a function's code lines, trimmed: those after its signature's line, to the closing brace at that indent
        fn body<'a>(text: &'a str, sig: &str) -> Vec<&'a str> {
            let mut lines = text.lines().skip_while(|l| !l.contains(sig));
            let Some(first) = lines.next() else { return Vec::new() };
            let end = format!("{}}}", &first[..first.len() - first.trim_start().len()]);
            lines.take_while(|l| *l != end).map(str::trim).filter(|l| !l.starts_with("//")).collect()
        }
        assert_eq!(body(hip, "pub fn alloc("), ["let hip = get()?;", "let mut ptr = null_mut();",
                   concat!("hip.check(unsafe { (hip.", "malloc)(&mut ptr, bytes) }, what)?;"),
                   "ALLOCS.fetch_add(1, Relaxed);", "ALLOC_BYTES.fetch_add(bytes as u64, Relaxed);",
                   "Ok(DevBuf { ptr })"]);
        assert_eq!(body(hip, "fn freed(&self)"),
                   ["FREES.fetch_add(1, Relaxed);", "let hip = get()?;",
                    concat!("hip.check(unsafe { (hip.", "free)(self.ptr) }, \"hip", "Free\")")]);
        assert_eq!(body(hip, "fn drop(&mut self)"), ["if let Err(e) = self.freed() { warn!(\"{e}\"); }"]);
        assert_eq!(hip.matches("freed()").count(), 2, "called by release and by the drop");
        let made: Vec<&str> = code(hip).map(str::trim).filter(|l| l.contains("DevBuf {") || l.contains("Self {"))
            .collect();
        assert_eq!(made, ["pub struct DevBuf {", "Ok(DevBuf { ptr })", "impl DevBuf {", "impl Drop for DevBuf {"]);
        let read = concat!("pub fn allocated() -> [u64; 3] { ",
                           "[ALLOCS.load(Relaxed), ALLOC_BYTES.load(Relaxed), FREES.load(Relaxed)] }");
        assert!(code(hip).any(|l| l == read), "hip.rs's allocated(): {read}");
        let ident = |c: char| c.is_alphanumeric() || c == '_';
        // HIP's allocation entry points by name, each line's, in src/ and in native/'s C++ (built into the crate)
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("native");
        let native: Vec<(String, String)> = read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
            .map(|e| e.expect("a directory entry").path())
            .map(|p| (p.display().to_string(), read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))))
            .collect();
        assert!(!native.is_empty(), "{} read as empty", dir.display());
        let entry = |t: &&str| t.starts_with("hip") && ["Malloc", "Alloc", "Free", "MemCreate", "MemRelease",
            "ArrayCreate", "Array3DCreate", "ArrayDestroy", "ExternalMemory", "IpcOpenMemHandle"]
            .iter().any(|w| t.contains(w));
        let named: Vec<(&str, Vec<&str>, &str)> = sources.iter().chain(&native).flat_map(|(f, text)| {
            code(text).filter_map(move |l| {
                let names: Vec<&str> = l.split(|c: char| !ident(c)).filter(entry).collect();
                (!names.is_empty()).then(|| (f.as_str(), names, l.trim()))
            })
        }).collect();
        let lookups: Vec<&(&str, Vec<&str>, &str)> = named.iter().filter(|(f, ..)| *f == "hip.rs").collect();
        assert!(matches!(lookups[..], [(_, a, la), (_, b, lb), (_, c, lc)] if a[..] == [malloc_name]
                         && b[..] == [free_name] && c[..] == [free_name] && la.contains("sym(") && lb.contains("sym(")
                         && lc.starts_with("hip.check(")), "hip.rs's two lookups and its free's label: {lookups:#?}");
        let label = format!("\"{malloc_name}");
        let labels = named.iter().filter(|(f, ..)| *f != "hip.rs").collect::<Vec<_>>();
        let funnel = |names: &[&str], l: &str| names.iter().all(|n| *n == malloc_name) && l.contains("hip::alloc(")
            && l.contains(&label);
        let stray: Vec<_> = labels.iter().filter(|(_, names, l)| !funnel(names, l)).collect();
        assert!(labels.len() > 5 && stray.is_empty(), "outside the funnel: {stray:#?} (of {} labels)", labels.len());
    }

    /// kernels.rs issues nothing: its launchers are pure functions that return dispatches, which their
    /// callers issue through the funnel. Its code reads no HIP entry point but the table load's two (hip.rs's `Hip`
    /// fields), takes from the crate the names its `use` lines below give and no others (no other `crate::` or
    /// `super::` path), names none of the ways to issue: the funnel's `issue`, `Issuer`, `issue_on`,
    /// `ready` and `Stream`, LEGACY's `launch_raw`, and names the loaded state (`Gpu`, `GPU`, `gpu`,
    /// `load`, `hip::get`, `Hip`) only in the lines that make and load it, so no launcher reaches for the GPU, which
    /// a lowering does not have. A launch planted in kernels.rs fails here, or in `one_funnel`.
    #[test]
    fn kernels_issue_nothing() {
        let source = |name: &str| SOURCES.iter().find(|&&(f, _)| f == name).map_or("", |&(_, t)| t);
        let (kernels, hip) = (source("kernels.rs"), source("hip.rs"));
        // hip.rs's `Hip`: its fields, the entry points
        let fields: Vec<&str> = hip.lines().skip_while(|l| !l.starts_with("pub struct Hip {")).skip(1)
            .take_while(|l| !l.starts_with('}')).map(str::trim).filter(|l| l.starts_with("pub"))
            .filter_map(|l| l.split_once(':')).filter_map(|(head, _)| head.split_whitespace().last()).collect();
        assert!(fields.len() > 10 && fields.contains(&"memcpy_async"), "hip.rs's Hip read as {fields:?}");
        let read: Vec<&str> = fields.into_iter()
            .filter(|f| code(kernels).any(|l| words(l, &format!(".{f}")).next().is_some())).collect();
        assert_eq!(read, ["module_load_data", "module_get_function"], "the HIP entry points kernels.rs reads");
        // a path's head, `crate::` or `super::`, after no identifier
        let ident = |c: char| c.is_alphanumeric() || c == '_';
        let head = |l: &str, p: &str| l.match_indices(p).any(|(at, _)| !l[..at].ends_with(ident));
        let paths: Vec<&str> = code(kernels).map(str::trim).filter(|l| head(l, "crate::") || head(l, "super::"))
            .collect();
        assert_eq!(paths, ["use crate::capture;", "use super::funnel::{Dispatch, Dispatches, Function, Geom};",
                           "use super::hip::{self, Hip};", "use super::legacy::Legacy;"], "what kernels.rs takes");
        let issuing: Vec<&str> = code(kernels).map(str::trim)
            .filter(|l| ["issue", "Issuer", "issue_on", "ready", "Stream", "launch_raw"]
                .iter().any(|p| words(l, p).next().is_some())).collect();
        assert!(issuing.is_empty(), "kernels.rs issues: {issuing:#?}");
        let loading: Vec<&str> = code(kernels).map(str::trim)
            .filter(|l| ["Gpu", "GPU", "gpu", "load", "get", "Hip"].iter().any(|p| words(l, p).next().is_some()))
            .collect();
        assert_eq!(loading, ["use super::hip::{self, Hip};", "pub struct Gpu {", "pub hip: &'static Hip,",
                             "fn load(hip: &Hip) -> Result<Table, String> {",
                             "legacy: unsafe { Legacy::load(hip, module)? },",
                             "pub(super) unsafe fn lookup(hip: &Hip, module: *mut c_void, name: &[u8]) \
                              -> Result<Function, String> {",
                             "static GPU: OnceLock<Result<Gpu, String>> = OnceLock::new();",
                             "pub fn load() -> Result<&'static Gpu, String> {",
                             "let hip = hip::get()?; // its Err, before a HIP runtime is loaded, is not kept",
                             "GPU.get_or_init(|| {", "let table = Table::load(hip)?;", "Ok(Gpu { hip, table })",
                             "pub fn gpu() -> Result<&'static Gpu, String> {",
                             "let loaded = GPU.get().ok_or(\"the kernels are not loaded: the GPU backend loads them \
                              (Backend::new) before any \\"], "where kernels.rs names the loaded state");
    }

    /// A lowered launch computes on placeholders (exec.rs): ops.rs's lowered fns and kernels.rs's launchers may offset
    /// a tensor's address within its tensor and pass it on, and nothing else. Held as text: no `unsafe` in a lowered
    /// fn (a `pub fn` over a sink) nor in kernels.rs past the code that loads the module, so that neither
    /// dereferences an address nor offsets one by a pointer's `add`; an address tested for null in kernels.rs's three
    /// lines alone (an absent source is null, which a placeholder never is) and nowhere in ops.rs's code, which reads
    /// an absent source through `f32_or_null`; and no alignment or address read in either. Not seen here: two
    /// addresses compared, or one cast to an integer by `as`, which the test builds' check at every resolve
    /// (`Tape::relowered`) meets wherever a launch's arguments depend on it.
    #[test]
    fn lowerings_read_no_address() {
        let code_of = |name: &str| {
            let text = SOURCES.iter().find(|&&(f, _)| f == name).map_or("", |&(_, t)| t);
            non_test(text).unwrap_or_else(|e| panic!("{name}: {e}"))
        };
        let (ops, kernels) = (code_of("ops.rs"), code_of("kernels.rs"));
        let holding = |text: &str, probe: &str| -> Vec<String> {
            text.lines().filter(|l| words(l, probe).next().is_some()).map(|l| l.trim().to_string()).collect()
        };
        // each lowered fn of ops.rs, from its name to its closing brace
        let lowered: Vec<&str> = ops.split("\npub fn ").skip(1)
            .filter(|f| f.split_once('(').is_some_and(|(_, args)| args.starts_with("sink: Sink, ")))
            .map(|f| f.split("\n}\n").next().unwrap_or(f)).collect();
        assert_eq!(lowered.len(), 72, "ops.rs's launches");
        for f in &lowered {
            let lowers = ["lower_into(sink, ", "lower_noted(sink, ", "lower_blas(sink, "].iter().any(|l| f.contains(l));
            assert!(holding(f, "unsafe").is_empty() && lowers, "a lowered launch: {f}");
        }
        assert_eq!(holding(&kernels, "unsafe"),
                   ["hip.check(unsafe { (hip.module_load_data)(&mut module, ELF.0.as_ptr() as *const c_void) },",
                    "let function = |name: &[u8]| unsafe { lookup(hip, module, name) };",
                    "legacy: unsafe { Legacy::load(hip, module)? },",
                    "pub(super) unsafe fn lookup(hip: &Hip, module: *mut c_void, name: &[u8]) -> Result<Function, \
                     String> {"],
                   "kernels.rs's unsafe code: the module's load");
        let nulls: Vec<String> = holding(&kernels, ".is_null()").iter()
            .map(|l| l.split(".is_null()").next().unwrap_or_default().to_string()).collect();
        assert_eq!(nulls, ["if splits == 0 || splits > MAX_SPLITS || (splits > 1 && cand",
                           "if splits == 0 || splits > MAX_SPLITS || (splits > 1 && cand", "if gate",
                           "let groups = rank / DOWN_ROWS + if inject"],
                   "kernels.rs's null tests");
        for probe in [".is_null()", ".is_none()", "is_aligned", "align_offset", ".addr()", "expose_provenance"] {
            let ops = holding(&ops, probe);
            assert!(ops.is_empty(), "ops.rs's code holds {probe}: {ops:#?}");
            // kernels.rs tests no tensor for absence (its `is_none` is an Option's), and null in the lines above
            let found = holding(&kernels, probe);
            assert!(probe.starts_with(".is_n") || found.is_empty(), "kernels.rs's code holds {probe}: {found:#?}");
        }
    }

    /// No code outside the crate records a launch without `unsafe`, but by a builder that shows its checks to be enough
    /// or by `Rec::cast_f16`, the memo of one, nor makes or changes an Import but by `Plan::export`. Held as text,
    /// since a `compile_fail` holds one case: rec.rs's `node`, `Out`, `ExtKey::import` and each field of `Import` are
    /// the crate's alone; `node` is `unsafe`, rec.rs's one word of it, and called in ops/ alone, and the `launch` it
    /// calls by it alone; each `unsafe` block in ops/ is one of those listed here, with its reason above it: a safe
    /// builder's node, and the fixtures' `Exl3Counters::fake`, which records nothing;
    /// rec.rs is the one file to name a builders' module; an Import is made in plan.rs, once. Not seen here: a call
    /// that a macro spells, and a new `pub fn` that gives out an Import which another fn made.
    #[test]
    fn launches_come_from_the_builders() {
        let sources: Vec<(String, String)> = crate_sources().into_iter().map(|(f, text)| {
            let code = non_test(&text).unwrap_or_else(|e| panic!("{f}: {e}"));
            (f, code.lines().filter(|l| !l.trim_start().starts_with("//")).map(|l| format!("{l}\n")).collect())
        }).collect();
        let code_of = |name: &str| sources.iter().find(|(f, _)| f == name).map_or("", |(_, code)| code.as_str());
        let rec = code_of("rec.rs");
        for private in ["    pub(super) unsafe fn node(&self, ", "pub(super) enum Out<'a> {",
                        "    pub(super) fn import(from: PlanId, root: Id) -> ExtKey {"] {
            assert_eq!(rec.matches(private).count(), 1, "the crate's alone: {private}");
        }
        let import = rec.split_once("pub struct Import {\n").and_then(|(_, t)| t.split_once("}\n")).expect("Import").0;
        assert!(import.lines().count() == 5 && import.lines().all(|l| l.starts_with("    pub(super) ")), "{import}");
        assert_eq!(words(rec, "unsafe").count(), 1, "rec.rs's unsafe code, `node`");
        // a line that heads a fn: qualifiers alone before its `fn`
        let heads = |l: &str| l.split_once("fn ").is_some_and(|(before, _)| {
            before.split_whitespace().all(|w| ["unsafe", "const"].contains(&w) || w.starts_with("pub"))
        });
        // a path into the crate's `ops`, or its import
        let into_ops = |l: &str| words(l, "ops").any(|at| {
            !l[..at].ends_with("std::") && (l[at..].starts_with("ops::") || l.trim_start().starts_with("use "))
        });
        let (mut nodes, mut calls, mut named) = (0, Vec::new(), Vec::new());
        for (f, code) in &sources {
            let (f, mut head) = (f.as_str(), "");
            for l in code.lines() {
                if heads(l) { head = l; }
                if l.contains(".node(") || words(l, "node").any(|at| l[..at].ends_with("::")) {
                    assert!(f.starts_with("ops/"), "{f}: a node in {head}");
                    nodes += 1;
                }
                let makes = ["rec.rs", "plan.rs"].contains(&f) && (l.contains(".launch(") || l.contains("Import {"));
                if f.starts_with("ops/") {
                    if l.contains("unsafe {") {
                        let name = head.split_once("fn ").map_or("", |(_, sig)| sig.split('(').next().unwrap_or(""));
                        calls.push((f, name));
                    }
                } else if makes || into_ops(l) {
                    named.push((f, l.trim()));
                }
            }
        }
        assert!(nodes >= 45, "the builders' nodes read: {nodes}");
        assert_eq!(calls, [("ops/copy.rs", "to_f16"), ("ops/copy.rs", "copy"), ("ops/copy.rs", "cast"),
                           ("ops/copy.rs", "widen"), ("ops/copy.rs", "cont"), ("ops/copy.rs", "concat_rows"),
                           ("ops/counters.rs", "fake"), ("ops/elem.rs", "add"),
                           ("ops/elem.rs", "scale"), ("ops/elem.rs", "mmv"), ("ops/elem.rs", "softmax_rows"),
                           ("ops/elem.rs", "swiglu"), ("ops/exl3.rs", "exl3_share"), ("ops/kda.rs", "gdn_gate"),
                           ("ops/moe.rs", "softmax_router"), ("ops/moe.rs", "moe_combine_gated"),
                           ("ops/ngram.rs", "gated"), ("ops/ngram.rs", "convolved"),
                           ("ops/norm.rs", "rms_norm_node"), ("ops/norm.rs", "l2_norm_node"),
                           ("ops/norm.rs", "layer_norm"), ("ops/norm.rs", "rms_norm_pair"),
                           ("ops/residual.rs", "spread"), ("ops/residual.rs", "gated_residual_write"),
                           ("ops/residual.rs", "mixed"), ("ops/residual.rs", "mixed"),
                           ("ops/residual.rs", "mixed_blas"), ("ops/residual.rs", "mixed_blas"),
                           ("ops/residual.rs", "mixed_blas"), ("ops/residual.rs", "mixed_blas"),
                           ("ops/residual.rs", "mixed_blas"), ("ops/residual.rs", "mixed_blas"),
                           ("ops/sparse.rs", "rms_norm_rope"), ("ops/sparse.rs", "chosen_cells")],
                   "an unsafe block in ops/");
        // the reason above each: the comment lines that end where the block's line begins
        for (f, text) in crate_sources().iter().filter(|(f, _)| f.starts_with("ops/")) {
            let code = text.split("\n#[cfg(test)]\nmod ").next().unwrap_or_default();
            let lines: Vec<&str> = code.lines().map(str::trim).collect();
            for (i, _) in lines.iter().enumerate().filter(|(_, l)| !l.starts_with("//") && l.contains("unsafe {")) {
                let above = lines[..i].iter().rev().take_while(|l| l.starts_with("// "));
                assert!(above.into_iter().any(|l| l.starts_with("// SAFETY: ")), "{f}:{}: no reason", i + 1);
            }
        }
        assert_eq!(named, [("lk.rs", "use super::ops::{self, LidParams, Lower};"),
                           ("lk.rs", "($f:ident) => { (ops::$f as Lower, stringify!($f)) };"),
                           ("plan.rs", "Ok(Import { from: self.id, key: ExtKey::import(self.id, t), d: self.ctx.d(t), \
                                        offs, name })"),
                           ("rec.rs", "use super::ops::copy;"), ("rec.rs", "pub struct Import {"),
                           ("rec.rs", "let n = self.launch(lk, ty, ne, src, out, dst, name)?;")],
                   "who names the builders' modules, records a launch and makes an Import");
    }

    /// No code outside the crate makes a persistent tensor's handle but from its owner, or by `unsafe`. Held as text,
    /// as `launches_come_from_the_builders` is: an Ext's two fields are rec.rs's, and an ExtKey's number is the
    /// crate's; `Ext::held` is called in mem.rs alone, by `Packed::ext`, which bounds the entry, and by the unsafe
    /// `Ext::foreign`; a Packed is made there alone, from the allocation funnel, from host memory in the tests, or by
    /// the unsafe `fake`; no copy takes a stream from its caller; and no other public function gives an Ext out, nor
    /// a public field, nor a trait's associated type, so that an owner that keeps its own to itself (`Exl3Counters`)
    /// is the only one to write there. Not seen here: an Ext in another type that a function gives.
    #[test]
    fn handles_come_from_their_owners() {
        let code = |name: &str| {
            let text = SOURCES.iter().find(|&&(f, _)| f == name).map_or("", |&(_, t)| t);
            non_test(text).unwrap_or_else(|e| panic!("{name}: {e}"))
        };
        let (mem, rec) = (code("mem.rs"), code("rec.rs"));
        let made = "    pub(super) fn held(seen: Seen, keep: Keep) -> Ext { Ext { seen, keep } }\n";
        for (text, private) in [(&rec, "pub struct Ext {\n    seen: Seen,\n    keep: Keep,\n}\n"), (&rec, made),
                                (&rec, "pub struct ExtKey(pub(super) usize);\n"),
                                (&mem, "pub struct Packed(Rc<Owner>);\n"),
                                (&mem, "pub(super) struct OwnedStream(*mut c_void);\n"),
                                (&mem, "    pub unsafe fn foreign(be: &Backend, "),
                                (&mem, "    pub unsafe fn fake(at: "),
                                (&mem, "    pub(super) fn new(entries: "), (&mem, "    fn made(entries: ")] {
            assert_eq!(text.matches(private).count(), 1, "{private}");
        }
        let calls = |probe: &str| crate_sources().iter().flat_map(|(f, text)| {
            let code = non_test(text).unwrap_or_else(|e| panic!("{f}: {e}"));
            code.lines().filter(|l| l.contains(probe)).map(|l| format!("{f}: {}", l.trim())).collect::<Vec<_>>()
        }).collect::<Vec<_>>();
        assert_eq!(calls("Ext::held("), ["mem.rs: Ext::held(seen, Keep::Owner(Rc::clone(&self.0)))",
                                         "mem.rs: Ext::held(Seen { key, d, at, name: Name::new(name) }, \
                                          Keep::Caller(be.queue()))"], "who makes an Ext");
        assert_eq!(calls("Packed(Rc::new("), ["mem.rs: Packed(Rc::new(Owner { entry, bytes: Bytes::At(at), name: \
                                               Name::new(\"fake\"), stream: None }))",
                                              "mem.rs: Ok(Packed(Rc::new(Owner { entry, bytes, name: Name::new(what), \
                                               stream })))"], "who makes a Packed");
        assert_eq!(calls("Packed::new("), ["backend.rs: Some(stream) => Packed::new(entries, what, tabled, stream),"]);
        let mut given = Vec::new();
        for (f, text) in crate_sources() {
            // blaslt.rs's own `Ext` is another type, hipBLASLt's extension
            if f == "blaslt.rs" { continue; }
            let code = non_test(&text).unwrap_or_else(|e| panic!("{f}: {e}"));
            let code: String = code.lines().filter(|l| !l.trim_start().starts_with("//")).map(|l| format!("{l}\n"))
                .collect();
            for (at, _) in code.match_indices("pub ") {
                // a fn's head, to the `{` of its body, over as many lines as it has
                let item = code[at..].split('{').next().unwrap_or_default();
                let head = item.split_whitespace().collect::<Vec<_>>().join(" ");
                let Some((name, _)) = head.split_once('(').filter(|(name, _)| name.contains("fn ")) else { continue };
                if name.contains([';', '=', '}']) { continue; }
                if head.split_once("-> ").is_some_and(|(_, to)| words(to, "Ext").next().is_some()) {
                    given.push(format!("{f}: {name}"));
                }
            }
            let held = |l: &&str| {
                let l = l.trim_start();
                let field = l.starts_with("pub ") && !l.contains("fn ") && !l.starts_with("pub struct Ext ");
                (field || l.starts_with("type ")) && words(l, "Ext").next().is_some()
            };
            given.extend(code.lines().filter(held).map(|l| format!("{f}: {}", l.trim())));
        }
        assert_eq!(given, ["mem.rs: pub fn ext", "mem.rs: pub fn exts<const N: usize>", "mem.rs: pub unsafe fn foreign",
                           "ops/counters.rs: pub struct Exl3Counters(Ext);", "rec.rs: pub fn named"], "who gives one");
        for copy in ["h2d", "d2h", "fill", "d2d"] {
            let head = mem.lines().find(|l| l.starts_with(&format!("pub fn {copy}("))).expect("a copy");
            assert!(head.contains("&Ext") && !head.contains("Stream"), "{head}");
        }
    }

    /// The word env_ban looks for, spelled so that this file, which it reads whole, does not hold it
    const ENV: &str = concat!("en", "v");

    /// Whether `line` names the environment: a word ending in `env` that is no macro -- std's module however it is
    /// imported or renamed, libc's `getenv`, `setenv`, `unsetenv` and `putenv` -- but not the build's `env!`
    fn names_environment(line: &str) -> bool {
        let ident = |c: char| c.is_alphanumeric() || c == '_';
        let mut rest = line;
        while let Some(i) = rest.find(ident) {
            let word = &rest[i..];
            let (word, after) = word.split_at(word.find(|c: char| !ident(c)).unwrap_or(word.len()));
            if word.ends_with(ENV) && !after.starts_with('!') { return true; }
            rest = after;
        }
        false
    }

    /// The crate's sources, every module this file declares but the instruments, and every module ops.rs declares, read
    /// whole, their tests too, name no environment, to read it or to write it: what the crate needs from it, its caller
    /// reads and hands over. So the children that plan.rs's tests run get their switches as values, their test binary
    /// is read from /proc, and their corpus's directory is made by a function of corpus.rs's tests; and this file's
    /// tests spell the probes so that it does not hold them. The instruments' code names none either, a dump's
    /// directory handed to its `open`; their tests name it for their temporary directories alone (`use std::env;`,
    /// `env::temp_dir()`).
    #[test]
    fn env_ban() {
        let spell = |l: &str| l.replace("ENV", ENV);
        for l in ["std::ENV::var(k)", "use std::ENV::{self, var};", "use std::ENV as e;", "use std::{ENV, fs};",
                  "let v = libc::getENV(k);", "libc::unsetENV(k);", "cmd.ENV(k, v);"] {
            assert!(names_environment(&spell(l)), "{l}");
        }
        for l in ["include_bytes!(ENV!(\"X\"))", "option_ENV!(\"X\")", "let ENVironment = ENVelope;"] {
            assert!(!names_environment(&spell(l)), "{l}");
        }
        // every module this file declares is read but the instruments, and every module ops.rs declares, in its order
        let mods: Vec<String> = SOURCES[0].1.lines()
            .filter_map(|l| l.strip_prefix("pub mod ").or_else(|| l.strip_prefix("mod ")))
            .filter_map(|m| m.strip_suffix(';')).filter(|m| !["capture", "corpus", "registry"].contains(m))
            .map(|m| format!("{m}.rs")).collect();
        assert_eq!(mods, SOURCES[1..].iter().map(|&(f, _)| f).filter(|f| !f.contains('/')).collect::<Vec<_>>());
        let ops = SOURCES.iter().find(|&&(f, _)| f == "ops.rs").map_or("", |&(_, t)| t);
        let children: Vec<String> = ops.lines().filter_map(|l| l.strip_prefix("pub mod ")?.strip_suffix(';'))
            .map(|m| format!("ops/{m}.rs")).collect();
        assert_eq!(children, SOURCES.iter().map(|&(f, _)| f).filter(|f| f.starts_with("ops/")).collect::<Vec<_>>());
        let mut found = Vec::new();
        for (f, text) in SOURCES {
            let code = text.lines().filter(|l| !l.trim_start().starts_with("//"));
            found.extend(code.filter(|l| names_environment(l)).map(|l| (f, l.trim())));
        }
        assert!(found.is_empty(), "the environment read or written: {found:#?}");
        let whole = concat!(include_str!("capture.rs"), include_str!("corpus.rs"), include_str!("registry.rs"));
        let instruments = non_test(whole).expect("the instruments' code");
        for item in ["pub fn open(dir: PathBuf) -> Result<(), String> {",
                     "pub fn open(dir: PathBuf, full: bool) -> Result<(), String> {", "pub fn set_on(on: bool) {"] {
            assert!(instruments.contains(item), "the instruments' code read, each file: {item}");
        }
        let read: Vec<&str> = instruments.lines().filter(|l| names_environment(l)).map(str::trim).collect();
        assert!(read.is_empty(), "the instruments' code names the environment: {read:#?}");
        let (import, temp) = (format!("use std::{ENV};"), format!("{ENV}::temp_dir()"));
        let tests: Vec<&str> = code(whole).map(str::trim)
            .filter(|l| *l != import && names_environment(&l.replace(&temp, ""))).collect();
        assert!(tests.is_empty(), "the instruments' tests name the environment, not a temporary directory: {tests:#?}");
    }

    /// The tests' counting allocator: the system's, counting what a thread marked by `engine_thread` asks for, its
    /// blocks of 64 KiB or more apart (plan.rs's tests read the counts)
    struct Counting;

    #[global_allocator]
    static COUNTING: Counting = Counting;

    thread_local! {
        // const-initialized and without Drop: readable from the allocator without allocating
        static ON: Cell<bool> = const { Cell::new(false) };
        static TALLY: Cell<u64> = const { Cell::new(0) };
        static MID_TALLY: Cell<u64> = const { Cell::new(0) };
    }

    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 { note(l.size()); System.alloc(l) }
        unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 { note(l.size()); System.alloc_zeroed(l) }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) { System.dealloc(p, l) }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
            if n > l.size() { note(n); }
            System.realloc(p, l, n)
        }
    }

    fn note(bytes: usize) {
        if ON.try_with(|e| e.get()).unwrap_or(false) {
            if bytes >= 64 << 10 { let _ = MID_TALLY.try_with(|t| t.set(t.get() + 1)); }
            let _ = TALLY.try_with(|t| t.set(t.get() + 1));
        }
    }

    /// Mark the calling thread as the engine's (its host allocations are counted).
    pub(crate) fn engine_thread() { let _ = ON.try_with(|e| e.set(true)); }

    /// The calling thread's allocation count, for counting what a region of code allocates.
    pub(crate) fn tally() -> u64 { TALLY.try_with(|t| t.get()).unwrap_or(0) }

    /// ... of its allocations of 64 KiB or more.
    pub(crate) fn mid_tally() -> u64 { MID_TALLY.try_with(|t| t.get()).unwrap_or(0) }
}
