//! The runtime's build: inspiral's GPU kernels (`kernels-rs/gpu`), built with their pinned toolchain, checked
//! and handed to kernels.rs to embed with their argument table (capture.rs's `kernel_args.rs`), and hipBLASLt's
//! C++ extension (native/), handed to blaslt.rs.

use std::{collections::{HashMap, HashSet}, env, fs, path::PathBuf, process::Command};

use inspiral_kernel_abi::{for_each_kernel, k, Entry, Kernel, ABI_HASH, LAUNCH_BOUNDS, LEGACY};

fn main() {
    kernels();
    blaslt_ext();
}

/// hipBLASLt's C++ extension behind a C ABI (native/blaslt_ext.cpp), a shared object that src/blaslt.rs embeds and
/// loads from memory. Compiled with the system C++ compiler against the ROCm headers (INSPIRAL_ROCM_INCLUDE, else
/// /opt/rocm/include or /usr/include), not linked to hipBLASLt: src/blaslt.rs opens the library first, from the HIP
/// runtime's directory, and the object's symbols resolve to it.
fn blaslt_ext() {
    let root = env::var("CARGO_MANIFEST_DIR").unwrap();
    let src = format!("{root}/native/blaslt_ext.cpp");
    let out = format!("{}/libinspiral_lt.so", env::var("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed={src}");
    println!("cargo:rerun-if-env-changed=INSPIRAL_ROCM_INCLUDE");
    let include = env::var("INSPIRAL_ROCM_INCLUDE").ok().or_else(|| ["/opt/rocm/include", "/usr/include"].iter()
        .find(|d| std::path::Path::new(&format!("{d}/hipblaslt/hipblaslt-ext.hpp")).exists()).map(|d| d.to_string()))
        .expect("hipblaslt/hipblaslt-ext.hpp: set INSPIRAL_ROCM_INCLUDE to the ROCm include directory");
    let st = Command::new("c++").args(["-shared", "-fPIC", "-O2", "-std=c++17", "-D__HIP_PLATFORM_AMD__"])
        .arg(format!("-I{include}")).arg(&src).arg("-o").arg(&out).status().expect("spawning c++");
    assert!(st.success(), "native/blaslt_ext.cpp did not build");
    println!("cargo:rustc-env=INSPIRAL_LT_EXT={out}");
    // src/shared.rs's tests build a false extension against the same headers, from another directory
    let include = std::path::absolute(&include).expect("the ROCm include directory");
    println!("cargo:rustc-env=INSPIRAL_LT_INCLUDE={}", include.display());
}

/// inspiral's GPU kernels (`kernels-rs/gpu`). Built with the
/// nightly pinned in that crate's rust-toolchain.toml: cargo hands a build script its own toolchain
/// in RUSTUP_TOOLCHAIN, RUSTC and friends, which would override the pin, so they are removed and
/// rustup reads the file. The code object is then held to the rules a kernel here keeps — no
/// static LDS (the abi crate holds its size), no scratch, no spills, and HIP's floating-point mode
/// — with that toolchain's own LLVM tools, and handed to kernels.rs to embed.
fn kernels() {
    let root = env::var("CARGO_MANIFEST_DIR").unwrap();
    let gpu = format!("{root}/../../kernels-rs/gpu");
    let target = format!("{}/kernels", env::var("OUT_DIR").unwrap());
    let pinned = |program: &str| {
        let mut c = Command::new(program);
        c.current_dir(&gpu);
        for v in ["RUSTUP_TOOLCHAIN", "RUSTC", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "RUSTFLAGS",
                  "CARGO_ENCODED_RUSTFLAGS", "CARGO_TARGET_DIR", "CARGO_BUILD_TARGET", "CARGO_MAKEFLAGS", "CARGO"] {
            c.env_remove(v);
        }
        c
    };
    // INSPIRAL_KERNELS_CFG builds a variant, e.g. `sa_nofma` or `sa_unfuse="2"`: the negative controls that the
    // per-operation tests must catch. Appended to the crate's own rustflags (cargo joins config arrays).
    let variant = env::var("INSPIRAL_KERNELS_CFG").unwrap_or_default();
    println!("cargo:rerun-if-env-changed=INSPIRAL_KERNELS_CFG");
    // with launch bounds (abi::LAUNCH_BOUNDS), rustc keeps its final module (the one its codegen takes) in `temps`;
    // INSPIRAL_KERNELS_BOUNDS=0 builds without them, through rustc's own codegen (the A/B)
    println!("cargo:rerun-if-env-changed=INSPIRAL_KERNELS_BOUNDS");
    let bounds: &[(&str, u32)] = if env::var("INSPIRAL_KERNELS_BOUNDS").is_ok_and(|v| v == "0") { &[] } else { LAUNCH_BOUNDS };
    let temps = format!("{target}/temps");
    let mut build = pinned("cargo");
    build.args([if bounds.is_empty() { "build" } else { "rustc" }, "--release", "--target-dir", &target]);
    if !variant.is_empty() {
        build.args(["--config", &format!("target.amdgcn-amd-amdhsa.rustflags=[\"--cfg\", '{variant}']")]);
    }
    if !bounds.is_empty() {
        fs::create_dir_all(&temps).expect("the kernels' temps dir");
        build.args(["--", "-C", "save-temps", &format!("-Ztemps-dir={temps}")]);
    }
    let st = build.status().expect("spawning cargo for kernels-rs/gpu");
    assert!(st.success(), "kernels-rs/gpu did not build (its toolchain: kernels-rs/gpu/rust-toolchain.toml)");

    let out = |c: &mut Command| String::from_utf8_lossy(&c.output().expect("spawning a tool").stdout).into_owned();
    let rustc = out(pinned("rustc").arg("-vV"));
    let host = rustc.lines().find_map(|l| l.strip_prefix("host: ")).expect("rustc -vV host").to_string();
    let sysroot = out(pinned("rustc").args(["--print", "sysroot"])).trim().to_string();
    let tools = format!("{sysroot}/lib/rustlib/{host}/bin");
    let elf = if bounds.is_empty() {
        format!("{target}/amdgcn-amd-amdhsa/release/inspiral_kernels.elf")
    } else {
        bounded(&tools, &temps, &target, bounds)
    };

    let notes = out(Command::new(format!("{tools}/llvm-readobj")).args(["--notes", "--elf-output-style=GNU", &elf]));
    let metas = kernel_meta(&notes);
    let mut facts = Vec::new();
    for k in &metas {
        let get = |key: &str| k.get(key).unwrap_or("?");
        let name = get(".name");
        for (key, want) in [(".group_segment_fixed_size", "0"), (".private_segment_fixed_size", "0"),
                            (".vgpr_spill_count", "0"), (".sgpr_spill_count", "0"), (".uses_dynamic_stack", "false"),
                            (".wavefront_size", "32")] {
            assert_eq!(get(key), want, "kernel {name}: {key} is {}, must be {want} ({elf})", get(key));
        }
        let kd = out(Command::new(format!("{tools}/llvm-objdump"))
            .args(["-D", "--mcpu=gfx1151", &format!("--disassemble-symbols={}", get(".symbol")), &elf]));
        for (key, want) in [("float_round_mode_32", "0"), ("float_round_mode_16_64", "0"),
                            ("float_denorm_mode_32", "3"), ("float_denorm_mode_16_64", "3"), ("ieee_mode", "1"),
                            ("dx10_clamp", "1"), ("workgroup_processor_mode", "1")] {
            let got = kd.lines().find_map(|l| l.trim().strip_prefix(&format!(".amdhsa_{key} "))).unwrap_or("?").trim();
            assert_eq!(got, want, "kernel {name}: {key} is {got}, HIP's is {want} ({elf})");
        }
        facts.push(format!("{name}: VGPR {} SGPR {} LDS 0 scratch 0 max block {}",
                           get(".vgpr_count"), get(".sgpr_count"), get(".max_flat_workgroup_size")));
    }
    assert!(!facts.is_empty(), "no kernels in {elf}");
    // each kernel's arguments, by which the launch capture (src/capture.rs) reads a launch's argument bytes
    let args = format!("{}/kernel_args.rs", env::var("OUT_DIR").unwrap());
    fs::write(&args, kernel_args(&metas, &elf)).expect("writing the kernels' argument table");
    // and the same arguments against the kernel list, whose ABI then heads the facts
    check_list(&metas, &elf);
    facts.insert(0, format!("ABI_HASH {ABI_HASH:#018x}"));

    let sha = out(Command::new("sha256sum").arg(&elf)).split_whitespace().next().unwrap_or("?").to_string();
    println!("cargo:rustc-env=INSPIRAL_KERNELS_ELF={elf}");
    println!("cargo:rustc-env=INSPIRAL_KERNELS_SHA256={sha}");
    println!("cargo:rustc-env=INSPIRAL_KERNELS_RUSTC={}", rustc.lines().next().unwrap_or("?"));
    println!("cargo:rustc-env=INSPIRAL_KERNELS_FACTS={}", facts.join("; "));
    println!("cargo:rustc-env=INSPIRAL_KERNELS_VARIANT={}", if variant.is_empty() { "production" } else { &variant });
    for p in ["src", "Cargo.toml", "rust-toolchain.toml", ".cargo/config.toml"] {
        println!("cargo:rerun-if-changed={gpu}/{p}");
    }
    println!("cargo:rerun-if-changed={root}/../../kernels-rs/abi");
}

/// The code object with launch bounds: rustc's final module (the newest `*cgu.0.rcgu.bc` in `temps`, what its own
/// codegen takes), `"amdgpu-flat-work-group-size"="1,<block>"` added to each kernel of `bounds`, then the
/// toolchain's llc and rust-lld as rustc runs them (-O3, function and data sections; the kernels and their descriptors
/// exported). The math is rustc's; llc's schedule differs from rustc's codegen in places (register choice, an add
/// moved), so the kernels outside the list are not byte for byte rustc's.
fn bounded(tools: &str, temps: &str, target: &str, bounds: &[(&str, u32)]) -> String {
    let bc = fs::read_dir(temps).expect("the kernels' temps dir").filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with("cgu.0.rcgu.bc"))
        .max_by_key(|e| e.metadata().and_then(|m| m.modified()).ok())
        .map(|e| e.path()).expect("rustc's final kernel module (-C save-temps)");
    let run = |c: &mut Command, what: &str| {
        let o = c.output().unwrap_or_else(|e| panic!("{what}: {e}"));
        assert!(o.status.success(), "{what}: {}", String::from_utf8_lossy(&o.stderr));
        String::from_utf8_lossy(&o.stdout).into_owned()
    };
    let ll = run(Command::new(format!("{tools}/llvm-dis")).arg(&bc).args(["-o", "-"]), "llvm-dis");
    let mut kernels = Vec::new();
    let mut patched = String::with_capacity(ll.len() + 1024);
    let mut seen = vec![0; bounds.len()];
    for line in ll.lines() {
        if let Some(rest) = line.strip_prefix("define amdgpu_kernel void @") {
            let name = rest.split('(').next().unwrap_or("").to_string();
            if let Some(i) = bounds.iter().position(|(k, _)| *k == name) {
                // function attributes go before the metadata attachments (` !guid !N`) and the body's ` {`
                let at = line.rfind(')').and_then(|p| line[p..].find(" !").map(|q| p + q))
                    .or_else(|| line.strip_suffix(" {").map(|b| b.len()))
                    .unwrap_or_else(|| panic!("kernel {name}: no place for the launch bound in {line}"));
                patched.push_str(&format!("{} \"amdgpu-flat-work-group-size\"=\"1,{}\"{}\n", &line[..at], bounds[i].1, &line[at..]));
                seen[i] += 1;
                kernels.push(name);
                continue;
            }
            kernels.push(name);
        }
        patched.push_str(line);
        patched.push('\n');
    }
    for (i, (k, _)) in bounds.iter().enumerate() {
        assert_eq!(seen[i], 1, "launch bound for kernel {k}: found {} times in {}", seen[i], bc.display());
    }
    let base = PathBuf::from(target).join("inspiral_kernels.bounded");
    let (ll_path, obj, list, elf) = (base.with_extension("ll"), base.with_extension("o"), base.with_extension("list"), base.with_extension("elf"));
    fs::write(&ll_path, patched).expect("writing the patched module");
    let exports: String = kernels.iter().map(|k| format!("  {k}; {k}.kd;\n")).collect();
    fs::write(&list, format!("{{ global:\n{exports}local: *; }};\n")).expect("writing the export list");
    run(Command::new(format!("{tools}/llc")).args(["-O3", "-function-sections", "-data-sections", "-mtriple=amdgcn-amd-amdhsa",
        "-mcpu=gfx1151", "-filetype=obj"]).arg(&ll_path).arg("-o").arg(&obj), "llc");
    run(Command::new(format!("{tools}/rust-lld")).args(["-flavor", "gnu"]).arg(format!("--version-script={}", list.display()))
        .args(["--no-undefined-version"]).arg(&obj)
        .args(["--eh-frame-hdr", "-z", "noexecstack", "--gc-sections", "-shared", "-O1", "--strip-debug", "-o"]).arg(&elf), "rust-lld");
    elf.to_string_lossy().into_owned()
}

/// One kernel of a code object's AMDGPU metadata: its kernel-level fields, and the fields of each of its explicit
/// arguments (`.args`), in order.
#[derive(Default)]
struct Meta {
    fields: Vec<(String, String)>,
    args: Vec<Vec<(String, String)>>,
}

impl Meta {
    fn get(&self, key: &str) -> Option<&str> { find(&self.fields, key) }
}

/// The value of `key` among `fields`.
fn find<'a>(fields: &'a [(String, String)], key: &str) -> Option<&'a str> {
    fields.iter().find(|(n, _)| n == key).map(|(_, v)| v.as_str())
}

/// Each kernel of a code object's AMDGPU metadata, as llvm-readobj prints it: `amdhsa.kernels` is a list whose
/// entries start "  - " and whose fields are indented four spaces; the `.args` list's entries start "      - " and
/// their further fields are indented eight. Any other nested list is skipped.
fn kernel_meta(notes: &str) -> Vec<Meta> {
    let mut ks: Vec<Meta> = Vec::new();
    let (mut inside, mut in_args) = (false, false);
    let field = |r: &str| r.split_once(':').map(|(k, v)| (k.trim().to_string(), v.trim().to_string()));
    for line in notes.lines() {
        if line.starts_with("amdhsa.kernels:") { inside = true; continue; }
        if !inside { continue; }
        if !line.starts_with(' ') { break; }
        let r = if let Some(r) = line.strip_prefix("  - ") {
            ks.push(Meta::default());
            r
        } else if let Some(r) = line.strip_prefix("      - ") {
            // an argument begins, with its first field
            if let (true, Some(k), Some(f)) = (in_args, ks.last_mut(), field(r)) { k.args.push(vec![f]); }
            continue;
        } else if let Some(r) = line.strip_prefix("        ") {
            let arg = ks.last_mut().and_then(|k| k.args.last_mut());
            if let (true, Some(a), Some(f)) = (in_args && !r.starts_with(' '), arg, field(r)) { a.push(f); }
            continue;
        } else if let Some(r) = line.strip_prefix("    ") {
            if r.starts_with(' ') || r.starts_with('-') { continue; }
            r
        } else {
            continue;
        };
        if let (Some((k, v)), Some(cur)) = (field(r), ks.last_mut()) {
            in_args = k == ".args";
            cur.fields.push((k, v));
        }
    }
    ks
}

/// The launch capture's table (src/capture.rs) as Rust: each kernel by name, its kernarg segment's
/// bytes, and each explicit argument's offset, size and whether it is a pointer, sorted by name. The arguments must
/// account for the segment exactly -- in order, none overlapping, the last ending where the segment ends -- and be
/// pointers (`global_buffer`, 8 bytes) or values (`by_value`): anything else (a hidden argument, a disagreement with
/// the segment) fails the build, since the capture would then read a launch's argument bytes wrongly.
fn kernel_args(metas: &[Meta], elf: &str) -> String {
    let mut rows = Vec::new();
    for k in metas {
        let name = k.get(".name").unwrap_or("?");
        let num = |fields: &[(String, String)], key: &str, what: &str| -> u32 {
            find(fields, key).and_then(|v| v.parse().ok())
                .unwrap_or_else(|| panic!("kernel {name}: {what} has no {key} ({elf})"))
        };
        let kernarg = num(&k.fields, ".kernarg_segment_size", "the kernel");
        let (mut end, mut args) = (0, Vec::new());
        for (i, a) in k.args.iter().enumerate() {
            let what = format!("argument {i}");
            let (at, size) = (num(a, ".offset", &what), num(a, ".size", &what));
            let ptr = match find(a, ".value_kind") {
                Some("global_buffer") => {
                    assert_eq!(size, 8, "kernel {name}: pointer argument {i} is {size} bytes ({elf})");
                    true
                }
                Some("by_value") => false,
                kind => panic!("kernel {name}: argument {i} is {kind:?}; the launch capture reads pointers and values \
                                only ({elf})"),
            };
            assert!(at >= end, "kernel {name}: argument {i} at {at} overlaps the one before, which ends at {end} \
                                ({elf})");
            end = at + size;
            args.push(format!("Arg {{ at: {at}, size: {size}, ptr: {ptr} }}"));
        }
        assert_eq!(end, kernarg, "kernel {name}: its arguments end at {end}, its kernarg segment is {kernarg} bytes \
                                  ({elf})");
        rows.push((name.to_string(), format!("    Kernel {{ name: {name:?}, kernarg: {kernarg}, args: &[{}] }},\n",
                                             args.join(", "))));
    }
    rows.sort();
    for w in rows.windows(2) { assert_ne!(w[0].0, w[1].0, "kernel {} twice in {elf}", w[0].0); }
    let body: String = rows.into_iter().map(|(_, row)| row).collect();
    format!("// Generated by build.rs from {elf}'s metadata: each kernel's explicit arguments (src/capture.rs).\n\
             &[\n{body}]\n")
}

// Each entry of the kernel list with its `Args`'s size and alignment, in list order (`check_list`).
macro_rules! listed {
    ($( $entry:ident [$($ids:tt)*] { $($fields:tt)* } )*) => {
        const LISTED: &[(Entry, usize, usize)] =
            &[$((<k::$entry::K as Kernel>::ENTRY, size_of::<k::$entry::Args>(), align_of::<k::$entry::Args>())),*];
    };
}
for_each_kernel!(listed);

/// The code object against the kernel list (kernels-rs/abi/src/list.rs). The host
/// launches a listed kernel with its entry's `Args` as the kernarg bytes, so its explicit arguments must be the entry's
/// fields: as many, each at the field's offset with its size, `global_buffer` where the field is a pointer and
/// `by_value` where it is a value; its kernarg segment must end where the last field ends, and `Args` must be that
/// rounded up to its alignment (`#[repr(C)]` pads it: to 8 with a pointer, to 4 with values only). `.args` has no
/// names, so fields and arguments pair by position. Every kernel in the code object is listed or on LEGACY (checked
/// by name only), and every name either holds is in it. Each mismatch is reported, naming the symbol and the field
/// with both sides, and fails the build. Runs after `kernel_args`, which holds the metadata's shape.
fn check_list(metas: &[Meta], elf: &str) {
    let object: HashMap<&str, &Meta> = metas.iter().map(|k| (k.get(".name").unwrap_or("?"), k)).collect();
    let (mut bad, mut listed) = (Vec::new(), HashSet::new());
    for (e, args, align) in LISTED {
        for id in e.ids {
            let sym = id.name().to_str().expect("a symbol's name is UTF-8");
            listed.insert(sym);
            let what = format!("kernel {sym} (entry {})", e.name);
            let Some(k) = object.get(sym) else {
                bad.push(format!("{what}: listed, not in the code object"));
                continue;
            };
            if k.args.len() != e.fields.len() {
                bad.push(format!("{what}: the list has {} fields, the code object {} arguments", e.fields.len(),
                                 k.args.len()));
            }
            for (i, (f, a)) in e.fields.iter().zip(&k.args).enumerate() {
                let kind = if f.kind.pointer() { "global_buffer" } else { "by_value" };
                let want = format!("offset {} size {} {kind}", f.offset, f.size);
                let get = |key: &str| find(a, key).unwrap_or("?");
                let got = format!("offset {} size {} {}", get(".offset"), get(".size"), get(".value_kind"));
                if got != want {
                    bad.push(format!("{what}, field {} (argument {i}): the list has {want}, the code object {got}",
                                     f.name));
                }
            }
            let kernarg: u32 = k.get(".kernarg_segment_size").and_then(|v| v.parse().ok()).unwrap_or_default();
            let end = e.fields.last().map_or(0, |f| u32::from(f.offset) + u32::from(f.size));
            if kernarg != end {
                bad.push(format!("{what}: the list's last field ends at {end}, the code object's kernarg segment is \
                                  {kernarg} bytes"));
            }
            let padded = (kernarg as usize).next_multiple_of(*align);
            if *args != padded {
                bad.push(format!("{what}: size_of::<Args>() is {args}, the code object's kernarg segment rounded up \
                                  to its alignment {align} is {padded}"));
            }
        }
    }
    let missing = LEGACY.iter().filter(|n| !object.contains_key(*n));
    bad.extend(missing.map(|n| format!("kernel {n}: on LEGACY, not in the code object")));
    let mut other: Vec<_> = object.keys().filter(|n| !listed.contains(*n) && !LEGACY.contains(n)).collect();
    other.sort();
    bad.extend(other.into_iter().map(|n| format!("kernel {n}: in the code object, neither listed nor on LEGACY")));
    assert!(bad.is_empty(), "the code object does not match the kernel list (kernels-rs/abi/src/list.rs; {elf}):\n  {}",
            bad.join("\n  "));
}
