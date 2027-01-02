//! Launches kernels one at a time and holds their results to the CPU: the EXL3 kernels to a model of them, which
//! decodes with `inspiral-exl3`, and those of Gated DeltaNet, of the gated residual, of the n-gram embedding, of the
//! sparse attention and of the mixture of experts to their formulas and to `inspiral-qwen4`. The product that decodes
//! an expert once for two slots is held to the one that decodes it for each. The sparse attention of GLM's DSA layers
//! that splits a token's cells is held to its formula, and a token alone to the same token among others.
//!
//! ```text
//! inspiral-kernel-check CODE_OBJECT [--hip LIBRARY] [--pack FILE LAYER...]
//! ```
//!
//! `FILE` is a safetensors file or an index of shards. Without `--pack` the layers are random bits. The program needs a
//! gfx1151 GPU and the HIP runtime, by default `libamdhip64.so.7`. The exit status is 1 if a result is wrong.

mod cases;
mod delta_net;
mod experts;
mod gated_residual;
mod hip;
mod model;
mod ngram;
mod shared_experts;
mod sparse_attention;
mod split_attention;

use std::error::Error;
use std::fmt::{self, Display, Formatter};
use std::process::ExitCode;
use std::time::Instant;
use std::{env, fs};

use half::f16;
use inspiral_kernel_abi::k::{exl3_fold, exl3_fold8, exl3_linear, exl3_linear8};
use inspiral_kernel_abi::{F16, In, InOut, Kernel, KernelId, Out, exl3_fold as fold, exl3_linear as linear};
use inspiral_loader::Checkpoint;

use crate::cases::{Layer, distance, largest};
use crate::hip::{Buffer, Device, HipError, Launch};

/// The most that a row of `exl3_linear_r*` may differ from the model, relative to its length. The kernel adds up to
/// a few hundred products in f32, each with an error of at most 6e-8 of the sum.
const TOLERANCE: f64 = 1e-5;

/// The most that one value may differ from the model, relative to the root mean square of its row.
const TOLERANCE_OF_ONE: f64 = 5e-5;

/// The LDS of a block on gfx1151, in bytes.
const LDS: u32 = 1 << 16;

/// Values before and after each buffer that a kernel writes, which it must not touch.
const GUARD: usize = 256;
const MARK: u32 = 0x7fc0_dead;

/// The result of one check: what it is, whether it is right, and what was measured.
type Outcome = (String, bool, String);

fn main() -> ExitCode {
    match run(env::args().skip(1).collect()) {
        Ok(0) => ExitCode::SUCCESS,
        Ok(wrong) => {
            println!("{wrong} WRONG");
            ExitCode::FAILURE
        }
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn run(arguments: Vec<String>) -> Result<usize, Box<dyn Error>> {
    let mut arguments = arguments.into_iter();
    let object = arguments.next().ok_or("the first argument is the code object")?;
    let mut library = "libamdhip64.so.7".to_owned();
    let mut layers = Vec::new();
    while let Some(option) = arguments.next() {
        let value = arguments.next().ok_or_else(|| format!("`{option}` needs a value"))?;
        match option.as_str() {
            "--hip" => library = value,
            "--pack" => {
                let pack = Checkpoint::open(value)?;
                if arguments.len() == 0 {
                    return Err("`--pack FILE` needs the names of layers after it".into());
                }
                for name in arguments.by_ref() {
                    layers.push(Layer::read(&pack, &name)?);
                }
            }
            _ => return Err(format!("`{option}` is not an option").into()),
        }
    }
    if layers.is_empty() {
        for k in cases::RATES {
            for (inputs, outputs) in [(128, 128), (1152, 384), (512, 2048), (2048, 640), (4096, 2048)] {
                layers.push(Layer::random(inputs, outputs, k));
            }
        }
    }

    let start = Instant::now();
    let device = Device::open(&library, fs::read(object)?)?;
    println!("{}, opened in {:.1} s", device.name()?, start.elapsed().as_secs_f64());
    let mut wrong = 0;
    let mut report = |what: String, right: bool, detail: String| {
        println!("{} {what}: {detail}", if right { "ok   " } else { "WRONG" });
        wrong += usize::from(!right);
    };
    for layer in &layers {
        let Some((folds, linears)) = kernels(layer.k) else {
            return Err(format!("no kernel has {} bits, the rate of {}", layer.k, layer.name).into());
        };
        let name = format!("{}, {} bits", layer.name, layer.k);
        let expected = model::fold(&layer.linear(), &layer.suh, &layer.svh);
        for (id, transposed) in folds.into_iter().zip([false, true]) {
            let different = check_fold(&device, id, layer, &expected, transposed)?;
            report(
                format!("{id:?}, {name}"),
                different.is_empty(),
                format!(
                    "{} of {} weights differ{}",
                    different.len(),
                    expected.len(),
                    different.iter().take(4).map(Difference::to_string).collect::<String>()
                ),
            );
        }
        let x = layer.activations(8);
        let expected = model::linear(&layer.linear(), &layer.suh, &layer.svh, &x);
        for (id, chunk) in linears.into_iter().zip(1..) {
            let (launches, worst, one) = check_linear(&device, id, chunk, layer, &x, &expected)?;
            report(
                format!("{id:?}, {name}"),
                worst <= TOLERANCE && one <= TOLERANCE_OF_ONE,
                format!("a row off by {worst:.1e} at most, one value by {one:.1e}, in {launches} launches"),
            );
        }
    }

    // A check that cannot fail shows nothing: a layer of 8 bits through a kernel that has at most 5 must be wrong.
    let layer = Layer::random(512, 512, 8);
    let x = layer.activations(8);
    let expected = model::linear(&layer.linear(), &layer.suh, &layer.svh, &x);
    let (_, worst, _) = check_linear(&device, KernelId::exl3_linear_r1, 1, &layer, &x, &expected)?;
    report(
        "control: 8 bits through exl3_linear_r1 must be off".to_owned(),
        worst > 0.1,
        format!("off by {worst:.1e}"),
    );
    for (what, right, detail) in delta_net::check(&device)?
        .into_iter()
        .chain(gated_residual::check(&device)?)
        .chain(ngram::check(&device)?)
        .chain(sparse_attention::check(&device)?)
        .chain(experts::check(&device)?)
        .chain(shared_experts::check(&device)?)
        .chain(split_attention::check(&device)?)
    {
        report(what, right, detail);
    }
    println!("{:.1} s", start.elapsed().as_secs_f64());
    Ok(wrong)
}

/// The kernels for the rate `k`: the fold and its transpose, and the products by the rows that they take at once.
fn kernels(k: u32) -> Option<([KernelId; 2], [KernelId; 4])> {
    match k {
        2..=5 => Some((
            [KernelId::exl3_fold2, KernelId::exl3_fold2t],
            [
                KernelId::exl3_linear_r1,
                KernelId::exl3_linear_r2,
                KernelId::exl3_linear_r3,
                KernelId::exl3_linear_r4,
            ],
        )),
        8 => Some((
            [KernelId::exl3_fold8, KernelId::exl3_fold8t],
            [
                KernelId::exl3_linear8_r1,
                KernelId::exl3_linear8_r2,
                KernelId::exl3_linear8_r3,
                KernelId::exl3_linear8_r4,
            ],
        )),
        _ => None,
    }
}

/// A buffer that a kernel writes, between two runs of marks.
struct Guarded<'a, T> {
    buffer: Buffer<'a, T>,
    mark: T,
}

impl<'a, T: Copy + Default + PartialEq> Guarded<'a, T> {
    fn new(device: &'a Device, values: &[T], mark: T) -> Result<Self, HipError> {
        let guard: &[T] = &[mark; GUARD];
        let buffer = device.buffer(&[guard, values, guard].concat())?;
        Ok(Self { buffer, mark })
    }

    /// The address of the first value after the first marks.
    fn as_ptr(&self) -> *mut T {
        self.buffer.as_ptr().wrapping_add(GUARD)
    }

    /// The values without the marks, or an error if the kernel `id` wrote over a mark.
    fn read(&self, id: KernelId) -> Result<Vec<T>, Box<dyn Error>> {
        let values = self.buffer.read()?;
        let (before, rest) = values.split_at(GUARD);
        let (values, after) = rest.split_at(rest.len() - GUARD);
        if before.iter().chain(after).any(|&value| value != self.mark) {
            return Err(format!("{id:?} wrote outside one of its buffers").into());
        }
        Ok(values.to_vec())
    }
}

/// A buffer for `len` floats, all marked: a value that no thread writes is a NaN.
fn floats(device: &Device, len: usize) -> Result<Guarded<'_, u32>, HipError> {
    Guarded::new(device, &vec![MARK; len], MARK)
}

/// The floats of a buffer after the kernel `id` wrote it.
fn read(buffer: &Guarded<'_, u32>, id: KernelId) -> Result<Vec<f32>, Box<dyn Error>> {
    Ok(buffer.read(id)?.into_iter().map(f32::from_bits).collect())
}

/// A weight that is not the model's.
struct Difference {
    output: usize,
    input: usize,
    found: f16,
    expected: f16,
}

impl Display for Difference {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let Self {
            output,
            input,
            found,
            expected,
        } = self;
        write!(f, " [{output}, {input}] {found:?} not {expected:?}")
    }
}

/// The weights that differ from `expected`, which is `[outputs][inputs]`.
fn check_fold(
    device: &Device,
    id: KernelId,
    layer: &Layer,
    expected: &[u16],
    transposed: bool,
) -> Result<Vec<Difference>, Box<dyn Error>> {
    let (inputs, outputs) = (layer.suh.len(), layer.svh.len());
    let (kts, nts) = (u32::try_from(inputs / 16)?, u32::try_from(outputs / 16)?);
    let (trellis, suh, svh) = (
        device.buffer(&layer.trellis)?,
        device.buffer(&layer.suh)?,
        device.buffer(&layer.svh)?,
    );
    let weight = Guarded::new(device, &vec![MARK as u16; expected.len()], MARK as u16)?;
    let args = exl3_fold::Args {
        trellis: In(trellis.as_ptr()),
        suh: In(suh.as_ptr()),
        svh: In(svh.as_ptr()),
        w: Out(weight.as_ptr().cast::<F16>()),
        kts,
        nts,
        k: layer.k,
    };
    let launch = Launch {
        blocks: if transposed {
            [nts / 8, kts / 8, 1]
        } else {
            [kts / 8, nts / 8, 1]
        },
        threads: fold::BLOCK,
        lds: fold::LDS_BYTES,
    };
    // SAFETY: the buffers have the sizes that `kts`, `nts` and `k` give.
    if exl3_fold8::K::IDS.contains(&id) {
        let exl3_fold::Args {
            trellis, suh, svh, w, ..
        } = args;
        let args = exl3_fold8::Args {
            trellis,
            suh,
            svh,
            w,
            kts,
            nts,
        };
        unsafe { device.run::<exl3_fold8::K>(id, &args, launch) }?;
    } else {
        unsafe { device.run::<exl3_fold::K>(id, &args, launch) }?;
    }
    let found = weight.read(id)?;
    Ok(expected
        .iter()
        .enumerate()
        .map(|(place, &expected)| {
            let (output, input) = (place / inputs, place % inputs);
            let found = found[if transposed { input * outputs + output } else { place }];
            Difference {
                output,
                input,
                found: f16::from_bits(found),
                expected: f16::from_bits(expected),
            }
        })
        // By their bits: a NaN is different, and so is a zero of the other sign.
        .filter(|weight| weight.found.to_bits() != weight.expected.to_bits())
        .collect())
}

/// Launches a product for 1 to 8 rows and with each split that the layer and the LDS permit. Gives the number of
/// launches, the largest distance of a row from `expected`, and the largest difference of one value.
fn check_linear(
    device: &Device,
    id: KernelId,
    chunk: u32,
    layer: &Layer,
    x: &[f32],
    expected: &[f64],
) -> Result<(usize, f64, f64), Box<dyn Error>> {
    let (inputs, outputs) = (layer.suh.len(), layer.svh.len());
    let (kts, nts) = (u32::try_from(inputs / 16)?, u32::try_from(outputs / 16)?);
    let (trellis, suh, svh, x) = (
        device.buffer(&layer.trellis)?,
        device.buffer(&layer.suh)?,
        device.buffer(&layer.svh)?,
        device.buffer(x)?,
    );
    let (mut launches, mut worst, mut one) = (0, 0.0_f64, 0.0_f64);
    let splits = (1..=kts / 8).filter(|split| (kts / 8).is_multiple_of(*split));
    for split in splits.filter(|split| linear::lds_bytes(kts / split, chunk) <= LDS) {
        for rows in 1..=8_u32 {
            let groups = nts.div_ceil(linear::COLS) * rows.div_ceil(chunk);
            // The bits of f32. The mark is a NaN, so a sum that takes a value which no thread wrote is a NaN too.
            let part = vec![MARK; (groups * split * chunk * linear::COLS * 16) as usize];
            let part = Guarded::new(device, &part, MARK)?;
            let counters = Guarded::new(device, &vec![0; groups as usize], MARK)?;
            let y = Guarded::new(device, &vec![MARK; rows as usize * outputs], MARK)?;
            let args = exl3_linear::Args {
                x: In(x.as_ptr()),
                trellis: In(trellis.as_ptr()),
                suh: In(suh.as_ptr()),
                svh: In(svh.as_ptr()),
                y: Out(y.as_ptr().cast()),
                part: InOut(part.as_ptr().cast()),
                counters: InOut(counters.as_ptr()),
                kts,
                nts,
                k: layer.k,
                rows,
            };
            let launch = Launch {
                blocks: [groups, split, 1],
                threads: linear::BLOCK,
                lds: linear::lds_bytes(kts / split, chunk),
            };
            // SAFETY: the buffers have the sizes that the kernel's description gives for `kts`, `nts`, `k`, `rows`
            // and the split.
            if exl3_linear8::K::IDS.contains(&id) {
                let exl3_linear::Args {
                    x,
                    trellis,
                    suh,
                    svh,
                    y,
                    part,
                    counters,
                    ..
                } = args;
                let args = exl3_linear8::Args {
                    x,
                    trellis,
                    suh,
                    svh,
                    y,
                    part,
                    counters,
                    kts,
                    nts,
                    rows,
                };
                unsafe { device.run::<exl3_linear8::K>(id, &args, launch) }?;
            } else {
                unsafe { device.run::<exl3_linear::K>(id, &args, launch) }?;
            }
            part.read(id)?;
            if counters.read(id)?.iter().any(|&count| count != 0) {
                return Err(format!("{id:?} did not reset its counters").into());
            }
            let found: Vec<f64> = y
                .read(id)?
                .into_iter()
                .map(|bits| f32::from_bits(bits).into())
                .collect();
            for (found, expected) in found.chunks_exact(outputs).zip(expected.chunks_exact(outputs)) {
                let distance = distance(found, expected);
                // `max` would drop a NaN.
                worst = if distance.is_nan() {
                    f64::INFINITY
                } else {
                    worst.max(distance)
                };
                one = one.max(largest(found, expected));
            }
            launches += 1;
        }
    }
    Ok((launches, worst, one))
}
