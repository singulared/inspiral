//! Gated DeltaNet: the two kernels that only it has, each held to its formula, and a whole layer held to the CPU
//! reference (`inspiral-qwen4`).
//!
//! The layer's other kernels are those of KDA. The products with the layer's matrices are not part of this check: they
//! are computed here, on the CPU.

use std::error::Error;
use std::f32::consts::FRAC_1_SQRT_2;

use inspiral_kernel_abi::k::{
    gdn_gate, gdn_scan, kda_conv_f32, kda_conv_win, kda_keep_f32, kda_put, kda_scan, kda_win, l2_norm, rms_norm_gate,
};
use inspiral_kernel_abi::{self as abi, In, InOut, KdaEntry, KernelId, Out};
use inspiral_qwen4::gated_delta_net::{
    GatedDeltaNet, GatedDeltaNetConfig, GatedDeltaNetError, GatedDeltaNetWeights, OutputGate,
};
use ndarray::{Array1, Array2, ArrayView2, Axis, concatenate, s};

use crate::cases::{Random, distance};
use crate::hip::{Buffer, Device, HipError, Launch};
use crate::{Guarded, MARK};

/// The most that a value of `l2_norm_add_eps` may differ from the formula, relative to it. The sum of the squares has
/// ten roundings of 6e-8, of which the root leaves half; the device's reciprocal root is exact to 1.2e-7, and the
/// product has one rounding.
const NORM_TOLERANCE: f64 = 5e-7;

/// The same for a value of `gdn_gate`: about 5e-7 for the exponential (3e-7 with its reduction), a quotient and the
/// series, twice as much to be safe.
const GATE_TOLERANCE: f64 = 1e-6;

/// Below this a value has few bits left, or is 0 on the device. The formula's value is then small as well.
const SMALL: f64 = 1e-36;

/// The most that a row of the layer's output may differ from the reference, relative to its length. The reference is
/// itself off by up to 1e-6 against the same layer in f64 (the tests below).
const LAYER_TOLERANCE: f64 = 2e-5;

/// The size of a head, that of the scans.
const HEAD: usize = abi::kda_scan::HEAD_DIM;

const UNIT_EPS: f32 = 1e-6;
const TAPS: usize = abi::kda_conv::D_CONV as usize;

/// 1/√128, what the scans multiply the scores with.
const SCALE: f32 = FRAC_1_SQRT_2 / 8.0;

/// The result of one check: what it is, whether it is right, and what was measured.
pub type Outcome = (String, bool, String);

/// A fault that a check of the layer must see.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Fault {
    None,
    /// The queries and keys are divided by `sqrt(max(sum, eps²))`, as in KDA.
    Norm,
    /// Each head has the bias of the head before it.
    Gate,
}

/// All checks of Gated DeltaNet.
pub fn check(device: &Device) -> Result<Vec<Outcome>, Box<dyn Error>> {
    let mut outcomes = Vec::new();
    let worst = check_norm(device)?;
    let detail = format!("a value off by {worst:.1e} of itself at most");
    outcomes.push(("l2_norm_add_eps".to_owned(), worst <= NORM_TOLERANCE, detail));
    let worst = check_gate(device)?;
    let detail = format!("a value off by {worst:.1e} of itself at most");
    outcomes.push(("gdn_gate".to_owned(), worst <= GATE_TOLERANCE, detail));

    // Two tiles of the prefill's scan and a part of a third, then rows in the lanes' scan. Each step goes on from what
    // the one before it left: after all of its rows, or after fewer, as when some of its tokens are refused.
    let (first, steps) = (37, [(1, 1), (3, 2), (3, 1), (2, 2), (1, 1)]);
    for (key_heads, value_heads) in [(16, 32), (3, 3), (2, 6)] {
        let layer = Layer::random(key_heads, value_heads, 64)?;
        let kept = first + steps.iter().map(|&(_, kept)| kept).sum::<usize>();
        let x = layer.activations(kept);
        let expected = layer.net.forward(x.view());
        let name = format!("Gated DeltaNet of {key_heads} key and {value_heads} value heads");
        let worst = furthest(&layer.run(device, &x, first, &steps, Fault::None)?, &expected);
        let detail = format!("a row off by {worst:.1e} at most");
        outcomes.push((name.clone(), worst <= LAYER_TOLERANCE, detail));
        for fault in [Fault::Norm, Fault::Gate] {
            let worst = furthest(&layer.run(device, &x, first, &steps, fault)?, &expected);
            let what = format!("control: {name} with a wrong {fault:?} must be off");
            outcomes.push((what, worst > 100.0 * LAYER_TOLERANCE, format!("off by {worst:.1e}")));
        }
    }
    Ok(outcomes)
}

/// The largest distance of a row from the same row of `expected`.
fn furthest(found: &Array2<f32>, expected: &Array2<f32>) -> f64 {
    assert_eq!(found.dim(), expected.dim());
    let wide = |row: ndarray::ArrayView1<'_, f32>| row.iter().map(|&value| f64::from(value)).collect::<Vec<_>>();
    let rows = found.rows().into_iter().zip(expected.rows());
    rows.map(|(found, expected)| distance(&wide(found), &wide(expected)))
        // `max` would drop a NaN.
        .fold(
            0.0,
            |max: f64, value| if value.is_nan() { f64::INFINITY } else { max.max(value) },
        )
}

/// The difference relative to `expected`, or 0 if both are too small to have one.
fn relative(found: f32, expected: f64) -> f64 {
    let found = f64::from(found);
    if found.is_nan() {
        return f64::INFINITY;
    }
    if found.abs() <= SMALL && expected.abs() <= SMALL {
        return 0.0;
    }
    (found - expected).abs() / expected.abs()
}

/// `ln(1 + exp(v))`.
fn softplus(v: f64) -> f64 {
    v.max(0.0) + (-v.abs()).exp().ln_1p()
}

/// A buffer for `len` floats, all marked: a value that no thread writes is a NaN.
fn floats(device: &Device, len: usize) -> Result<Guarded<'_, u32>, HipError> {
    Guarded::new(device, &vec![MARK; len], MARK)
}

/// The floats of a buffer after the kernel `id` wrote it.
fn read(buffer: &Guarded<'_, u32>, id: KernelId) -> Result<Vec<f32>, Box<dyn Error>> {
    Ok(buffer.read(id)?.into_iter().map(f32::from_bits).collect())
}

/// The rows of `matrix`, one after another.
fn packed(matrix: &Array2<f32>) -> Vec<f32> {
    matrix.iter().copied().collect()
}

/// Rows of 128 and of 90 values, whose sums of squares go from far below the epsilon to far above it, one of them 0,
/// each written twice and read at strides with gaps.
fn check_norm(device: &Device) -> Result<f64, Box<dyn Error>> {
    let id = KernelId::l2_norm_add_eps;
    let (copies, channels, samples) = (2, 7, 40);
    let mut worst = 0.0_f64;
    for columns in [128, 90] {
        let (channel, sample) = (columns + 6, channels * (columns + 6) + 10);
        let mut random = Random(columns as u64);
        let x: Vec<f32> = (0..samples * sample)
            .map(|place| {
                let row = place / sample * channels + (place % sample / channel).min(channels - 1);
                let scale = 10.0_f32.powf(row as f32 / 30.0 - 6.0);
                if row == 100 { 0.0 } else { random.signed() * scale }
            })
            .collect();
        let input = device.buffer(&x)?;
        let y = floats(device, copies * channels * samples * columns)?;
        let args = l2_norm::Args {
            x: In(input.as_ptr()),
            y: Out(y.as_ptr().cast()),
            ncols: columns as u32,
            nrows: copies as u32,
            nchannels: channels as u32,
            s_row: 0,
            s_channel: channel as u32,
            s_sample: sample as u32,
            eps: UNIT_EPS,
        };
        let launch = Launch {
            blocks: [copies as u32, channels as u32, samples as u32],
            threads: abi::l2_norm::BLOCK,
            lds: abi::l2_norm::LDS_BYTES,
        };
        // SAFETY: the buffers have the rows at these strides, and the output has each of them twice.
        unsafe { device.run::<l2_norm::K>(id, &args, launch) }?;
        for (place, found) in read(&y, id)?.chunks_exact(columns).enumerate() {
            let row = place / copies;
            let start = row / channels * sample + row % channels * channel;
            let x = &x[start..start + columns];
            let sum: f64 = x.iter().map(|&x| f64::from(x).powi(2)).sum();
            let scale = 1.0 / (sum + f64::from(UNIT_EPS)).sqrt();
            for (&found, &x) in found.iter().zip(x) {
                worst = worst.max(relative(found, f64::from(x) * scale));
            }
        }
    }
    Ok(worst)
}

/// Gates of 5 heads of 7 channels, over sums from -120 to 120, so over all of the exponential's range, read at strides
/// with gaps.
fn check_gate(device: &Device) -> Result<f64, Box<dyn Error>> {
    let id = KernelId::gdn_gate;
    let (heads, rows, head_dim, x_stride, b_stride) = (5, 1201, 7, 8, 11);
    let mut random = Random(5);
    let mut spread = |stride: usize| -> Vec<f32> {
        (0..rows * stride)
            .map(|place| (place / stride) as f32 / 5.0 - 120.0 + random.signed())
            .collect()
    };
    let (x, b) = (spread(x_stride), spread(b_stride));
    let (dt_bias, a) = ([-6.5, -0.25, 0.0, 1.0, 3.0], [-0.01, -1.0, -3.0, -9.0, -16.0_f32]);
    let inputs = [&x[..], &dt_bias, &a, &b].map(|values| device.buffer(values));
    let [x_in, dt_bias_in, a_in, b_in] = inputs;
    let (x_in, dt_bias_in, a_in, b_in) = (x_in?, dt_bias_in?, a_in?, b_in?);
    let gates = heads * rows;
    let y = floats(device, gates * (head_dim + 1))?;
    let args = gdn_gate::Args {
        x: In(x_in.as_ptr()),
        dt_bias: In(dt_bias_in.as_ptr()),
        a: In(a_in.as_ptr()),
        b: In(b_in.as_ptr()),
        y: Out(y.as_ptr().cast()),
        heads: heads as u32,
        rows: rows as u32,
        head_dim: head_dim as u32,
        x_stride: x_stride as u32,
        b_stride: b_stride as u32,
    };
    let launch = gate_launch(gates * (head_dim + 1));
    // SAFETY: the buffers have the rows at these strides, and the output has both gates.
    unsafe { device.run::<gdn_gate::K>(id, &args, launch) }?;
    let found = read(&y, id)?;
    let (decay, beta) = found.split_at(gates * head_dim);
    let mut worst = 0.0_f64;
    for (place, found) in decay.chunks_exact(head_dim).enumerate() {
        let (row, head) = (place / heads, place % heads);
        // The kernel and the reference both round this sum to f32.
        let sum = x[row * x_stride + head] + dt_bias[head];
        let expected = f64::from(a[head]) * softplus(f64::from(sum));
        for &found in found {
            worst = worst.max(relative(found, expected));
        }
    }
    for (place, &found) in beta.iter().enumerate() {
        let b = f64::from(b[place / heads * b_stride + place % heads]);
        worst = worst.max(relative(found, 1.0 / (1.0 + (-b).exp())));
    }
    Ok(worst)
}

/// The launch of `gdn_gate` for `len` values.
fn gate_launch(len: usize) -> Launch {
    Launch {
        blocks: [abi::gdn_gate::grid(len as u32), 1, 1],
        threads: abi::gdn_gate::BLOCK,
        lds: abi::gdn_gate::LDS_BYTES,
    }
}

/// A layer with random parameters.
struct Layer {
    net: GatedDeltaNet,
    weights: GatedDeltaNetWeights,
    key_heads: usize,
    norm_eps: f32,
}

/// What the kernels take of some rows: the products with the layer's matrices.
struct Products {
    qkv: Buffer32,
    /// `a · x` and `b · x` side by side.
    gates: Buffer32,
    z: Buffer32,
}

type Buffer32 = Vec<f32>;

impl Layer {
    fn random(key_heads: usize, value_heads: usize, hidden: usize) -> Result<Self, GatedDeltaNetError> {
        let mut random = Random(((key_heads as u64) << 32) | value_heads as u64);
        let (key, value) = (key_heads * HEAD, value_heads * HEAD);
        // Products with rows of `activations` have a mean square of 1.
        let scale = 3.0 / (hidden as f32).sqrt();
        let mut matrix = |rows| Array2::from_shape_simple_fn((rows, hidden), || scale * random.signed());
        let (mut qkv, z, a, b) = (
            matrix(2 * key + value),
            matrix(value),
            matrix(value_heads),
            matrix(value_heads),
        );
        let out = matrix(value).reversed_axes().as_standard_layout().into_owned();
        // One head's queries and one head's keys are so small that the epsilon counts.
        for start in [0, 2 * key - HEAD] {
            qkv.slice_mut(s![start..start + HEAD, ..])
                .mapv_inplace(|value| 3e-4 * value);
        }
        let mut vector = |len, low: f32, high: f32| {
            Array1::from_shape_simple_fn(len, || low + (high - low) * (random.signed() + 1.0) / 2.0)
        };
        let weights = GatedDeltaNetWeights {
            conv: vector((2 * key + value) * TAPS, -1.0, 1.0)
                .into_shape_with_order((2 * key + value, TAPS))
                .expect("the taps of each channel"),
            a_log: vector(value_heads, 1.0, 16.0).mapv(f32::ln),
            dt_bias: vector(value_heads, -7.0, -2.0),
            norm: vector(HEAD, 0.5, 1.5),
            qkv,
            z,
            a,
            b,
            out,
        };
        let norm_eps = 1e-6;
        let config = GatedDeltaNetConfig {
            key_heads,
            norm_eps,
            output_gate: OutputGate::Sigmoid,
        };
        Ok(Self {
            net: GatedDeltaNet::new(weights.clone(), config)?,
            weights,
            key_heads,
            norm_eps,
        })
    }

    /// `rows` rows of the hidden state.
    fn activations(&self, rows: usize) -> Array2<f32> {
        let mut random = Random(rows as u64);
        Array2::from_shape_simple_fn((rows, self.weights.qkv.ncols()), || random.signed())
    }

    fn products(&self, x: ArrayView2<'_, f32>) -> Products {
        let weights = &self.weights;
        let gates = [x.dot(&weights.a.t()), x.dot(&weights.b.t())];
        let gates = concatenate(Axis(1), &[gates[0].view(), gates[1].view()]).expect("as many rows");
        Products {
            qkv: packed(&x.dot(&weights.qkv.t())),
            gates: packed(&gates),
            z: packed(&x.dot(&weights.z.t())),
        }
    }

    /// The layer's output on the GPU: the first `first` rows of `x` as a prefill, the others in one lane of two. A step
    /// of (rows, kept) takes that many rows at once and keeps the first of them. The next step starts after those.
    fn run(
        &self,
        device: &Device,
        x: &Array2<f32>,
        first: usize,
        steps: &[(usize, usize)],
        fault: Fault,
    ) -> Result<Array2<f32>, Box<dyn Error>> {
        let weights = &self.weights;
        let channels = weights.qkv.nrows();
        let state = weights.a.nrows() * HEAD * HEAD;
        let parameters = Parameters::new(device, self, fault)?;
        let (prefill, rest) = x.view().split_at(Axis(0), first);

        // Lane 1 is the sequence's. Lane 0 stays marked.
        let windows = floats(device, 2 * 3 * channels)?;
        let window = windows.as_ptr().wrapping_add(3 * channels);
        let (mut gated, after) = parameters.prefill(prefill, window)?;
        assert_eq!(after.len(), state);
        let lanes: Vec<u32> = vec![MARK; state]
            .into_iter()
            .chain(after.into_iter().map(f32::to_bits))
            .collect();
        let states = Guarded::new(device, &lanes, MARK)?;
        let mut start = 0;
        for &(rows, kept) in steps {
            let x = rest.slice(s![start..start + rows, ..]);
            gated.extend(parameters.step(x, kept, &windows, &states)?);
            start += kept;
        }
        let marked = |values: Vec<u32>, lane: usize| values[..lane].iter().all(|&value| value == MARK);
        if !marked(windows.read(KernelId::kda_put)?, 3 * channels) || !marked(states.read(KernelId::kda_scan)?, state) {
            return Err("a kernel wrote to another lane".into());
        }
        let gated = Array2::from_shape_vec((first + start, weights.z.nrows()), gated)?;
        Ok(gated.dot(&weights.out.t()))
    }
}

/// A layer's vectors on the device.
struct Parameters<'a> {
    device: &'a Device,
    layer: &'a Layer,
    fault: Fault,
    conv: Buffer<'a, f32>,
    dt_bias: Buffer<'a, f32>,
    a: Buffer<'a, f32>,
    norm: Buffer<'a, f32>,
}

impl<'a> Parameters<'a> {
    fn new(device: &'a Device, layer: &'a Layer, fault: Fault) -> Result<Self, HipError> {
        let weights = &layer.weights;
        let mut dt_bias = weights.dt_bias.to_vec();
        if fault == Fault::Gate {
            dt_bias.rotate_right(1);
        }
        let rate: Vec<f32> = weights.a_log.iter().map(|a_log| -a_log.exp()).collect();
        Ok(Self {
            device,
            layer,
            fault,
            conv: device.buffer(&packed(&weights.conv))?,
            dt_bias: device.buffer(&dt_bias)?,
            a: device.buffer(&rate)?,
            norm: device.buffer(&weights.norm.to_vec())?,
        })
    }

    fn heads(&self) -> usize {
        self.layer.weights.a.nrows()
    }

    fn channels(&self) -> usize {
        self.layer.weights.qkv.nrows()
    }

    /// The channels of the queries, and of the keys.
    fn key(&self) -> usize {
        self.layer.key_heads * HEAD
    }

    /// The gated output of the first rows and the state after them. The window after them goes to `window`.
    fn prefill(&self, x: ArrayView2<'_, f32>, window: *mut u32) -> Result<(Vec<f32>, Vec<f32>), Box<dyn Error>> {
        let (device, heads, channels, rows) = (self.device, self.heads(), self.channels(), x.nrows());
        let products = self.layer.products(x);
        let qkv = device.buffer(&products.qkv)?;
        let none = device.buffer(&vec![0.0_f32; 3 * channels])?;
        let state = device.buffer(&vec![0.0_f32; heads * HEAD * HEAD])?;

        let conv = floats(device, rows * channels)?;
        let id = KernelId::kda_conv_f32;
        let args = kda_conv_f32::Args {
            qkv: In(qkv.as_ptr()),
            state: In(none.as_ptr()),
            w: In(self.conv.as_ptr()),
            y: Out(conv.as_ptr().cast()),
            ch: channels as u32,
        };
        // SAFETY: `rows` rows of the channels, their taps, and three positions of a window.
        unsafe { device.run::<kda_conv_f32::K>(id, &args, conv_launch(channels, rows)) }?;
        conv.read(id)?;
        let id = KernelId::kda_keep_f32;
        let args = kda_keep_f32::Args {
            qkv: In(qkv.as_ptr()),
            state: In(none.as_ptr()),
            y: Out(window.cast()),
            ch: channels as u32,
            end: rows as u32,
        };
        // SAFETY: as above, and the caller's window has three positions of each channel.
        unsafe { device.run::<kda_keep_f32::K>(id, &args, conv_launch(channels, 1)) }?;

        // The queries of all value heads, then their keys, for each row.
        let units = self.units(conv.as_ptr().cast(), 2 * self.layer.key_heads, rows)?;
        let gates = self.gates(&products.gates, rows)?;
        let out = floats(device, heads * HEAD * (rows + HEAD))?;
        let id = KernelId::gdn_scan;
        let args = gdn_scan::Args {
            q: In(units.as_ptr().cast()),
            k: In(units.as_ptr().wrapping_add(heads * HEAD).cast()),
            v: In(conv.as_ptr().wrapping_add(2 * self.key()).cast()),
            g: In(gates.as_ptr().cast()),
            beta: In(gates.as_ptr().wrapping_add(rows * heads * HEAD).cast()),
            state: In(state.as_ptr()),
            out: Out(out.as_ptr().cast()),
            heads: heads as u32,
            rows: rows as u32,
            sq1: HEAD as u32,
            sq2: (2 * heads * HEAD) as u32,
            sv1: HEAD as u32,
            sv2: channels as u32,
            sb1: 1,
            sb2: heads as u32,
            scale: SCALE,
            kslots: 1,
        };
        let launch = Launch {
            blocks: [heads as u32, abi::gdn_scan::blocks_per_head(), 1],
            threads: abi::gdn_scan::BLOCK,
            lds: abi::gdn_scan::LDS_BYTES,
        };
        // SAFETY: the sources have `rows` rows of the heads at these strides, and the output the scores and one state.
        unsafe { device.run::<gdn_scan::K>(id, &args, launch) }?;
        let state = read(&out, id)?.split_off(rows * heads * HEAD);
        Ok((self.output(out.as_ptr().cast(), &products.z, rows)?, state))
    }

    /// The gated output of the first `kept` of the next rows of lane 1, whose window and state then are those after the
    /// last of them.
    fn step(
        &self,
        x: ArrayView2<'_, f32>,
        kept: usize,
        windows: &Guarded<'_, u32>,
        states: &Guarded<'_, u32>,
    ) -> Result<Vec<f32>, Box<dyn Error>> {
        let (device, heads, channels, rows) = (self.device, self.heads(), self.channels(), x.nrows());
        let state = heads * HEAD * HEAD;
        let products = self.layer.products(x);
        let qkv = device.buffer(&products.qkv)?;
        // An entry that is not used, then the lane's.
        let entries_of = |rows: usize| {
            let entry = KdaEntry {
                lane: 1,
                row0: 0,
                rows: rows as i32,
                plane0: 0,
            };
            let desc = [KdaEntry::default(), entry].map(|entry| [entry.lane, entry.row0, entry.rows, entry.plane0]);
            device.buffer(desc.as_flattened())
        };
        let (desc, desc_kept) = (entries_of(rows)?, entries_of(kept)?);
        let entries = 2;

        let gathered = floats(device, rows * channels * TAPS)?;
        let id = KernelId::kda_win;
        let args = kda_win::Args {
            conv_in: Out(gathered.as_ptr()),
            qkv: In(qkv.as_ptr().cast()),
            win: In(windows.as_ptr()),
            desc: In(desc.as_ptr()),
            rows: rows as u32,
            chans: channels as u32,
            d_conv: TAPS as u32,
            entries,
        };
        let launch = Launch {
            blocks: [abi::kda_win::grid(rows as u32, channels as u32), 1, 1],
            threads: abi::kda_win::BLOCK,
            lds: abi::kda_win::LDS_BYTES,
        };
        // SAFETY: the entry names lane 1 of two and rows of `qkv`.
        unsafe { device.run::<kda_win::K>(id, &args, launch) }?;
        gathered.read(id)?;
        let conv = floats(device, rows * channels)?;
        let id = KernelId::kda_conv_win;
        let args = kda_conv_win::Args {
            win: In(gathered.as_ptr().cast()),
            w: In(self.conv.as_ptr()),
            y: Out(conv.as_ptr().cast()),
            ch: channels as u32,
        };
        // SAFETY: four positions of each channel for each row.
        unsafe { device.run::<kda_conv_win::K>(id, &args, conv_launch(channels, rows)) }?;
        conv.read(id)?;

        // This scan takes the queries of all rows, then the keys of all rows.
        let part = |offset| self.units(conv.as_ptr().wrapping_add(offset).cast(), self.layer.key_heads, rows);
        let (q, k) = (part(0)?, part(self.key())?);
        let gates = self.gates(&products.gates, rows)?;
        let scores = floats(device, rows * heads * HEAD)?;
        let planes = floats(device, (rows - 1).max(1) * state)?;
        let id = KernelId::kda_scan;
        let args = kda_scan::Args {
            q: In(q.as_ptr().cast()),
            k: In(k.as_ptr().cast()),
            v: In(conv.as_ptr().wrapping_add(2 * self.key()).cast()),
            g: In(gates.as_ptr().cast()),
            beta: In(gates.as_ptr().wrapping_add(rows * heads * HEAD).cast()),
            state: InOut(states.as_ptr().cast()),
            planes: Out(planes.as_ptr().cast()),
            scores: Out(scores.as_ptr().cast()),
            desc: In(desc.as_ptr()),
            n_head: heads as u32,
            lane_stride: state as u32,
            scale: SCALE,
            v_stride: channels as u32,
        };
        let (x, y, z) = abi::kda_scan::grid(entries, heads as u32);
        let launch = Launch {
            blocks: [x, y, z],
            threads: abi::kda_scan::BLOCK,
            lds: abi::kda_scan::LDS_BYTES,
        };
        // SAFETY: as for `kda_win`, with a plane for each row but the last.
        unsafe { device.run::<kda_scan::K>(id, &args, launch) }?;
        planes.read(id)?;
        scores.read(id)?;
        // The window after all rows, then for fewer the window and the state after those.
        for (desc, restore) in [(&desc, false), (&desc_kept, true)] {
            if restore && kept == rows {
                break;
            }
            let id = KernelId::kda_put;
            let args = kda_put::Args {
                win: Out(windows.as_ptr()),
                state: Out(states.as_ptr()),
                planes: In(planes.as_ptr()),
                conv_in: In(gathered.as_ptr()),
                desc: In(desc.as_ptr()),
                chans: channels as u32,
                d_conv: TAPS as u32,
                state_len: state as u32,
                restore: restore.into(),
            };
            let launch = Launch {
                blocks: [
                    abi::kda_put::grid(entries, channels as u32, state as u32, restore),
                    1,
                    1,
                ],
                threads: abi::kda_put::BLOCK,
                lds: abi::kda_put::LDS_BYTES,
            };
            // SAFETY: as for `kda_win`, and the state is restored after a row that has a plane: not the last.
            unsafe { device.run::<kda_put::K>(id, &args, launch) }?;
        }
        let mut gated = self.output(scores.as_ptr().cast(), &products.z, rows)?;
        gated.truncate(kept * heads * HEAD);
        Ok(gated)
    }

    /// The normalised queries or keys of `key_heads` heads at `x`, in rows as far apart as those of the convolution,
    /// each head once for each of its value heads.
    fn units(&self, x: *const f32, key_heads: usize, rows: usize) -> Result<Guarded<'a, u32>, Box<dyn Error>> {
        let copies = self.heads() / self.layer.key_heads;
        let y = floats(self.device, rows * key_heads * copies * HEAD)?;
        let id = if self.fault == Fault::Norm {
            KernelId::l2_norm
        } else {
            KernelId::l2_norm_add_eps
        };
        let args = l2_norm::Args {
            x: In(x),
            y: Out(y.as_ptr().cast()),
            ncols: HEAD as u32,
            nrows: copies as u32,
            nchannels: key_heads as u32,
            s_row: 0,
            s_channel: HEAD as u32,
            s_sample: self.channels() as u32,
            eps: UNIT_EPS,
        };
        let launch = Launch {
            blocks: [copies as u32, key_heads as u32, rows as u32],
            threads: abi::l2_norm::BLOCK,
            lds: abi::l2_norm::LDS_BYTES,
        };
        // SAFETY: the convolution has `rows` rows with these heads, and the output has room for each copy.
        unsafe { self.device.run::<l2_norm::K>(id, &args, launch) }?;
        y.read(id)?;
        Ok(y)
    }

    /// The decay gate of each channel, then beta.
    fn gates(&self, products: &[f32], rows: usize) -> Result<Guarded<'a, u32>, Box<dyn Error>> {
        let heads = self.heads();
        let products = self.device.buffer(products)?;
        let y = floats(self.device, rows * heads * (HEAD + 1))?;
        let id = KernelId::gdn_gate;
        let args = gdn_gate::Args {
            x: In(products.as_ptr()),
            dt_bias: In(self.dt_bias.as_ptr()),
            a: In(self.a.as_ptr()),
            b: In(products.as_ptr().wrapping_add(heads)),
            y: Out(y.as_ptr().cast()),
            heads: heads as u32,
            rows: rows as u32,
            head_dim: HEAD as u32,
            x_stride: (2 * heads) as u32,
            b_stride: (2 * heads) as u32,
        };
        let launch = gate_launch(rows * heads * (HEAD + 1));
        // SAFETY: `rows` rows of both products side by side, and room for both gates.
        unsafe { self.device.run::<gdn_gate::K>(id, &args, launch) }?;
        y.read(id)?;
        Ok(y)
    }

    /// The scores of each head, normalised, scaled and gated.
    fn output(&self, scores: *const f32, z: &[f32], rows: usize) -> Result<Vec<f32>, Box<dyn Error>> {
        let heads = self.heads();
        let gate = self.device.buffer(z)?;
        let y = floats(self.device, rows * heads * HEAD)?;
        let id = KernelId::rms_norm_gate_256;
        let args = rms_norm_gate::Args {
            x: In(scores),
            w: In(self.norm.as_ptr()),
            g: In(gate.as_ptr()),
            y: Out(y.as_ptr().cast()),
            ncols: HEAD as u32,
            stride: HEAD as u32,
            eps: self.layer.norm_eps,
        };
        let launch = Launch {
            blocks: [(rows * heads) as u32, 1, 1],
            threads: abi::rms_norm::block(HEAD as u32),
            lds: abi::rms_norm::LDS_BYTES,
        };
        // SAFETY: a row for each head of each row in the scores, the gate and the output.
        unsafe { self.device.run::<rms_norm_gate::K>(id, &args, launch) }?;
        read(&y, id)
    }
}

/// The launch of the convolution's kernels.
fn conv_launch(channels: usize, rows: usize) -> Launch {
    Launch {
        blocks: [(channels as u32).div_ceil(abi::kda_conv::BLOCK), rows as u32, 1],
        threads: abi::kda_conv::BLOCK,
        lds: abi::kda_conv::LDS_BYTES,
    }
}

#[cfg(test)]
mod tests {
    use ndarray::{Array1, Array2, Array3, Axis, s};

    use super::{
        Fault, GATE_TOLERANCE, HEAD, LAYER_TOLERANCE, Layer, SCALE, TAPS, UNIT_EPS, furthest, relative, softplus,
    };

    fn sigmoid(v: f64) -> f64 {
        1.0 / (1.0 + (-v).exp())
    }

    /// The layer in f64, step by step as the kernels compute it, with `fault`.
    fn exact(layer: &Layer, x: &Array2<f32>, fault: Fault) -> Array2<f32> {
        let wide = |matrix: &Array2<f32>| matrix.mapv(f64::from);
        let (weights, x) = (&layer.weights, wide(x));
        let (heads, key) = (weights.a.nrows(), layer.key_heads * HEAD);
        let copies = heads / layer.key_heads;
        let by = |matrix: &Array2<f32>| x.dot(&wide(matrix).t());
        let (qkv, z, a, b) = (by(&weights.qkv), by(&weights.z), by(&weights.a), by(&weights.b));
        let mut state = Array3::<f64>::zeros((heads, HEAD, HEAD));
        let mut gated = Array2::<f64>::zeros((x.nrows(), heads * HEAD));
        for row in 0..x.nrows() {
            let conv = Array1::from_shape_fn(qkv.ncols(), |channel| {
                let taps = (0..TAPS).filter(|tap| row + tap + 1 >= TAPS);
                let sum =
                    taps.map(|tap| f64::from(weights.conv[[channel, tap]]) * qkv[[row + tap + 1 - TAPS, channel]]);
                let sum: f64 = sum.sum();
                sum * sigmoid(sum)
            });
            for (head, mut state) in state.axis_iter_mut(Axis(0)).enumerate() {
                let unit = |start: usize| {
                    let part = conv.slice(s![start..start + HEAD]);
                    let (sum, eps) = (part.dot(&part), f64::from(UNIT_EPS));
                    part.to_owned()
                        / if fault == Fault::Norm {
                            sum.max(eps * eps)
                        } else {
                            sum + eps
                        }
                        .sqrt()
                };
                let start = head / copies * HEAD;
                let (query, unit_key) = (unit(start), unit(key + start));
                let bias = if fault == Fault::Gate {
                    (head + heads - 1) % heads
                } else {
                    head
                };
                let sum = a[[row, head]] + f64::from(weights.dt_bias[bias]);
                let decay = (-f64::from(weights.a_log[head]).exp() * softplus(sum)).exp();
                state *= decay;
                let value = conv.slice(s![2 * key + head * HEAD..2 * key + (head + 1) * HEAD]);
                let delta = (&value - &unit_key.dot(&state)) * sigmoid(b[[row, head]]);
                for (mut state, &key) in state.rows_mut().into_iter().zip(&unit_key) {
                    state.scaled_add(key, &delta);
                }
                let read = query.dot(&state) * f64::from(SCALE);
                let scale = 1.0 / (read.dot(&read) / HEAD as f64 + f64::from(layer.norm_eps)).sqrt();
                for (channel, read) in read.iter().enumerate() {
                    let place = [row, head * HEAD + channel];
                    gated[place] = read * scale * f64::from(weights.norm[channel]) * sigmoid(z[place]);
                }
            }
        }
        gated.dot(&wide(&weights.out).t()).mapv(|value| value as f32)
    }

    #[test]
    fn the_layers_tolerance_is_between_rounding_and_a_fault() {
        for (key_heads, value_heads) in [(3, 3), (2, 6)] {
            let layer = Layer::random(key_heads, value_heads, 64).unwrap();
            let x = layer.activations(42);
            let reference = layer.net.forward(x.view());
            let rounding = furthest(&exact(&layer, &x, Fault::None), &reference);
            assert!(
                rounding <= LAYER_TOLERANCE / 10.0,
                "{key_heads}, {value_heads}: {rounding}"
            );
            for fault in [Fault::Norm, Fault::Gate] {
                let off = furthest(&exact(&layer, &x, fault), &reference);
                assert!(
                    off > 200.0 * LAYER_TOLERANCE,
                    "{key_heads}, {value_heads}, {fault:?}: {off}"
                );
            }
        }
    }

    /// The kernel's softplus, operation for operation but for the exponential, which is the host's here.
    fn device_softplus(x: f32) -> f32 {
        let e = (-x.abs()).exp();
        let s = e / (2.0 + e);
        let q = s * s;
        let mut p = 1.0_f32 / 13.0;
        for n in [11.0, 9.0, 7.0, 5.0, 3.0] {
            p = p.mul_add(q, 1.0 / n);
        }
        let twice = s + s;
        x.max(0.0) + twice.mul_add(q * p, twice)
    }

    #[test]
    fn the_kernels_softplus_is_exact_enough() {
        let mut worst = 0.0_f64;
        for step in -1_200_000..=1_200_000 {
            let x = step as f32 / 1e4;
            worst = worst.max(relative(device_softplus(x), softplus(x.into())));
        }
        assert!(worst < GATE_TOLERANCE / 3.0, "{worst}");
        assert_eq!(
            [f32::INFINITY, f32::NEG_INFINITY].map(device_softplus),
            [f32::INFINITY, 0.0]
        );
        assert!(device_softplus(f32::NAN).is_nan());
    }

    #[test]
    fn a_difference_is_seen() {
        assert_eq!(relative(f32::NAN, 1.0), f64::INFINITY);
        assert_eq!(relative(0.0, 1e-3), 1.0);
        assert_eq!(relative(1e-38, 2e-38), 0.0);
        let row = |value| Array2::from_elem((1, 2), value);
        assert_eq!(furthest(&row(f32::NAN), &row(1.0)), f64::INFINITY);
    }
}
