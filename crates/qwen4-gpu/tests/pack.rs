//! The weights of a small pack on a backend without a device, whose memory is host memory: each tensor there has the
//! values of the pack.
//!
//! The pack is the one of the reference's tests with other bits in its quantized matrices: random ones, as many for
//! each weight as the published pack has, because the kernels take fewer rates than the reference. No value is computed
//! from them here, so random bits are as good as any.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use half::{bf16, f16};
use inspiral_qwen4::checkpoint::CheckpointSource;
use inspiral_qwen4_gpu::graph::Graph;
use inspiral_qwen4_gpu::weights::{Attention, GatedResidual, Matrix, Mixer, Stack, WeightPlan, Weights};
use inspiral_runtime::backend::{Backend, Checks, ExecOpts};
use inspiral_runtime::mem::d2h;
use inspiral_runtime::rec::{Desc, Ext, Rec};
use inspiral_runtime::tensor::Ty::{self, F16, F32, I16};
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors, serialize};

const TEXT: &str = "model.language_model.";

/// A tensor as a file holds it: its type, its shape and its bytes.
type Tensors = BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>;

/// The bits of each weight of the quantized matrix `name` here.
fn bits(name: &str) -> usize {
    match name {
        "lm_head" => 5,
        name if name.contains(".experts.") => 4,
        _ => 8,
    }
}

/// Writes the pack to a directory of `test` alone, after `change`, and gives the directory and the tensors.
fn pack(test: &str, change: impl FnOnce(&mut Tensors)) -> (PathBuf, Tensors) {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../qwen4/tests/fixtures/pack");
    let mut tensors = Tensors::new();
    for file in [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "ngram_embedding.safetensors",
    ] {
        let bytes = fs::read(fixture.join(file)).unwrap();
        for (name, tensor) in SafeTensors::deserialize(&bytes).unwrap().tensors() {
            tensors.insert(name, (tensor.dtype(), tensor.shape().to_vec(), tensor.data().to_vec()));
        }
    }
    let mut state = 1_u64;
    let mut random = |bytes: usize| -> Vec<u8> {
        let mut next = || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (state >> 56) as u8
        };
        (0..bytes).map(|_| next()).collect()
    };
    // The one matrix of the attentions that is not quantized in the small pack: 128 outputs and 256 inputs. The scales
    // stay small numbers, which a conversion cannot lose.
    let dense = format!("{TEXT}layers.2.self_attn.o_proj");
    tensors.remove(&format!("{dense}.weight")).unwrap();
    for (scale, values) in [("suh", 256), ("svh", 128)] {
        let values: Vec<u8> = (0..values)
            .flat_map(|i| f16::from_f32(1.0 + i as f32).to_le_bytes())
            .collect();
        tensors.insert(format!("{dense}.{scale}"), (Dtype::F16, vec![values.len() / 2], values));
    }
    tensors.insert(format!("{dense}.mul1"), (Dtype::I32, Vec::new(), vec![0; 4]));
    tensors.insert(format!("{dense}.trellis"), (Dtype::I16, vec![16, 8, 0], Vec::new()));
    for (name, (_, shape, bytes)) in &mut tensors {
        if let Some(matrix) = name.strip_suffix(".trellis")
            && !name.contains("embed")
        {
            shape[2] = 16 * bits(matrix);
            *bytes = random(2 * shape.iter().product::<usize>());
        }
    }
    change(&mut tensors);

    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join("qwen4-gpu-pack").join(test);
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir_all(&directory).unwrap();
    let views = tensors
        .iter()
        .map(|(name, (dtype, shape, bytes))| (name, TensorView::new(*dtype, shape.clone(), bytes).unwrap()));
    fs::write(directory.join("model.safetensors"), serialize(views, None).unwrap()).unwrap();
    fs::copy(fixture.join("config.json"), directory.join("config.json")).unwrap();
    (directory, tensors)
}

/// Holds the tensors of the device to those of the pack.
struct Held<'a> {
    tensors: &'a Tensors,
    seen: Vec<(u64, u64)>,
}

impl<'a> Held<'a> {
    fn bytes(&self, name: &str) -> &'a [u8] {
        &self.tensors[name].2
    }

    /// The values of `name` in `f32`, with a conversion that is not the loader's.
    fn floats(&self, name: &str) -> Vec<f32> {
        let (dtype, _, bytes) = &self.tensors[name];
        let pairs = bytes.as_chunks::<2>().0.iter();
        match dtype {
            Dtype::F16 => pairs.map(|&pair| f16::from_le_bytes(pair).to_f32()).collect(),
            Dtype::BF16 => pairs.map(|&pair| bf16::from_le_bytes(pair).to_f32()).collect(),
            other => panic!("`{name}` has the type {other:?}"),
        }
    }

    /// `tensor` has the type and dims given, and the bytes `expected`.
    fn is(&mut self, what: &str, tensor: &Ext, ty: Ty, ne: &[i64], expected: &[u8]) {
        assert_eq!(tensor.d, Desc::new(ty, ne), "{what}");
        let mut found = vec![0; tensor.d.nbytes()];
        d2h(tensor, 0, &mut found).unwrap();
        assert_eq!(found.len(), expected.len(), "{what}");
        let first = found
            .iter()
            .zip(expected)
            .position(|(found, expected)| found != expected);
        assert_eq!(first, None, "{what}: the first byte that differs");
        self.seen.push((tensor.at.0.get(), tensor.d.nbytes() as u64));
    }

    /// The same for values that are `f32` on the device.
    fn is_f32(&mut self, what: &str, tensor: &Ext, ne: &[i64], expected: impl IntoIterator<Item = f32>) {
        let bytes: Vec<u8> = expected.into_iter().flat_map(f32::to_le_bytes).collect();
        self.is(what, tensor, F32, ne, &bytes);
    }

    /// The vector `name` of `width` values, each changed by `change`.
    fn vector(&mut self, name: &str, tensor: &Ext, width: i64, change: fn(f32) -> f32) {
        let values = self.floats(name).into_iter().map(change);
        self.is_f32(name, tensor, &[width], values);
    }

    /// The matrices `names`, one after another, as they are in the pack.
    fn rows(&mut self, names: &[&str], tensor: &Ext, ne: [i64; 2]) {
        let bytes: Vec<u8> = names.iter().flat_map(|name| self.bytes(name)).copied().collect();
        self.is(names[0], tensor, F16, &ne, &bytes);
    }

    /// The same in `f32`.
    fn rows_f32(&mut self, names: &[&str], tensor: &Ext, ne: [i64; 2]) {
        let values: Vec<f32> = names.iter().flat_map(|name| self.floats(name)).collect();
        self.is_f32(names[0], tensor, &ne, values);
    }

    fn matrix(&mut self, name: &str, matrix: &Matrix, [inputs, outputs]: [i64; 2]) {
        let words = 16 * bits(name) as i64;
        let trellis = self.bytes(&format!("{name}.trellis"));
        self.is(name, &matrix.trellis, I16, &[words, outputs / 16, inputs / 16], trellis);
        self.vector(&format!("{name}.suh"), &matrix.suh, inputs, |v| v);
        self.vector(&format!("{name}.svh"), &matrix.svh, outputs, |v| v);
    }

    fn stack(&mut self, layer: &str, projection: &str, stack: &Stack) {
        // All three matrices of an expert are 128 by 128 in the small pack.
        let names: Vec<String> = (0..4)
            .map(|expert| format!("{layer}mlp.experts.{expert}.{projection}_proj"))
            .collect();
        let trellis = names.iter().flat_map(|name| self.bytes(&format!("{name}.trellis")));
        let trellis: Vec<u8> = trellis.copied().collect();
        self.is(&names[0], &stack.trellis, I16, &[64, 8, 8, 4], &trellis);
        for (scale, tensor) in [("suh", &stack.suh), ("svh", &stack.svh)] {
            let values = names.iter().flat_map(|name| self.floats(&format!("{name}.{scale}")));
            let values: Vec<f32> = values.collect();
            self.is_f32(&names[0], tensor, &[128, 4], values);
        }
    }

    fn mixer(&mut self, prefix: &str, mixer: &Mixer) {
        self.is(
            prefix,
            &mixer.norm,
            F16,
            &[512],
            self.bytes(&format!("{prefix}hc_norm.weight")),
        );
        self.rows(
            &[&format!("{prefix}input_mix_weight_down.weight")],
            &mixer.down,
            [512, 4],
        );
        self.rows(&[&format!("{prefix}input_mix_weight_up.weight")], &mixer.up, [4, 512]);
    }

    fn gated_residual(&mut self, prefix: &str, residual: &GatedResidual) {
        self.mixer(prefix, &residual.mixer);
        self.rows(
            &[&format!("{prefix}block_inject_weight.weight")],
            &residual.inject,
            [512, 4],
        );
    }

    fn weights(&mut self, weights: &Weights) {
        assert_eq!(weights.layers.len(), 3);
        for (index, layer) in weights.layers.iter().enumerate() {
            let prefix = format!("{TEXT}layers.{index}.");
            let of = |name: &str| format!("{prefix}{name}");
            self.gated_residual(&of("attn_hyper_connection."), &layer.attention_residual);
            self.gated_residual(&of("mlp_hyper_connection."), &layer.moe_residual);
            assert_eq!(layer.ngram.is_some(), index == 1);
            if let Some(ngram) = &layer.ngram {
                let matrices = [of("ple.key_proj.weight"), of("ple.value_proj.weight")];
                self.rows(
                    &matrices.each_ref().map(String::as_str),
                    &ngram.key_value,
                    [64, 512 + 128],
                );
                self.vector(&of("ple.norm_query.weight"), &ngram.query_norm, 512, |v| v);
                self.vector(&of("ple.norm_key.weight"), &ngram.key_norm, 512, |v| v);
                self.vector(&of("ple.norm_conv.weight"), &ngram.conv_norm, 512, |v| v);
                self.rows(&[&of("ple.conv1d.weight")], &ngram.conv, [4, 512]);
            }
            match &layer.attention {
                Attention::DeltaNet(net) => {
                    assert!(index < 2);
                    let of = |name: &str| of(&format!("linear_attn.{name}"));
                    self.matrix(&of("in_proj_qkv"), &net.qkv, [128, 384]);
                    self.matrix(&of("in_proj_z"), &net.z, [128, 128]);
                    self.matrix(&of("out_proj"), &net.out, [128, 128]);
                    let gates = [of("in_proj_a.weight"), of("in_proj_b.weight")];
                    self.rows_f32(&gates.each_ref().map(String::as_str), &net.gates, [128, 8]);
                    self.rows_f32(&[&of("conv1d.weight")], &net.conv, [4, 384]);
                    self.vector(&of("dt_bias"), &net.dt_bias, 4, |v| v);
                    self.vector(&of("A_log"), &net.decay, 4, |v| -v.exp());
                    self.vector(&of("norm.weight"), &net.norm, 32, |v| v);
                }
                Attention::Sparse(sparse) => {
                    assert_eq!(index, 2);
                    let of = |name: &str| of(&format!("self_attn.{name}"));
                    self.matrix(&of("q_proj"), &sparse.q, [128, 512]);
                    self.matrix(&of("k_proj"), &sparse.k, [128, 128]);
                    self.matrix(&of("v_proj"), &sparse.v, [128, 128]);
                    self.matrix(&of("o_proj"), &sparse.o, [256, 128]);
                    self.matrix(&of("indexer.index_qk_proj"), &sparse.indexer.qk, [128, 640]);
                    self.vector(&of("q_norm.weight"), &sparse.q_norm, 64, |v| 1.0 + v);
                    self.vector(&of("k_norm.weight"), &sparse.k_norm, 64, |v| 1.0 + v);
                    let indexer = &sparse.indexer;
                    self.vector(&of("indexer.q_layernorm.weight"), &indexer.q_norm, 128, |v| 1.0 + v);
                    self.vector(&of("indexer.k_layernorm.weight"), &indexer.k_norm, 128, |v| 1.0 + v);
                }
            }
            let router = [of("mlp.gate.weight"), of("mlp.shared_expert_gate.weight")];
            let router = router.each_ref().map(String::as_str);
            self.rows_f32(&router, &layer.moe.router, [128, 5]);
            self.rows(&router, &layer.moe.router_f16, [128, 5]);
            self.stack(&prefix, "gate", &layer.moe.gate);
            self.stack(&prefix, "up", &layer.moe.up);
            self.stack(&prefix, "down", &layer.moe.down);
            for (name, matrix) in ["gate", "up", "down"].into_iter().zip(&layer.moe.shared) {
                self.matrix(&of(&format!("mlp.shared_expert.{name}_proj")), matrix, [128, 128]);
            }
        }
        self.mixer(&format!("{TEXT}hyper_connection_mixer."), &weights.mixer);
        self.matrix("lm_head", &weights.head, [128, 256]);
        // 64 values of a head rotate, by the rates 1 / 10,000^(pair / 32).
        let rates = (0..32).map(|pair| 1.0 / 10_000_f32.powf(pair as f32 / 32.0));
        self.is_f32("the rates", &weights.rates, &[32], rates);
    }
}

fn backend() -> Backend {
    Backend::new(false, ExecOpts::default()).unwrap()
}

#[test]
fn the_device_has_the_values_of_the_pack() {
    let (directory, tensors) = pack("values", |_| ());
    let source = CheckpointSource::open(directory).unwrap();
    let plan = WeightPlan::new(&source).unwrap();
    let bytes = plan.bytes();
    let weights = plan.load(&backend()).unwrap();
    assert_eq!(weights.bytes(), bytes);
    let mut held = Held {
        tensors: &tensors,
        seen: Vec::new(),
    };
    held.weights(&weights);

    // No two tensors share a byte, and together they fill the memory but for the rounding of each to 128 bytes.
    held.seen.sort_unstable();
    assert!(held.seen.windows(2).all(|pair| pair[0].0 + pair[0].1 <= pair[1].0));
    let sum: u64 = held.seen.iter().map(|(_, bytes)| bytes.next_multiple_of(128)).sum();
    assert_eq!(sum, bytes as u64);
}

#[test]
fn the_graph_of_a_small_model_has_its_states_and_its_head() {
    let (directory, _) = pack("states", |_| ());
    let source = CheckpointSource::open(directory).unwrap();
    // With these checks a plan may read only memory that was declared for it.
    let checks = ExecOpts {
        checks: Checks::Effects,
        ..ExecOpts::default()
    };
    let be = Backend::new(false, checks).unwrap();
    let weights = WeightPlan::new(&source).unwrap().load(&be).unwrap();
    let graph = Graph::new(&be, weights, source.config()).unwrap();
    let found: Vec<_> = graph
        .states()
        .specs()
        .iter()
        .map(|spec| (spec.layer, spec.name, spec.row))
        .collect();
    // Four heads of 64 by 32, whose convolution has 2 · 2 · 64 + 4 · 32 channels; two key heads of 64.
    let expected = [
        (0, "window", Desc::new(F32, &[3, 384])),
        (0, "state", Desc::new(F32, &[64, 32, 4])),
        (1, "ngram_window", Desc::new(F32, &[9, 136])),
        (1, "window", Desc::new(F32, &[3, 384])),
        (1, "state", Desc::new(F32, &[64, 32, 4])),
        (2, "keys", Desc::new(F16, &[128])),
        (2, "values", Desc::new(F16, &[128])),
        (2, "index_keys", Desc::new(F16, &[128])),
        (2, "block_keys", Desc::new(F16, &[128])),
    ];
    assert_eq!(found, expected);

    let r = Rec::new();
    let logits = graph.head(&r, r.input(F32, &[128, 2]).unwrap()).unwrap();
    assert_eq!(r.d(logits), Desc::new(F32, &[256, 2]));
    r.out(logits);
    be.plan_with(r).unwrap();

    // The kernels of the layers have the sizes of the published model only, and a text says so before its first chunk.
    let error = graph.text(&be, 128).err().expect("a refused model").to_string();
    assert!(error.starts_with("the model: layer 0: residual::Mixer: "), "{error}");
}

#[test]
fn a_pack_that_the_reference_reads_can_have_a_form_without_a_kernel() {
    // The pack of the reference's tests, in which the experts of a layer have different numbers of bits.
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../qwen4/tests/fixtures/pack");
    let source = CheckpointSource::open(fixture).unwrap();
    let error = WeightPlan::new(&source).err().expect("a refused pack");
    let text = error.to_string();
    assert!(text.starts_with("the tensor `model.language_model.layers.0."), "{text}");
    assert!(
        text.ends_with("bits, and there are kernels of a matrix for [2, 3, 4, 5, 8]"),
        "{text}"
    );
}
