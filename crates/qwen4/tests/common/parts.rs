//! The parts of the model of `oracle/model.py` and `oracle/sharded.py`, made by the tests from the tensors of a
//! fixture. Both oracles have the sizes of `oracle/model.py`; their tensors have other names and values.

use inspiral_qwen4::gated_delta_net::{GatedDeltaNet, GatedDeltaNetConfig, GatedDeltaNetWeights, OutputGate};
use inspiral_qwen4::gated_residual::{GatedResidual, GatedResidualConfig, Mixer, MixerWeights};
use inspiral_qwen4::model::{Attention, Layer, ModelParts};
use inspiral_qwen4::moe::{Moe, MoeWeights};
use inspiral_qwen4::ngram_embedding::{
    NgramEmbedding, NgramEmbeddingConfig, NgramHash, NgramHashWeights, NgramLayerWeights,
};
use inspiral_qwen4::rope::Rope;
use inspiral_qwen4::sparse_attention::{
    Indexer, IndexerConfig, IndexerWeights, SparseAttention, SparseAttentionWeights,
};
use ndarray::{Array, Array2, Array3, Axis, Dimension};
use safetensors::SafeTensors;

// The values of the configuration that are not in the shapes.
pub const LAYERS: usize = 5;
pub const BRANCHES: usize = 4;
pub const NORM_EPS: f32 = 1e-6;
pub const END_OF_SEQUENCE: i64 = 1;
pub const KEY_HEADS: usize = 2;
pub const TOP_K: usize = 2;
pub const INDEXER_BLOCK: usize = 4;
pub const INDEXER_BUDGET: usize = 8;

pub fn rope() -> Rope {
    Rope::new(4, 10000.0)
}

/// The tensors of a fixture, by name, as `f32` or `i64` arrays with the number of dimensions that the caller names.
pub trait Tensors {
    fn f32s<D: Dimension>(&self, name: &str) -> Array<f32, D>;
    fn i64s<D: Dimension>(&self, name: &str) -> Array<i64, D>;
    fn has(&self, name: &str) -> bool;
}

impl Tensors for SafeTensors<'_> {
    fn f32s<D: Dimension>(&self, name: &str) -> Array<f32, D> {
        super::f32s(self, name)
    }

    fn i64s<D: Dimension>(&self, name: &str) -> Array<i64, D> {
        super::i64s(self, name)
    }

    fn has(&self, name: &str) -> bool {
        self.tensor(name).is_ok()
    }
}

/// A convolution's weight without its middle dimension of size 1.
fn conv(file: &impl Tensors, name: &str) -> Array2<f32> {
    let conv: Array3<f32> = file.f32s(name);
    assert_eq!(conv.dim().1, 1, "{name}");
    conv.index_axis_move(Axis(1), 0)
}

pub fn mixer_weights(file: &impl Tensors, prefix: &str) -> MixerWeights {
    MixerWeights {
        norm: file.f32s(&format!("{prefix}.hc_norm.weight")),
        down: file.f32s(&format!("{prefix}.input_mix_weight_down.weight")),
        up: file.f32s(&format!("{prefix}.input_mix_weight_up.weight")),
    }
}

pub fn gated_residual(file: &impl Tensors, prefix: &str) -> GatedResidual {
    let config = GatedResidualConfig {
        branches: BRANCHES,
        norm_eps: NORM_EPS,
    };
    let inject_weight = file.f32s(&format!("{prefix}.block_inject_weight.weight"));
    GatedResidual::new(mixer_weights(file, prefix), inject_weight, config).unwrap()
}

fn ngram(file: &impl Tensors, prefix: &str) -> NgramEmbedding {
    let hash = NgramHashWeights {
        multipliers: file.i64s(&format!("{prefix}.ple_embedding.layer_multipliers")),
        sizes: file.i64s(&format!("{prefix}.ple_embedding.ngram_heads_vocab_sizes")),
        offsets: file.i64s(&format!("{prefix}.ple_embedding.ngram_heads_offsets")),
        table: file.f32s(&format!("{prefix}.ple_embedding.ngram_embedding.weight")),
    };
    let weights = NgramLayerWeights {
        key: file.f32s(&format!("{prefix}.key_proj.weight")),
        value: file.f32s(&format!("{prefix}.value_proj.weight")),
        key_norm: file.f32s(&format!("{prefix}.norm_key.weight")),
        query_norm: file.f32s(&format!("{prefix}.norm_query.weight")),
        conv_norm: file.f32s(&format!("{prefix}.norm_conv.weight")),
        conv: conv(file, &format!("{prefix}.conv1d.weight")),
    };
    let config = NgramEmbeddingConfig {
        branches: BRANCHES,
        norm_eps: NORM_EPS,
    };
    NgramEmbedding::new(NgramHash::new(hash, END_OF_SEQUENCE).unwrap(), weights, config).unwrap()
}

fn gated_delta_net(file: &impl Tensors, prefix: &str) -> GatedDeltaNet {
    let weights = GatedDeltaNetWeights {
        qkv: file.f32s(&format!("{prefix}.in_proj_qkv.weight")),
        conv: conv(file, &format!("{prefix}.conv1d.weight")),
        z: file.f32s(&format!("{prefix}.in_proj_z.weight")),
        a: file.f32s(&format!("{prefix}.in_proj_a.weight")),
        b: file.f32s(&format!("{prefix}.in_proj_b.weight")),
        a_log: file.f32s(&format!("{prefix}.A_log")),
        dt_bias: file.f32s(&format!("{prefix}.dt_bias")),
        norm: file.f32s(&format!("{prefix}.norm.weight")),
        out: file.f32s(&format!("{prefix}.out_proj.weight")),
    };
    let config = GatedDeltaNetConfig {
        key_heads: KEY_HEADS,
        norm_eps: NORM_EPS,
        output_gate: OutputGate::Sigmoid,
    };
    GatedDeltaNet::new(weights, config).unwrap()
}

fn sparse_attention(file: &impl Tensors, prefix: &str) -> Attention {
    let indexer_weights = IndexerWeights {
        qk: file.f32s(&format!("{prefix}.indexer.index_qk_proj.weight")),
        q_norm: file.f32s(&format!("{prefix}.indexer.q_layernorm.weight")),
        k_norm: file.f32s(&format!("{prefix}.indexer.k_layernorm.weight")),
    };
    let weights = SparseAttentionWeights {
        q: file.f32s(&format!("{prefix}.q_proj.weight")),
        k: file.f32s(&format!("{prefix}.k_proj.weight")),
        v: file.f32s(&format!("{prefix}.v_proj.weight")),
        o: file.f32s(&format!("{prefix}.o_proj.weight")),
        q_norm: file.f32s(&format!("{prefix}.q_norm.weight")),
        k_norm: file.f32s(&format!("{prefix}.k_norm.weight")),
    };
    let config = IndexerConfig {
        block: INDEXER_BLOCK,
        budget: INDEXER_BUDGET,
        norm_eps: NORM_EPS,
    };
    Attention::Sparse {
        indexer: Indexer::new(indexer_weights, config, rope()).unwrap(),
        attention: SparseAttention::new(weights, NORM_EPS, rope()).unwrap(),
    }
}

fn moe(file: &impl Tensors, prefix: &str) -> Moe {
    let shared_scale: Array2<f32> = file.f32s(&format!("{prefix}.shared_expert_gate.weight"));
    assert_eq!(shared_scale.nrows(), 1, "{prefix}.shared_expert_gate.weight");
    let weights = MoeWeights {
        router: file.f32s(&format!("{prefix}.gate.weight")),
        gate_up: file.f32s(&format!("{prefix}.experts.gate_up_proj")),
        down: file.f32s(&format!("{prefix}.experts.down_proj")),
        shared_gate: file.f32s(&format!("{prefix}.shared_expert.gate_proj.weight")),
        shared_up: file.f32s(&format!("{prefix}.shared_expert.up_proj.weight")),
        shared_down: file.f32s(&format!("{prefix}.shared_expert.down_proj.weight")),
        shared_scale: shared_scale.index_axis_move(Axis(0), 0),
    };
    Moe::new(weights, TOP_K).unwrap()
}

/// The layer `index` of the model whose names start with `root`. The names say which attention the layer has and
/// whether it has an n-gram embedding.
fn layer(file: &impl Tensors, root: &str, index: usize) -> Layer {
    let prefix = format!("{root}.layers.{index}");
    let has = |name: &str| file.has(&format!("{prefix}.{name}"));
    let attention = if has("linear_attn.A_log") {
        Attention::GatedDeltaNet(gated_delta_net(file, &format!("{prefix}.linear_attn")))
    } else {
        sparse_attention(file, &format!("{prefix}.self_attn"))
    };
    Layer {
        ngram: has("ple.key_proj.weight").then(|| ngram(file, &format!("{prefix}.ple"))),
        attention_residual: gated_residual(file, &format!("{prefix}.attn_hyper_connection")),
        attention,
        moe_residual: gated_residual(file, &format!("{prefix}.mlp_hyper_connection")),
        moe: moe(file, &format!("{prefix}.mlp")),
    }
}

/// The parts of the model whose names start with `root`: `model` in the fixture of `oracle/model.py`, and
/// `model.language_model` in the checkpoint of `oracle/sharded.py`. The output head is `lm_head.weight`.
pub fn parts(file: &impl Tensors, root: &str) -> ModelParts {
    let config = GatedResidualConfig {
        branches: BRANCHES,
        norm_eps: NORM_EPS,
    };
    ModelParts {
        embedding: file.f32s(&format!("{root}.embed_tokens.weight")),
        layers: (0..LAYERS).map(|index| layer(file, root, index)).collect(),
        mixer: Mixer::new(mixer_weights(file, &format!("{root}.hyper_connection_mixer")), config).unwrap(),
        head: file.f32s("lm_head.weight"),
    }
}
