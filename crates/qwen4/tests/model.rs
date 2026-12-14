//! The whole model against the outputs of Hugging Face transformers (fixture from `oracle/model.py`).

mod common;

use common::{f32s, i64s, max_abs, read};
use inspiral_qwen4::gated_delta_net::{GatedDeltaNet, GatedDeltaNetConfig, GatedDeltaNetWeights, OutputGate};
use inspiral_qwen4::gated_residual::{GatedResidual, GatedResidualConfig, Mixer, MixerWeights};
use inspiral_qwen4::model::{Attention, Layer, Model, ModelError, ModelParts};
use inspiral_qwen4::moe::{Moe, MoeWeights};
use inspiral_qwen4::ngram_embedding::{
    NgramEmbedding, NgramEmbeddingConfig, NgramHash, NgramHashWeights, NgramLayerWeights,
};
use inspiral_qwen4::rope::Rope;
use inspiral_qwen4::sparse_attention::{
    Indexer, IndexerConfig, IndexerWeights, SparseAttention, SparseAttentionWeights,
};
use ndarray::{Array1, Array2, Array3, Axis};
use safetensors::SafeTensors;

// The values of the fixture's configuration that are not in the shapes.
const LAYERS: usize = 5;
const BRANCHES: usize = 4;
const NORM_EPS: f32 = 1e-6;
const END_OF_SEQUENCE: i64 = 1;
const KEY_HEADS: usize = 2;
const TOP_K: usize = 2;
const INDEXER_BLOCK: usize = 4;
const INDEXER_BUDGET: usize = 8;

fn rope() -> Rope {
    Rope::new(4, 10000.0)
}

/// A convolution's weight without its middle dimension of size 1.
fn conv(file: &SafeTensors<'_>, name: &str) -> Array2<f32> {
    let conv: Array3<f32> = f32s(file, name);
    assert_eq!(conv.dim().1, 1, "{name}");
    conv.index_axis_move(Axis(1), 0)
}

fn mixer_weights(file: &SafeTensors<'_>, prefix: &str) -> MixerWeights {
    MixerWeights {
        norm: f32s(file, &format!("{prefix}.hc_norm.weight")),
        down: f32s(file, &format!("{prefix}.input_mix_weight_down.weight")),
        up: f32s(file, &format!("{prefix}.input_mix_weight_up.weight")),
    }
}

fn gated_residual(file: &SafeTensors<'_>, prefix: &str) -> GatedResidual {
    let config = GatedResidualConfig {
        branches: BRANCHES,
        norm_eps: NORM_EPS,
    };
    let inject_weight = f32s(file, &format!("{prefix}.block_inject_weight.weight"));
    GatedResidual::new(mixer_weights(file, prefix), inject_weight, config).unwrap()
}

fn ngram(file: &SafeTensors<'_>, prefix: &str) -> NgramEmbedding {
    let hash = NgramHashWeights {
        multipliers: i64s(file, &format!("{prefix}.ple_embedding.layer_multipliers")),
        sizes: i64s(file, &format!("{prefix}.ple_embedding.ngram_heads_vocab_sizes")),
        offsets: i64s(file, &format!("{prefix}.ple_embedding.ngram_heads_offsets")),
        table: f32s(file, &format!("{prefix}.ple_embedding.ngram_embedding.weight")),
    };
    let weights = NgramLayerWeights {
        key: f32s(file, &format!("{prefix}.key_proj.weight")),
        value: f32s(file, &format!("{prefix}.value_proj.weight")),
        key_norm: f32s(file, &format!("{prefix}.norm_key.weight")),
        query_norm: f32s(file, &format!("{prefix}.norm_query.weight")),
        conv_norm: f32s(file, &format!("{prefix}.norm_conv.weight")),
        conv: conv(file, &format!("{prefix}.conv1d.weight")),
    };
    let config = NgramEmbeddingConfig {
        branches: BRANCHES,
        norm_eps: NORM_EPS,
    };
    NgramEmbedding::new(NgramHash::new(hash, END_OF_SEQUENCE).unwrap(), weights, config).unwrap()
}

fn gated_delta_net(file: &SafeTensors<'_>, prefix: &str) -> GatedDeltaNet {
    let weights = GatedDeltaNetWeights {
        qkv: f32s(file, &format!("{prefix}.in_proj_qkv.weight")),
        conv: conv(file, &format!("{prefix}.conv1d.weight")),
        z: f32s(file, &format!("{prefix}.in_proj_z.weight")),
        a: f32s(file, &format!("{prefix}.in_proj_a.weight")),
        b: f32s(file, &format!("{prefix}.in_proj_b.weight")),
        a_log: f32s(file, &format!("{prefix}.A_log")),
        dt_bias: f32s(file, &format!("{prefix}.dt_bias")),
        norm: f32s(file, &format!("{prefix}.norm.weight")),
        out: f32s(file, &format!("{prefix}.out_proj.weight")),
    };
    let config = GatedDeltaNetConfig {
        key_heads: KEY_HEADS,
        norm_eps: NORM_EPS,
        output_gate: OutputGate::Sigmoid,
    };
    GatedDeltaNet::new(weights, config).unwrap()
}

fn sparse_attention(file: &SafeTensors<'_>, prefix: &str) -> Attention {
    let indexer_weights = IndexerWeights {
        qk: f32s(file, &format!("{prefix}.indexer.index_qk_proj.weight")),
        q_norm: f32s(file, &format!("{prefix}.indexer.q_layernorm.weight")),
        k_norm: f32s(file, &format!("{prefix}.indexer.k_layernorm.weight")),
    };
    let weights = SparseAttentionWeights {
        q: f32s(file, &format!("{prefix}.q_proj.weight")),
        k: f32s(file, &format!("{prefix}.k_proj.weight")),
        v: f32s(file, &format!("{prefix}.v_proj.weight")),
        o: f32s(file, &format!("{prefix}.o_proj.weight")),
        q_norm: f32s(file, &format!("{prefix}.q_norm.weight")),
        k_norm: f32s(file, &format!("{prefix}.k_norm.weight")),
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

fn moe(file: &SafeTensors<'_>, prefix: &str) -> Moe {
    let shared_scale: Array2<f32> = f32s(file, &format!("{prefix}.shared_expert_gate.weight"));
    assert_eq!(shared_scale.nrows(), 1, "{prefix}.shared_expert_gate.weight");
    let weights = MoeWeights {
        router: f32s(file, &format!("{prefix}.gate.weight")),
        gate_up: f32s(file, &format!("{prefix}.experts.gate_up_proj")),
        down: f32s(file, &format!("{prefix}.experts.down_proj")),
        shared_gate: f32s(file, &format!("{prefix}.shared_expert.gate_proj.weight")),
        shared_up: f32s(file, &format!("{prefix}.shared_expert.up_proj.weight")),
        shared_down: f32s(file, &format!("{prefix}.shared_expert.down_proj.weight")),
        shared_scale: shared_scale.index_axis_move(Axis(0), 0),
    };
    Moe::new(weights, TOP_K).unwrap()
}

/// The layer `index`. The names in the file say which attention it has and whether it has an n-gram embedding.
fn layer(file: &SafeTensors<'_>, index: usize) -> Layer {
    let prefix = format!("model.layers.{index}");
    let has = |name: &str| file.tensor(&format!("{prefix}.{name}")).is_ok();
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

fn parts(file: &SafeTensors<'_>) -> ModelParts {
    let config = GatedResidualConfig {
        branches: BRANCHES,
        norm_eps: NORM_EPS,
    };
    ModelParts {
        embedding: f32s(file, "model.embed_tokens.weight"),
        layers: (0..LAYERS).map(|index| layer(file, index)).collect(),
        mixer: Mixer::new(mixer_weights(file, "model.hyper_connection_mixer"), config).unwrap(),
        head: f32s(file, "lm_head.weight"),
    }
}

fn model(file: &SafeTensors<'_>) -> Model {
    Model::new(parts(file)).unwrap()
}

fn assert_close(what: &str, found: &Array2<f32>, expected: &Array2<f32>, tolerance: f32) {
    assert_eq!(found.dim(), expected.dim(), "the shape of {what}");
    let error = max_abs(&(found - expected));
    let scale = max_abs(expected);
    assert!(error <= tolerance * scale, "{what} differs by {error} at scale {scale}");
}

/// Checks one sequence of the fixture. The errors of the layers add up, so the tolerance is wider than for one
/// component.
fn check(sequence: &str) {
    let bytes = read("model.safetensors");
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let model = model(&file);
    let tokens: Array1<i64> = i64s(&file, &format!("{sequence}.tokens"));
    let tokens = tokens.to_vec();

    let expected: Array3<f32> = f32s(&file, &format!("{sequence}.streams"));
    let streams = model.streams(&tokens);
    assert_eq!(streams.len(), expected.dim().0, "the number of streams");
    // The first stream is a copy of rows of the embedding.
    assert_eq!(
        streams[0],
        expected.index_axis(Axis(0), 0),
        "the stream before the first layer"
    );
    for (index, (found, expected)) in streams.iter().zip(expected.axis_iter(Axis(0))).enumerate().skip(1) {
        let what = format!("the stream after layer {}", index - 1);
        assert_close(&what, found, &expected.to_owned(), 1e-5);
    }

    assert_close(
        "the output of the mixer",
        &model.mixed(&tokens),
        &f32s(&file, &format!("{sequence}.mixed")),
        1e-5,
    );
    assert_close(
        "the logits",
        &model.logits(&tokens),
        &f32s(&file, &format!("{sequence}.logits")),
        1e-5,
    );
}

#[test]
fn the_fixture_has_both_attentions_and_two_ngram_embeddings() {
    let bytes = read("model.safetensors");
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let model = model(&file);
    let kinds: Vec<(bool, bool)> = model
        .layers()
        .iter()
        .map(|layer| {
            (
                matches!(layer.attention, Attention::Sparse { .. }),
                layer.ngram.is_some(),
            )
        })
        .collect();
    let expected = [
        (false, false),
        (false, true),
        (true, false),
        (false, true),
        (true, false),
    ];
    assert_eq!(kinds, expected);
}

#[test]
fn matches_transformers_on_a_sequence_above_the_budget_of_the_indexer() {
    check("long");
}

#[test]
fn matches_transformers_on_three_tokens() {
    check("short");
}

#[test]
fn parts_of_another_hidden_size_are_refused() {
    let bytes = read("model.safetensors");
    let file = SafeTensors::deserialize(&bytes).unwrap();

    let mut wrong = parts(&file);
    wrong.head = Array2::zeros((64, 15));
    let expected = ModelError::Hidden {
        layer: None,
        part: "output head",
        expected: 16,
        found: 15,
    };
    assert_eq!(Model::new(wrong).unwrap_err(), expected);

    // The mixture of experts of layer 3 gets the hidden size 8 from a router with 8 columns.
    let mut wrong = parts(&file);
    let weights = MoeWeights {
        router: Array2::zeros((4, 8)),
        gate_up: Array3::zeros((4, 16, 8)),
        down: Array3::zeros((4, 8, 8)),
        shared_gate: Array2::zeros((8, 8)),
        shared_up: Array2::zeros((8, 8)),
        shared_down: Array2::zeros((8, 8)),
        shared_scale: Array1::zeros(8),
    };
    wrong.layers[3].moe = Moe::new(weights, TOP_K).unwrap();
    let expected = ModelError::Hidden {
        layer: Some(3),
        part: "mixture of experts",
        expected: 16,
        found: 8,
    };
    assert_eq!(Model::new(wrong).unwrap_err(), expected);

    for shape in [(0, 16), (64, 0)] {
        let mut wrong = parts(&file);
        wrong.embedding = Array2::zeros(shape);
        assert_eq!(Model::new(wrong).unwrap_err(), ModelError::NoEmbedding);
    }

    // A mixer and a gated residual with 4 branches of the hidden size 8.
    let narrow = || MixerWeights {
        norm: Array1::zeros(32),
        down: Array2::zeros((4, 32)),
        up: Array2::zeros((32, 4)),
    };
    let config = GatedResidualConfig {
        branches: BRANCHES,
        norm_eps: NORM_EPS,
    };
    let mut wrong = parts(&file);
    wrong.mixer = Mixer::new(narrow(), config).unwrap();
    let error = Model::new(wrong).unwrap_err();
    let expected = ModelError::Hidden {
        layer: None,
        part: "mixer",
        expected: 16,
        found: 8,
    };
    assert_eq!(error, expected);
    assert_eq!(error.to_string(), "the mixer has the hidden size 8, expected 16");

    let mut wrong = parts(&file);
    wrong.layers[1].attention_residual = GatedResidual::new(narrow(), Array2::zeros((4, 32)), config).unwrap();
    let error = Model::new(wrong).unwrap_err();
    let expected = ModelError::Hidden {
        layer: Some(1),
        part: "gated residual of the attention",
        expected: 16,
        found: 8,
    };
    assert_eq!(error, expected);
    assert_eq!(
        error.to_string(),
        "the gated residual of the attention of layer 1 has the hidden size 8, expected 16"
    );
}

#[test]
fn a_part_with_another_number_of_branches_is_refused() {
    let bytes = read("model.safetensors");
    let file = SafeTensors::deserialize(&bytes).unwrap();
    // A gated residual with 2 branches of the hidden size 16.
    let mut wrong = parts(&file);
    let weights = MixerWeights {
        norm: Array1::zeros(32),
        down: Array2::zeros((4, 32)),
        up: Array2::zeros((32, 4)),
    };
    let config = GatedResidualConfig {
        branches: 2,
        norm_eps: NORM_EPS,
    };
    wrong.layers[2].moe_residual = GatedResidual::new(weights, Array2::zeros((2, 32)), config).unwrap();
    let expected = ModelError::Branches {
        layer: 2,
        part: "gated residual of the mixture of experts",
        expected: 4,
        found: 2,
    };
    let error = Model::new(wrong).unwrap_err();
    assert_eq!(error, expected);
    assert_eq!(
        error.to_string(),
        "the gated residual of the mixture of experts of layer 2 has 2 branches, expected 4"
    );
}

#[test]
#[should_panic(expected = "a sequence has at least one token")]
fn an_empty_sequence_panics() {
    let bytes = read("model.safetensors");
    let file = SafeTensors::deserialize(&bytes).unwrap();
    model(&file).logits(&[]);
}

#[test]
#[should_panic(expected = "the token 64 is not in the vocabulary")]
fn a_token_above_the_vocabulary_panics() {
    let bytes = read("model.safetensors");
    let file = SafeTensors::deserialize(&bytes).unwrap();
    model(&file).logits(&[3, 64]);
}

#[test]
#[should_panic(expected = "the token -1 is not in the vocabulary")]
fn a_negative_token_panics() {
    let bytes = read("model.safetensors");
    let file = SafeTensors::deserialize(&bytes).unwrap();
    model(&file).logits(&[-1]);
}
