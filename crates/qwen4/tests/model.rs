//! The whole model against the outputs of Hugging Face transformers (fixture from `oracle/model.py`).

mod common;

use std::convert::Infallible;

use common::parts::{self, BRANCHES, NORM_EPS, TOP_K};
use common::{assert_close, f32s, i64s, read};
use inspiral_qwen4::gated_residual::{GatedResidual, GatedResidualConfig, Mixer, MixerWeights};
use inspiral_qwen4::model::{
    Attention, Layer, LayerSource, Model, ModelError, ModelParts, Place, logits_at, vectors, vectors_with_retry,
};
use inspiral_qwen4::moe::{Moe, MoeWeights};
use ndarray::{Array1, Array2, Array3, ArrayView2, Axis, Ix1};
use safetensors::SafeTensors;

fn parts(file: &SafeTensors<'_>) -> ModelParts {
    parts::parts(file, "model")
}

fn model(file: &SafeTensors<'_>) -> Model {
    Model::new(parts(file)).unwrap()
}

/// The error of [`InMemory`]: a part that does not fit.
#[derive(Debug, PartialEq)]
struct Refused(ModelError);

impl From<ModelError> for Refused {
    fn from(error: ModelError) -> Self {
        Self(error)
    }
}

impl From<Infallible> for Refused {
    fn from(never: Infallible) -> Self {
        match never {}
    }
}

/// The parts of a model in memory, given to `logits_at` one layer at a time. It keeps the layers that were asked
/// for, in their order.
struct InMemory {
    parts: ModelParts,
    asked: Vec<usize>,
}

impl InMemory {
    fn new(parts: ModelParts) -> Self {
        Self {
            parts,
            asked: Vec::new(),
        }
    }
}

impl LayerSource for InMemory {
    type Rows = Array2<f32>;
    type Error = Refused;

    fn embedding(&self) -> &Array2<f32> {
        &self.parts.embedding
    }

    fn layers(&self) -> usize {
        self.parts.layers.len()
    }

    fn layer(&mut self, index: usize) -> Result<Layer, Refused> {
        self.asked.push(index);
        Ok(self.parts.layers[index].clone())
    }

    fn mixer(&self) -> &Mixer {
        &self.parts.mixer
    }

    fn head(&self) -> &Array2<f32> {
        &self.parts.head
    }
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

#[test]
fn logits_at_takes_each_layer_once_in_order_and_gives_the_logits_of_the_model() {
    let bytes = read("model.safetensors");
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let tokens: Array1<i64> = i64s(&file, "long.tokens");
    let tokens = tokens.to_vec();
    let whole = model(&file).logits(&tokens);
    let mut source = InMemory::new(parts(&file));
    let places = [39, 0, 20, 39];
    assert_eq!(
        logits_at(&mut source, &tokens, &places),
        Ok(whole.select(Axis(0), &places))
    );
    assert_eq!(source.asked, [0, 1, 2, 3, 4]);
}

/// The output of other experts, for the tests of the retry rows: far from that of the block, so that every state that a
/// retry row reads has other values in the retry rows.
fn others(layer: &Layer, x: ArrayView2<'_, f32>) -> Array2<f32> {
    layer.moe.forward(x) * -2.0 + 0.5
}

#[test]
fn a_retry_row_is_the_row_of_a_pass_in_which_only_that_token_uses_the_other_experts() {
    let bytes = read("model.safetensors");
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let mut source = InMemory::new(parts(&file));
    let [long, short] = ["long.tokens", "short.tokens"].map(|name| i64s::<Ix1>(&file, name).to_vec());
    let sequences = [&long[..], &short];

    let mut places = Vec::new();
    let found = vectors_with_retry(&mut source, &sequences, |place, layer, x| {
        places.push(place);
        Ok(if place.retry {
            others(layer, x)
        } else {
            layer.moe.forward(x)
        })
    })
    .unwrap();
    assert_eq!(source.asked, [0, 1, 2, 3, 4]);
    let place = |layer, sequence, retry| Place { layer, sequence, retry };
    assert_eq!(
        places[..5],
        [
            place(0, 0, false),
            place(0, 0, true),
            place(0, 1, false),
            place(0, 1, true),
            place(1, 0, false),
        ]
    );

    let usual = vectors(&mut source, &sequences, |_, layer, x| Ok(layer.moe.forward(x))).unwrap();
    for ((tokens, [main, retry]), usual) in sequences.iter().zip(&found).zip(&usual) {
        assert_eq!(main, usual);
        for token in 0..tokens.len() {
            let alone = vectors(&mut source, &[tokens], |_, layer, x| {
                let mut output = layer.moe.forward(x);
                output.row_mut(token).assign(&others(layer, x).row(token));
                Ok(output)
            })
            .unwrap();
            assert_eq!(
                retry.row(token),
                alone[0].row(token),
                "token {token} of {}",
                tokens.len()
            );
            assert_ne!(retry.row(token), main.row(token), "token {token} of {}", tokens.len());
        }
    }
}

#[test]
fn retry_rows_with_the_same_experts_are_the_main_rows() {
    let bytes = read("model.safetensors");
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let mut source = InMemory::new(parts(&file));
    // Longer than a block of rows that a core computes.
    let tokens: Vec<i64> = (0..300).map(|token| token * 7 % 64).collect();
    let found = vectors_with_retry(&mut source, &[&tokens], |_, layer, x| Ok(layer.moe.forward(x))).unwrap();
    let [main, retry] = &found[0];
    assert_eq!(main, retry);
}

#[test]
fn logits_at_refuses_parts_that_do_not_fit() {
    let bytes = read("model.safetensors");
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let refused = |change: &dyn Fn(&mut ModelParts)| {
        let mut parts = parts(&file);
        change(&mut parts);
        let mut source = InMemory::new(parts);
        let result = logits_at(&mut source, &[3, 4], &[1]);
        (result.unwrap_err().0, source.asked)
    };
    let hidden = |layer, part, found| ModelError::Hidden {
        layer,
        part,
        expected: 16,
        found,
    };

    for shape in [(0, 16), (64, 0)] {
        let error = refused(&|parts| parts.embedding = Array2::zeros(shape));
        assert_eq!(error, (ModelError::NoEmbedding, vec![]));
    }
    let error = refused(&|parts| parts.head = Array2::zeros((64, 15)));
    assert_eq!(error, (hidden(None, "output head", 15), vec![]));
    let narrow = || MixerWeights {
        norm: Array1::zeros(32),
        down: Array2::zeros((4, 32)),
        up: Array2::zeros((32, 4)),
    };
    let config = GatedResidualConfig {
        branches: BRANCHES,
        norm_eps: NORM_EPS,
    };
    let error = refused(&|parts| parts.mixer = Mixer::new(narrow(), config).unwrap());
    assert_eq!(error, (hidden(None, "mixer", 8), vec![]));

    // A layer is checked when it comes, so the layers before it have run.
    let error = refused(&|parts| {
        parts.layers[3].attention_residual = GatedResidual::new(narrow(), Array2::zeros((4, 32)), config).unwrap();
    });
    assert_eq!(
        error,
        (hidden(Some(3), "gated residual of the attention", 8), vec![0, 1, 2, 3])
    );
    let error = refused(&|parts| {
        let weights = MixerWeights {
            norm: Array1::zeros(32),
            down: Array2::zeros((4, 32)),
            up: Array2::zeros((32, 4)),
        };
        let config = GatedResidualConfig {
            branches: 2,
            norm_eps: NORM_EPS,
        };
        parts.layers[1].moe_residual = GatedResidual::new(weights, Array2::zeros((2, 32)), config).unwrap();
    });
    let expected = ModelError::Branches {
        layer: 1,
        part: "gated residual of the mixture of experts",
        expected: 4,
        found: 2,
    };
    assert_eq!(error, (expected, vec![0, 1]));
}
