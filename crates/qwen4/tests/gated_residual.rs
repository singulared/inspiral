//! The gated residual against the outputs of Hugging Face transformers (fixtures from `oracle/gated_residual.py`).

mod common;

use common::{f32s, max_abs, read};
use inspiral_qwen4::gated_residual::{BlockInput, GatedResidual, GatedResidualConfig, Mixer, MixerWeights, spread};
use ndarray::Array2;
use safetensors::SafeTensors;

fn assert_close(fixture: &str, what: &str, found: &Array2<f32>, expected: &Array2<f32>) {
    assert_eq!(found.dim(), expected.dim(), "{fixture}: the shape of {what}");
    let error = max_abs(&(found - expected));
    let scale = max_abs(expected);
    assert!(
        error <= 1e-5 * scale,
        "{fixture}: {what} differs by {error} at scale {scale}"
    );
}

fn mixer_weights(file: &SafeTensors<'_>, prefix: &str) -> MixerWeights {
    MixerWeights {
        norm: f32s(file, &format!("{prefix}.hc_norm.weight")),
        down: f32s(file, &format!("{prefix}.input_mix_weight_down.weight")),
        up: f32s(file, &format!("{prefix}.input_mix_weight_up.weight")),
    }
}

fn check(fixture: &str, config: GatedResidualConfig) {
    let bytes = read(fixture);
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let tensor = |name| -> Array2<f32> { f32s(&file, name) };

    // The stream of the first layer. transformers copies the embedding, so the two are equal bit for bit.
    assert_eq!(
        spread(tensor("embedding").view(), config.branches),
        tensor("start"),
        "{fixture}"
    );

    let inject_weight = tensor("residual.block_inject_weight.weight");
    let residual = GatedResidual::new(mixer_weights(&file, "residual"), inject_weight, config).unwrap();
    let stream = tensor("stream");
    let found = residual.read(stream.view());
    assert_close(fixture, "the block's input", &found.input, &tensor("input"));
    assert_close(
        fixture,
        "the scales of the block's output",
        &found.scales,
        &tensor("inject"),
    );

    // The stream after the block. With the scales of transformers it is equal bit for bit, because each value
    // is one multiplication and one addition.
    let output = tensor("output");
    let from_transformers = BlockInput {
        input: found.input.clone(),
        scales: tensor("inject"),
    };
    let mut next = stream.clone();
    from_transformers.add_output(&mut next, output.view());
    assert_eq!(next, tensor("next"), "{fixture}: the stream after the block");
    let mut next = stream;
    found.add_output(&mut next, output.view());
    assert_close(
        fixture,
        "the stream after the block, with the reference's scales",
        &next,
        &tensor("next"),
    );

    let mixer = Mixer::new(mixer_weights(&file, "mixer"), config).unwrap();
    let mixed = mixer.forward(tensor("mixer_stream").view());
    assert_close(fixture, "the mixer's output", &mixed, &tensor("mixer_output"));
}

#[test]
fn matches_transformers_with_four_branches() {
    let config = GatedResidualConfig {
        branches: 4,
        norm_eps: 1e-6,
    };
    check("gated_residual_a.safetensors", config);
}

#[test]
fn matches_transformers_with_two_branches_and_a_rank_of_5() {
    let config = GatedResidualConfig {
        branches: 2,
        norm_eps: 1e-6,
    };
    check("gated_residual_b.safetensors", config);
}

#[test]
fn matches_transformers_on_a_small_stream_with_a_large_epsilon() {
    let config = GatedResidualConfig {
        branches: 3,
        norm_eps: 1e-3,
    };
    check("gated_residual_c.safetensors", config);
}

#[test]
fn matches_transformers_on_one_token() {
    let config = GatedResidualConfig {
        branches: 4,
        norm_eps: 1e-6,
    };
    check("gated_residual_d.safetensors", config);
}
