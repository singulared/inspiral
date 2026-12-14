//! Gated DeltaNet against the outputs of Hugging Face transformers (fixtures from `oracle/gated_delta_net.py`).

mod common;

use common::{f32s, max_abs, read};
use inspiral_qwen4::gated_delta_net::{GatedDeltaNet, GatedDeltaNetConfig, GatedDeltaNetWeights, OutputGate};
use ndarray::{Array2, Array3, Axis};
use safetensors::SafeTensors;

fn check(fixture: &str, config: GatedDeltaNetConfig) {
    let bytes = read(fixture);
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let conv: Array3<f32> = f32s(&file, "conv1d.weight");
    assert_eq!(conv.dim().1, 1, "{fixture}: conv1d.weight");
    let weights = GatedDeltaNetWeights {
        qkv: f32s(&file, "in_proj_qkv.weight"),
        conv: conv.index_axis_move(Axis(1), 0),
        z: f32s(&file, "in_proj_z.weight"),
        a: f32s(&file, "in_proj_a.weight"),
        b: f32s(&file, "in_proj_b.weight"),
        a_log: f32s(&file, "A_log"),
        dt_bias: f32s(&file, "dt_bias"),
        norm: f32s(&file, "norm.weight"),
        out: f32s(&file, "out_proj.weight"),
    };
    let x: Array2<f32> = f32s(&file, "x");
    let expected: Array2<f32> = f32s(&file, "y");

    let layer = GatedDeltaNet::new(weights, config).unwrap();
    let error = max_abs(&(layer.forward(x.view()) - &expected));
    let scale = max_abs(&expected);
    assert!(
        error <= 1e-5 * scale,
        "{fixture}: the output differs by {error} at scale {scale}"
    );
}

#[test]
fn matches_transformers_with_the_sigmoid_gate() {
    let config = GatedDeltaNetConfig {
        key_heads: 2,
        norm_eps: 1e-6,
        output_gate: OutputGate::Sigmoid,
    };
    check("gated_delta_net_a.safetensors", config);
}

#[test]
fn matches_transformers_with_the_silu_gate_and_unequal_head_sizes() {
    let config = GatedDeltaNetConfig {
        key_heads: 3,
        norm_eps: 1e-6,
        output_gate: OutputGate::Silu,
    };
    check("gated_delta_net_b.safetensors", config);
}

#[test]
fn matches_transformers_on_small_inputs_with_a_large_epsilon() {
    let config = GatedDeltaNetConfig {
        key_heads: 2,
        norm_eps: 1e-3,
        output_gate: OutputGate::Sigmoid,
    };
    check("gated_delta_net_c.safetensors", config);
}

#[test]
fn matches_transformers_with_a_kernel_of_6_and_one_key_head() {
    let config = GatedDeltaNetConfig {
        key_heads: 1,
        norm_eps: 1e-6,
        output_gate: OutputGate::Sigmoid,
    };
    check("gated_delta_net_d.safetensors", config);
}

#[test]
fn matches_transformers_on_one_token() {
    let config = GatedDeltaNetConfig {
        key_heads: 2,
        norm_eps: 1e-6,
        output_gate: OutputGate::Sigmoid,
    };
    check("gated_delta_net_e.safetensors", config);
}
