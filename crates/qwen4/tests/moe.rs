//! The MoE block against the outputs of Hugging Face transformers (fixtures from `oracle/moe.py`).

use std::fs;
use std::path::Path;

use inspiral_qwen4::moe::{Moe, MoeWeights};
use ndarray::{Array, Array2, ArrayD, Axis, Dimension, IxDyn};
use safetensors::{Dtype, SafeTensors};

fn f32s<D: Dimension>(file: &SafeTensors<'_>, name: &str) -> Array<f32, D> {
    let tensor = file.tensor(name).unwrap();
    assert_eq!(tensor.dtype(), Dtype::F32, "{name}");
    let values = tensor
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&bytes| f32::from_le_bytes(bytes))
        .collect();
    ArrayD::from_shape_vec(IxDyn(tensor.shape()), values)
        .unwrap()
        .into_dimensionality()
        .unwrap()
}

fn indices(file: &SafeTensors<'_>, name: &str) -> Array2<usize> {
    let tensor = file.tensor(name).unwrap();
    assert_eq!(tensor.dtype(), Dtype::I64, "{name}");
    let values = tensor
        .data()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&bytes| i64::from_le_bytes(bytes) as usize)
        .collect();
    Array2::from_shape_vec((tensor.shape()[0], tensor.shape()[1]), values).unwrap()
}

fn max_abs(values: &Array2<f32>) -> f32 {
    values.iter().fold(0.0, |max, value| max.max(value.abs()))
}

fn check(fixture: &str) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(fixture);
    let bytes = fs::read(path).unwrap();
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let shared_scale: Array2<f32> = f32s(&file, "shared_expert_gate.weight");
    assert_eq!(shared_scale.nrows(), 1, "{fixture}: shared_expert_gate.weight");
    let weights = MoeWeights {
        router: f32s(&file, "gate.weight"),
        gate_up: f32s(&file, "experts.gate_up_proj"),
        down: f32s(&file, "experts.down_proj"),
        shared_gate: f32s(&file, "shared_expert.gate_proj.weight"),
        shared_up: f32s(&file, "shared_expert.up_proj.weight"),
        shared_down: f32s(&file, "shared_expert.down_proj.weight"),
        shared_scale: shared_scale.index_axis_move(Axis(0), 0),
    };
    let expected_indices = indices(&file, "router.indices");
    let expected_weights: Array2<f32> = f32s(&file, "router.weights");
    let x: Array2<f32> = f32s(&file, "x");
    let expected: Array2<f32> = f32s(&file, "y");

    let moe = Moe::new(weights, expected_indices.ncols()).unwrap();
    let routing = moe.route(x.view());
    assert_eq!(routing.indices, expected_indices, "{fixture}: the chosen experts");
    let weight_error = max_abs(&(&routing.weights - &expected_weights));
    assert!(
        weight_error <= 1e-5,
        "{fixture}: the routing weights differ by {weight_error}"
    );

    let error = max_abs(&(moe.forward(x.view()) - &expected));
    let scale = max_abs(&expected);
    assert!(
        error <= 1e-5 * scale,
        "{fixture}: the output differs by {error} at scale {scale}"
    );
}

#[test]
fn matches_transformers_with_8_experts() {
    check("moe_a.safetensors");
}

#[test]
fn matches_transformers_with_16_experts_and_unequal_sizes() {
    check("moe_b.safetensors");
}

#[test]
fn matches_transformers_with_one_expert_for_each_token() {
    check("moe_c.safetensors");
}

#[test]
fn matches_transformers_when_every_expert_is_chosen() {
    check("moe_d.safetensors");
}
