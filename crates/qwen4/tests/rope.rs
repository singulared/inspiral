//! The rotation against the cosines and sines of Hugging Face transformers (fixture from
//! `oracle/sparse_attention.py`), with the published model's sizes and positions up to its largest.

mod common;

use common::{f32s, read};
use inspiral_qwen4::rope::Rope;
use ndarray::Array2;
use safetensors::{Dtype, SafeTensors};

#[test]
fn matches_transformers_up_to_the_largest_position() {
    let bytes = read("rope.safetensors");
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let positions = file.tensor("positions").unwrap();
    assert_eq!(positions.dtype(), Dtype::I64);
    let positions = positions
        .data()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&bytes| i64::from_le_bytes(bytes) as usize);
    let cos: Array2<f32> = f32s(&file, "cos");
    let sin: Array2<f32> = f32s(&file, "sin");

    let pairs = cos.ncols() / 2;
    let rope = Rope::new(pairs, 1e7);
    for (row, position) in positions.enumerate() {
        // A pair that starts at (1, 0) turns to (cos, sin).
        let mut values = vec![0.0; 2 * pairs];
        values[..pairs].fill(1.0);
        rope.rotate(&mut values, position);
        for pair in 0..pairs {
            let error = (values[pair] - cos[[row, pair]])
                .abs()
                .max((values[pairs + pair] - sin[[row, pair]]).abs());
            assert!(
                error <= 2e-6,
                "position {position}, pair {pair}: the rotation differs by {error}"
            );
        }
    }
}
