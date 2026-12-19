//! The decoder against two decoders in PyTorch (fixtures from `oracle/exl3.py`).

use std::fs;
use std::path::Path;

use half::f16;
use inspiral_exl3::{Embedding, Linear, Rate, Rings};
use ndarray::{Array2, s};
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};

fn read(name: &str) -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name);
    fs::read(path).unwrap()
}

/// The values of a tensor of `f16` or `f32`.
fn values(tensor: &TensorView<'_>) -> Vec<f32> {
    let bytes = tensor.data();
    match tensor.dtype() {
        Dtype::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&value| f16::from_le_bytes(value).to_f32())
            .collect(),
        Dtype::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&value| f32::from_le_bytes(value))
            .collect(),
        dtype => panic!("a tensor of {dtype:?}"),
    }
}

fn matrix(file: &SafeTensors<'_>, name: &str) -> Array2<f32> {
    let tensor = file.tensor(name).unwrap();
    let &[rows, columns] = tensor.shape() else {
        panic!("`{name}` is not a matrix");
    };
    Array2::from_shape_vec((rows, columns), values(&tensor)).unwrap()
}

/// The bytes and the shape of a `trellis`.
fn trellis<'a, const N: usize>(file: &SafeTensors<'a>, name: &str) -> (&'a [u8], [usize; N]) {
    let tensor = file.tensor(name).unwrap();
    assert_eq!(tensor.dtype(), Dtype::I16, "{name}");
    (tensor.data(), tensor.shape().try_into().unwrap())
}

/// Checks that `found` is `expected` within `tolerance` times the largest absolute value of `expected`.
fn assert_close(what: &str, found: &Array2<f32>, expected: &Array2<f32>, tolerance: f32) {
    assert_eq!(found.dim(), expected.dim(), "the shape of {what}");
    let scale = expected.iter().fold(0.0_f32, |max, value| max.max(value.abs()));
    for ((place, found), expected) in found.indexed_iter().zip(expected) {
        // A NaN fails here.
        assert!(
            (found - expected).abs() <= tolerance * scale,
            "{what} at {place:?}: {found}, not {expected}, at scale {scale}"
        );
    }
}

#[test]
fn every_rate_gives_the_values_of_the_codebook_bit_for_bit() {
    let bytes = read("linear.safetensors");
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let ones = [1.0; 128];
    for name in ["1", "1.5", "2", "2.5", "3", "3.5", "4", "5", "6", "7", "8"] {
        let (trellis, shape) = trellis(&file, &format!("{name}.trellis"));
        let linear = Linear::new(trellis, shape, &ones, &ones).unwrap();
        assert_eq!(linear.rate().to_string(), name);
        assert_eq!(Rate::from_tile_words(shape[2]), Some(linear.rate()));
        assert_eq!(
            linear.rotated(),
            matrix(&file, &format!("{name}.rotated")),
            "rate {name}"
        );
    }
}

#[test]
fn a_layer_of_several_blocks_on_both_sides() {
    let bytes = read("linear.safetensors");
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let (trellis, shape) = trellis(&file, "layer.trellis");
    let suh = values(&file.tensor("layer.suh").unwrap());
    let svh = values(&file.tensor("layer.svh").unwrap());
    let linear = Linear::new(trellis, shape, &suh, &svh).unwrap();
    assert_eq!((linear.inputs(), linear.outputs()), (256, 384));
    assert_eq!(linear.rotated(), matrix(&file, "layer.rotated"));

    let weight = linear.weight();
    assert_close("the weight", &weight, &matrix(&file, "layer.weight"), 1e-6);
    // The output whose scale is zero.
    assert!(weight.row(5).iter().all(|&value| value == 0.0));

    for outputs in [0..128, 128..256, 128..384, 0..384, 128..128] {
        assert_eq!(linear.weight_of(outputs.clone()), weight.slice(s![outputs, ..]));
    }
}

#[test]
fn the_rows_of_an_ngram_table_at_every_rate() {
    let bytes = read("rows.safetensors");
    let file = SafeTensors::deserialize(&bytes).unwrap();
    for bits in 1..=8 {
        let (trellis, [_, words]) = trellis(&file, &format!("ngram.{bits}.trellis"));
        let rings = Rings::new(128, words).unwrap();
        assert_eq!(rings.bits(), bits);
        // Both multiply an `f16` by an `f16`, which is exact in `f32`.
        assert_eq!(
            rings.decode(trellis),
            matrix(&file, &format!("ngram.{bits}.rows")),
            "rate {bits}"
        );
    }
}

#[test]
fn the_rows_of_an_embedding() {
    let bytes = read("rows.safetensors");
    let file = SafeTensors::deserialize(&bytes).unwrap();
    for (name, width, bits) in [("whole", 512, 6), ("filled", 300, 3)] {
        let (trellis, [rows, words]) = trellis(&file, &format!("{name}.trellis"));
        let signs = matrix(&file, &format!("{name}.signs"));
        let embedding = Embedding::new(signs, words, width).unwrap();
        assert_eq!(embedding.bits(), bits);
        assert_eq!(embedding.bytes() * rows, trellis.len());

        let expected = matrix(&file, &format!("{name}.rows"));
        let found = embedding.rows(trellis);
        assert_close(name, &found, &expected, 1e-6);
        // A row does not depend on the others.
        let second = embedding.rows(&trellis[embedding.bytes()..2 * embedding.bytes()]);
        assert_eq!(second, found.slice(s![1..2, ..]), "{name}");
    }
}
