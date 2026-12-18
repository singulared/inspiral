//! Helpers that the fixture tests share.

// Each test crate compiles this module, and not every one uses every helper.
#![allow(dead_code)]

pub mod parts;

use std::fs;
use std::path::Path;

use ndarray::{Array, Array2, ArrayD, Dimension, IxDyn};
use safetensors::{Dtype, SafeTensors};

/// The bytes of a file in `tests/fixtures`.
pub fn read(name: &str) -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name);
    fs::read(path).unwrap()
}

/// An `f32` tensor of a fixture, with the number of dimensions that the caller names.
pub fn f32s<D: Dimension>(file: &SafeTensors<'_>, name: &str) -> Array<f32, D> {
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

/// An `i64` tensor of a fixture, with the number of dimensions that the caller names.
pub fn i64s<D: Dimension>(file: &SafeTensors<'_>, name: &str) -> Array<i64, D> {
    let tensor = file.tensor(name).unwrap();
    assert_eq!(tensor.dtype(), Dtype::I64, "{name}");
    let values = tensor
        .data()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&bytes| i64::from_le_bytes(bytes))
        .collect();
    ArrayD::from_shape_vec(IxDyn(tensor.shape()), values)
        .unwrap()
        .into_dimensionality()
        .unwrap()
}

/// Checks that `found` is `expected` within `tolerance` times the largest absolute value of `expected`.
pub fn assert_close(what: &str, found: &Array2<f32>, expected: &Array2<f32>, tolerance: f32) {
    assert_eq!(found.dim(), expected.dim(), "the shape of {what}");
    let error = max_abs(&(found - expected));
    let scale = max_abs(expected);
    assert!(error <= tolerance * scale, "{what} differs by {error} at scale {scale}");
}

/// The largest absolute value, or NaN if a value is NaN, so that a comparison with the result fails.
pub fn max_abs(values: &Array2<f32>) -> f32 {
    values.iter().fold(0.0, |max: f32, value| {
        if value.is_nan() || max.is_nan() {
            f32::NAN
        } else {
            max.max(value.abs())
        }
    })
}
