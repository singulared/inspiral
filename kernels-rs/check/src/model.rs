//! The EXL3 kernels on the CPU, with the same roundings to f16.
//!
//! [`fold`] does each operation of the kernel in the same order and precision, so the results are equal bit for bit.
//! [`linear`] does the same up to the activations in f16. The kernel then adds in f32 in an order of its own, and the
//! model adds in f64, so there the results are close, not equal.

use std::array;
use std::ops::{Add, Sub};

use half::f16;
use inspiral_exl3::{BLOCK, Linear};

const SCALE: f32 = 1.0 / BLOCK as f32;
/// 1/√128, the number that the kernel has.
const ROOT: f32 = 0.088_388_346;

/// The Hadamard transform of a block, not normalised.
fn hadamard<T: Copy + Add<Output = T> + Sub<Output = T>>(values: &mut [T; BLOCK]) {
    stages(values);
}

/// The Hadamard transform of 2^n values, stage by stage from neighbours to halves, as in the kernels.
fn stages<T: Copy + Add<Output = T> + Sub<Output = T>>(values: &mut [T]) {
    let mut half = 1;
    while half < values.len() {
        for pair in values.chunks_exact_mut(2 * half) {
            let (low, high) = pair.split_at_mut(half);
            for (low, high) in low.iter_mut().zip(high) {
                (*low, *high) = (*low + *high, *low - *high);
            }
        }
        half *= 2;
    }
}

/// `value` in f16, rounded once, to nearest and ties to even. `f16::from_f64` can go through f32, which rounds twice.
///
/// The kernels write a product or a sum in f32 and then a conversion to f16. The compiler makes both one instruction,
/// `v_fma_mixlo_f16`, which rounds the exact result once. For a product it adds +0, so a product of zero is +0. In f64
/// a product of two `f32` is exact, and so is a sum of two that are not more than 2^29 apart.
fn round(value: f64) -> f16 {
    if !value.is_normal() {
        return f16::from_f64(value);
    }
    // The weight of the last bit of the result: 11 bits, or fewer below the smallest normal value, 2^-14.
    let exponent = ((value.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let last = 2.0_f64.powi(exponent.max(-14) - 10);
    f16::from_f64((value / last).round_ties_even() * last)
}

/// The weight with its rotations folded in, as `exl3_fold2` writes it: `[outputs][inputs]`, the bits of f16.
pub fn fold(layer: &Linear<'_>, suh: &[f32], svh: &[f32]) -> Vec<u16> {
    let rotated = layer.rotated();
    let (inputs, outputs) = rotated.dim();
    let mut weight = vec![0; inputs * outputs];
    for first_output in (0..outputs).step_by(BLOCK) {
        for first_input in (0..inputs).step_by(BLOCK) {
            let mut block = vec![[0.0_f32; BLOCK]; BLOCK];
            for input in 0..BLOCK {
                let mut column: [f32; BLOCK] =
                    array::from_fn(|output| rotated[[first_input + input, first_output + output]]);
                // The last stage is one instruction with the conversion.
                let (low, high) = column.split_at_mut(BLOCK / 2);
                stages(low);
                stages(high);
                for (output, (&low, &high)) in low.iter().zip(&*high).enumerate() {
                    let (low, high) = (f64::from(low), f64::from(high));
                    block[output][input] = round(low + high).to_f32();
                    block[output + BLOCK / 2][input] = round(low - high).to_f32();
                }
            }
            for (output, row) in block.iter_mut().enumerate() {
                hadamard(row);
                let output = first_output + output;
                for (input, &value) in row.iter().enumerate() {
                    let input = first_input + input;
                    let value = value * (suh[input] * SCALE);
                    weight[output * inputs + input] = round(f64::from(value) * f64::from(svh[output]) + 0.0).to_bits();
                }
            }
        }
    }
    weight
}

/// `y` for each row of `x`, as `exl3_linear_r*` gives it, apart from the rounding of the sums.
pub fn linear(layer: &Linear<'_>, suh: &[f32], svh: &[f32], x: &[f32]) -> Vec<f64> {
    let rotated = layer.rotated();
    let (inputs, outputs) = rotated.dim();
    let mut y = Vec::with_capacity(x.len() / inputs * outputs);
    for row in x.chunks_exact(inputs) {
        let mut scaled: Vec<f32> = row.iter().zip(suh).map(|(x, scale)| x * scale).collect();
        scaled.as_chunks_mut().0.iter_mut().for_each(hadamard);
        let mut sums = vec![0.0_f64; outputs];
        for (value, weights) in scaled.iter().zip(rotated.rows()) {
            let value = round(f64::from(*value) * f64::from(ROOT) + 0.0).to_f64();
            for (sum, &weight) in sums.iter_mut().zip(weights) {
                *sum += value * f64::from(weight);
            }
        }
        sums.as_chunks_mut().0.iter_mut().for_each(hadamard);
        y.extend(
            sums.iter()
                .zip(svh)
                .map(|(sum, &scale)| sum / f64::from(BLOCK as u32).sqrt() * f64::from(scale)),
        );
    }
    y
}

#[cfg(test)]
mod tests {
    use super::{ROOT, fold, linear, round};
    use crate::cases::{Layer, RATES, distance};
    use half::f16;

    #[test]
    fn the_root_is_that_of_128() {
        assert_eq!(f64::from(ROOT), f64::from((1.0 / 128.0_f64.sqrt()) as f32));
    }

    #[test]
    fn a_value_is_rounded_once() {
        // Just above the middle of two values of f16. Rounded to f32 first, it would be the middle, and then 1.
        let middle = 1.0 + 2.0_f64.powi(-11);
        assert_eq!(round(middle + 2.0_f64.powi(-40)).to_f64(), 1.0 + 2.0_f64.powi(-10));
        assert_eq!(round(middle).to_f64(), 1.0);
        assert_eq!(round(-middle - 2.0_f64.powi(-40)).to_f64(), -1.0 - 2.0_f64.powi(-10));
        // The largest value below the normal ones, and half of the smallest.
        assert_eq!(round(1023.0 * 2.0_f64.powi(-24)).to_bits(), 1023);
        assert_eq!(round(2.0_f64.powi(-25)).to_bits(), 0);
        assert_eq!(round(1.5 * 2.0_f64.powi(-25)).to_bits(), 1);
    }

    #[test]
    fn the_fold_is_the_weight_of_the_reference() {
        for k in RATES {
            let layer = Layer::random(256, 128, k);
            let weight = layer.linear().weight();
            let scale = weight.iter().fold(0.0_f32, |max, value| max.max(value.abs()));
            for (&found, expected) in fold(&layer.linear(), &layer.suh, &layer.svh).iter().zip(&weight) {
                let error = (f16::from_bits(found).to_f32() - expected).abs();
                assert!(error <= 1e-3 * scale, "k = {k}: {error} at scale {scale}");
            }
        }
    }

    #[test]
    fn the_product_is_that_of_the_weight_of_the_reference() {
        for k in RATES {
            let layer = Layer::random(256, 128, k);
            let x = layer.activations(2);
            let weight = layer.linear().weight();
            let expected = x
                .as_chunks::<256>()
                .0
                .iter()
                .flat_map(|x| {
                    weight.rows().into_iter().map(move |row| {
                        row.iter()
                            .zip(x)
                            .map(|(&w, &x)| f64::from(w) * f64::from(x))
                            .sum::<f64>()
                    })
                })
                .collect::<Vec<_>>();
            let error = distance(&linear(&layer.linear(), &layer.suh, &layer.svh, &x), &expected);
            assert!(error <= 1e-3, "k = {k}: {error}");
        }
    }
}
