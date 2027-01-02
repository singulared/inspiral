//! The rotary position embedding of the sparse attention and its indexer.
//!
//! The first `2 * pairs` values of a vector rotate; the rest stay as they are. Value `i` and value `pairs + i` make
//! a pair `(a, b)`, which turns by the angle `position / base^(i / pairs)` to
//! `(a cos - b sin, b cos + a sin)`.
//!
//! The angle is computed in `f32`, as transformers computes it. At a position near a million, the last bit of a
//! rate moves the angle by some hundredths, so the rates must be the same `f32` values as in transformers. The
//! rates here are equal to them for the published model's sizes; a test compares them at large positions.
//!
//! A token of text has one position, its number in the sequence from 0. The positions of image and video tokens
//! have three parts in the model; the reference does not have them.

/// The rotation of the first `2 * pairs` values of a vector.
#[derive(Debug, Clone, PartialEq)]
pub struct Rope {
    rates: Vec<f32>,
}

impl Rope {
    /// Makes the rotation of `pairs` pairs with the base `base` (`rope_theta` in the configuration).
    ///
    /// In the model, `2 * pairs` is the size of an attention head times `partial_rotary_factor`. The reference
    /// does not have the case where this product is odd.
    ///
    /// # Panics
    ///
    /// Panics if `base` is not finite and above 0.
    pub fn new(pairs: usize, base: f32) -> Self {
        assert!(
            base.is_finite() && base > 0.0,
            "the base {base} is not finite and above 0"
        );
        let rates = (0..pairs)
            .map(|pair| 1.0 / base.powf(pair as f32 / pairs as f32))
            .collect();
        Self { rates }
    }

    /// The number of values that rotate.
    pub fn dims(&self) -> usize {
        2 * self.rates.len()
    }

    /// The rate of each pair: its angle at position 1.
    pub fn rates(&self) -> &[f32] {
        &self.rates
    }

    /// Rotates the first [`Rope::dims`] values of `values` for a token at `position`.
    ///
    /// # Panics
    ///
    /// Panics if `values` is shorter than [`Rope::dims`].
    pub fn rotate(&self, values: &mut [f32], position: usize) {
        assert!(
            values.len() >= self.dims(),
            "the values are fewer than those that rotate"
        );
        let (first, rest) = values.split_at_mut(self.rates.len());
        for ((a, b), rate) in first.iter_mut().zip(rest).zip(&self.rates) {
            let (sin, cos) = (position as f32 * rate).sin_cos();
            (*a, *b) = (*a * cos - *b * sin, *b * cos + *a * sin);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::panic::catch_unwind;

    use super::Rope;

    #[test]
    fn the_first_pair_turns_by_the_position_and_the_rest_stays() {
        // Two pairs with rates 1 and 1/4, in a vector of five values.
        let rope = Rope::new(2, 16.0);
        assert_eq!(rope.dims(), 4);
        assert_eq!(rope.rates(), [1.0, 0.25]);
        let mut values = [1.0, 1.0, 0.0, 0.0, 7.0];
        rope.rotate(&mut values, 2);
        let expected = [2.0f32.cos(), 0.5f32.cos(), 2.0f32.sin(), 0.5f32.sin(), 7.0];
        for (value, expected) in values.iter().zip(expected) {
            assert!((value - expected).abs() < 1e-6, "{values:?}");
        }
    }

    #[test]
    fn the_second_value_of_a_pair_turns_towards_minus_the_first() {
        // One pair has the rate 1, so the angle is the position.
        let rope = Rope::new(1, 10000.0);
        let mut values = [0.0, 1.0];
        rope.rotate(&mut values, 1);
        assert!((values[0] + 1.0f32.sin()).abs() < 1e-6, "{values:?}");
        assert!((values[1] - 1.0f32.cos()).abs() < 1e-6, "{values:?}");
    }

    #[test]
    #[should_panic(expected = "fewer than those that rotate")]
    fn rotate_refuses_too_few_values() {
        Rope::new(2, 100.0).rotate(&mut [1.0, 2.0, 3.0], 1);
    }

    #[test]
    fn a_base_that_is_not_finite_and_above_0_is_refused() {
        for base in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(catch_unwind(|| Rope::new(2, base)).is_err(), "{base}");
        }
    }

    #[test]
    fn position_0_and_no_pairs_change_nothing() {
        let mut values = [3.0, -4.0];
        Rope::new(1, 100.0).rotate(&mut values, 0);
        assert_eq!(values, [3.0, -4.0]);
        Rope::new(0, 100.0).rotate(&mut values, 5);
        assert_eq!(values, [3.0, -4.0]);
    }
}
