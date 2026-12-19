//! The codebook `mul1`: the value of each state.

use std::sync::LazyLock;

use half::f16;

/// The number of states of 16 bits.
pub const STATES: usize = 1 << 16;

const MULTIPLIER: u32 = 0x83DC_D12D;

/// The values of all the states, each the exact value of an `f16`.
static VALUES: LazyLock<Box<[f32; STATES]>> = LazyLock::new(|| {
    let values: Box<[f32]> = (0..=u16::MAX).map(value).collect();
    values.try_into().expect("there is one value for each state")
});

/// The values of all the states, by state.
pub fn values() -> &'static [f32; STATES] {
    &VALUES
}

/// The value of one state: the sum of the four bytes of a product, moved to a mean near 0 and a deviation near 1.
fn value(state: u16) -> f32 {
    let slope = f16::from_bits(0x1EEE).to_f32();
    let offset = f16::from_bits(0xC931).to_f32();
    let sum: u16 = u32::from(state)
        .wrapping_mul(MULTIPLIER)
        .to_le_bytes()
        .into_iter()
        .map(u16::from)
        .sum();
    // ExLlamaV3 computes this with one `f16` multiply-add, which rounds once. The product and the sum are exact in
    // `f32`: they need 22 bits and 20 bits at most. So the only rounding here is the one to `f16` too.
    f16::from_f32(f32::from(1024 + sum) * slope + offset).to_f32()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use half::f16;

    use super::{STATES, values};

    #[test]
    fn the_values_are_finite_f16_values_and_never_zero() {
        let values = values();
        assert_eq!(values.len(), STATES);
        for value in values {
            assert_eq!(f16::from_f32(*value).to_f32(), *value);
            assert!(value.is_normal(), "{value}");
        }
        let distinct: BTreeSet<u32> = values.iter().map(|value| value.to_bits()).collect();
        assert_eq!(distinct.len(), 913);
    }

    #[test]
    fn the_multiply_add_rounds_once() {
        // The same sum in f64, where every step is exact by a wide margin, and one rounding to f16.
        let slope = f16::from_bits(0x1EEE).to_f64();
        let offset = f16::from_bits(0xC931).to_f64();
        for (state, value) in (0u32..).zip(values()) {
            let product = state.wrapping_mul(0x83DC_D12D);
            let sum: u32 = (0..4).map(|byte| (product >> (8 * byte)) & 0xFF).sum();
            let expected = f16::from_f64(f64::from(1024 + sum) * slope + offset);
            assert_eq!(expected.to_f32(), *value, "state {state}");
        }
    }
}
