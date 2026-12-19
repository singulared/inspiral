//! The values of the bytes of a tensor.

use half::{bf16, f16};
use safetensors::Dtype;

use crate::error::LoaderError;

/// The values of `bytes`, which hold values of type `dtype`, as `f32`. It takes `F32`, `BF16` and `F16`. Each value of
/// the two smaller types is also a value of `f32`, so the conversion is exact.
pub fn f32s(dtype: Dtype, bytes: &[u8]) -> Result<Vec<f32>, LoaderError> {
    match dtype {
        Dtype::F32 => Ok(values::<4>(dtype, bytes)?
            .iter()
            .map(|&value| f32::from_le_bytes(value))
            .collect()),
        Dtype::BF16 => Ok(values::<2>(dtype, bytes)?
            .iter()
            .map(|&value| bf16::from_le_bytes(value).to_f32())
            .collect()),
        Dtype::F16 => Ok(values::<2>(dtype, bytes)?
            .iter()
            .map(|&value| f16::from_le_bytes(value).to_f32())
            .collect()),
        _ => Err(LoaderError::Convert { dtype, to: "f32" }),
    }
}

/// The values of `bytes`, which hold values of type `dtype`, as `i64`. It takes `I64`.
pub fn i64s(dtype: Dtype, bytes: &[u8]) -> Result<Vec<i64>, LoaderError> {
    match dtype {
        Dtype::I64 => Ok(values::<8>(dtype, bytes)?
            .iter()
            .map(|&value| i64::from_le_bytes(value))
            .collect()),
        _ => Err(LoaderError::Convert { dtype, to: "i64" }),
    }
}

/// `bytes` as values of `N` bytes each.
fn values<const N: usize>(dtype: Dtype, bytes: &[u8]) -> Result<&[[u8; N]], LoaderError> {
    match bytes.as_chunks::<N>() {
        (values, []) => Ok(values),
        _ => Err(LoaderError::Bytes {
            dtype,
            len: bytes.len(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_f16_and_f32_convert_exactly() {
        let bf16: Vec<u8> = [0x3f80u16, 0xc020, 0x0000, 0x8000, 0x7f80, 0x0001]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let values = f32s(Dtype::BF16, &bf16).unwrap();
        assert_eq!(values[..5], [1.0, -2.5, 0.0, -0.0, f32::INFINITY]);
        assert!(values[2].is_sign_positive() && values[3].is_sign_negative());
        // The smallest positive bf16 value, a subnormal number.
        assert_eq!(values[5].to_bits(), 0x0001_0000);

        let f16: Vec<u8> = [0x3c00u16, 0xc100, 0x8000, 0x7bff, 0x7c00, 0x0001]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let values = f32s(Dtype::F16, &f16).unwrap();
        // The last one is the smallest positive f16 value, a subnormal number.
        assert_eq!(values, [1.0, -2.5, -0.0, 65504.0, f32::INFINITY, 2.0_f32.powi(-24)]);
        assert!(values[2].is_sign_negative());

        let f32: Vec<u8> = [1.5f32, -0.125, f32::MAX]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        assert_eq!(f32s(Dtype::F32, &f32).unwrap(), [1.5, -0.125, f32::MAX]);
    }

    #[test]
    fn i64_converts() {
        let bytes: Vec<u8> = [-1i64, 0, i64::MAX]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        assert_eq!(i64s(Dtype::I64, &bytes).unwrap(), [-1, 0, i64::MAX]);
    }

    #[test]
    fn refuses_other_types_and_partial_values() {
        assert!(matches!(
            f32s(Dtype::I16, &[0, 0]),
            Err(LoaderError::Convert {
                dtype: Dtype::I16,
                to: "f32"
            })
        ));
        assert!(matches!(
            i64s(Dtype::F32, &[0; 8]),
            Err(LoaderError::Convert {
                dtype: Dtype::F32,
                to: "i64"
            })
        ));
        assert!(matches!(
            f32s(Dtype::BF16, &[0; 3]),
            Err(LoaderError::Bytes {
                dtype: Dtype::BF16,
                len: 3
            })
        ));
        assert!(matches!(
            i64s(Dtype::I64, &[0; 12]),
            Err(LoaderError::Bytes {
                dtype: Dtype::I64,
                len: 12
            })
        ));
        assert_eq!(f32s(Dtype::F32, &[]).unwrap(), Vec::<f32>::new());
    }
}
