//! The layers that the kernels are checked on.

use std::error::Error;

use inspiral_exl3::Linear;
use inspiral_loader::{Checkpoint, Span, f32s};
use ndarray::{Array2, ArrayView1};

/// The rates that the kernels have, in bits per value.
pub const RATES: [u32; 5] = [2, 3, 4, 5, 8];

/// A linear layer in the EXL3 format.
pub struct Layer {
    /// What it is, for the report.
    pub name: String,
    /// The bits per value.
    pub k: u32,
    /// The tiles, `[inputs / 16, outputs / 16, 16 k]`.
    pub trellis: Vec<u16>,
    /// The scale of each input.
    pub suh: Vec<f32>,
    /// The scale of each output.
    pub svh: Vec<f32>,
    bytes: Vec<u8>,
}

impl Layer {
    /// A layer of random bits: any bits are a valid layer.
    pub fn random(inputs: usize, outputs: usize, k: u32) -> Self {
        let mut random = Random(((inputs as u64) << 40) | ((outputs as u64) << 8) | u64::from(k));
        let words = inputs * outputs / 16 * k as usize;
        let bytes: Vec<u8> = (0..words).flat_map(|_| (random.next() as u16).to_le_bytes()).collect();
        let mut scales = |count| (0..count).map(|_| random.scale()).collect();
        let (mut suh, mut svh): (Vec<f32>, Vec<f32>) = (scales(inputs), scales(outputs));
        // A pack can have inputs and outputs that are not used.
        (suh[inputs / 2], svh[outputs / 2]) = (0.0, 0.0);
        Self::new(format!("random {inputs} x {outputs}"), k, bytes, suh, svh)
    }

    /// This layer with its trellis turned by `by` tiles and scales from `random`: another layer at little cost.
    pub fn turned(&self, by: usize, random: &mut Random) -> Self {
        let mut bytes = self.bytes.clone();
        bytes.rotate_left(by * 32 * self.k as usize);
        let mut scales = |count| (0..count).map(|_| random.scale()).collect();
        let (suh, svh) = (scales(self.suh.len()), scales(self.svh.len()));
        Self::new(self.name.clone(), self.k, bytes, suh, svh)
    }

    /// The layer `name` of a pack of ExLlamaV3.
    pub fn read(pack: &Checkpoint, name: &str) -> Result<Self, Box<dyn Error>> {
        let part = |part: &str| {
            let name = format!("{name}.{part}");
            pack.tensor(&name).ok_or_else(|| format!("the pack has no `{name}`"))
        };
        part("mul1")?;
        let (trellis, suh, svh) = (part("trellis")?, part("suh")?, part("svh")?);
        let bytes = pack
            .read(&[Span::whole(trellis), Span::whole(suh), Span::whole(svh)])?
            .wait()?;
        let part = |index| bytes.get(index).ok_or("a tensor was not read");
        let &[_, _, words] = trellis.shape() else {
            return Err(format!("the trellis of `{name}` does not have three dimensions").into());
        };
        let (suh, svh) = (f32s(suh.dtype(), part(1)?)?, f32s(svh.dtype(), part(2)?)?);
        if !words.is_multiple_of(16) {
            let rate = words as f32 / 16.0;
            return Err(
                format!("`{name}` has {rate} bits per value, and no kernel has a rate that is not whole").into(),
            );
        }
        let k = u32::try_from(words / 16)?;
        let shape = trellis.shape().try_into()?;
        let bytes = part(0)?.to_vec();
        Linear::new(&bytes, shape, &suh, &svh)?;
        Ok(Self::new(name.to_owned(), k, bytes, suh, svh))
    }

    fn new(name: String, k: u32, bytes: Vec<u8>, suh: Vec<f32>, svh: Vec<f32>) -> Self {
        let trellis = bytes
            .as_chunks()
            .0
            .iter()
            .map(|&word| u16::from_le_bytes(word))
            .collect();
        Self {
            name,
            k,
            trellis,
            suh,
            svh,
            bytes,
        }
    }

    /// The layer for the CPU decoder.
    ///
    /// # Panics
    ///
    /// Panics if the sizes are not those of a layer.
    pub fn linear(&self) -> Linear<'_> {
        let shape = [self.suh.len() / 16, self.svh.len() / 16, 16 * self.k as usize];
        Linear::new(&self.bytes, shape, &self.suh, &self.svh).expect("the sizes of a layer")
    }

    /// `rows` rows of activations, each input between -1 and 1.
    pub fn activations(&self, rows: usize) -> Vec<f32> {
        let mut random = Random(rows as u64 + 1);
        (0..rows * self.suh.len()).map(|_| random.signed()).collect()
    }
}

/// The largest difference of one value between two vectors, relative to the root mean square of `expected`.
pub fn largest(found: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(found.len(), expected.len());
    let mean = expected.iter().map(|value| value * value).sum::<f64>() / expected.len() as f64;
    let differences = found
        .iter()
        .zip(expected)
        .map(|(found, expected)| (found - expected).abs());
    // `max` would drop a NaN.
    differences.fold(
        0.0,
        |max: f64, value| if value.is_nan() { f64::INFINITY } else { max.max(value) },
    ) / mean.sqrt()
}

/// The distance between two vectors, relative to the length of `expected`.
pub fn distance(found: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(found.len(), expected.len());
    let error: f64 = found
        .iter()
        .zip(expected)
        .map(|(found, expected)| (found - expected).powi(2))
        .sum();
    (error / expected.iter().map(|value| value * value).sum::<f64>()).sqrt()
}

/// The largest distance of a row from the same row of `expected`.
pub fn furthest(found: &Array2<f32>, expected: &Array2<f32>) -> f64 {
    assert_eq!(found.dim(), expected.dim());
    let wide = |row: ArrayView1<'_, f32>| row.iter().map(|&value| f64::from(value)).collect::<Vec<_>>();
    let rows = found.rows().into_iter().zip(expected.rows());
    rows.map(|(found, expected)| distance(&wide(found), &wide(expected)))
        // `max` would drop a NaN.
        .fold(
            0.0,
            |max: f64, value| if value.is_nan() { f64::INFINITY } else { max.max(value) },
        )
}

/// Below this a value has few bits left, or is 0 on the device. The formula's value is then small as well.
const SMALL: f64 = 1e-36;

/// The difference relative to `expected`, or 0 if both are too small to have one.
pub fn relative(found: f32, expected: f64) -> f64 {
    let found = f64::from(found);
    if found.is_nan() {
        return f64::INFINITY;
    }
    if found.abs() <= SMALL && expected.abs() <= SMALL {
        return 0.0;
    }
    (found - expected).abs() / expected.abs()
}

/// The rows of `matrix`, one after another.
pub fn packed(matrix: &Array2<f32>) -> Vec<f32> {
    matrix.iter().copied().collect()
}

/// SplitMix64, so that every run has the same layers.
pub struct Random(pub u64);

impl Random {
    /// 64 random bits.
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    /// A value between -1 and 1.
    pub fn signed(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1 << 23) as f32 - 1.0
    }

    /// A scale between 0.5 and 1.5, of either sign.
    fn scale(&mut self) -> f32 {
        let value = self.signed();
        value + 0.5_f32.copysign(value)
    }
}

#[cfg(test)]
mod tests {
    use ndarray::Array2;

    use super::{furthest, relative};

    #[test]
    fn a_difference_is_seen() {
        assert_eq!(relative(f32::NAN, 1.0), f64::INFINITY);
        assert_eq!(relative(0.0, 1e-3), 1.0);
        assert_eq!(relative(1e-38, 2e-38), 0.0);
        let row = |value| Array2::from_elem((1, 2), value);
        assert_eq!(furthest(&row(f32::NAN), &row(1.0)), f64::INFINITY);
    }
}
