//! Tables whose rows are read one by one: token embeddings and n-gram tables.

use half::f16;
use ndarray::{Array2, ArrayView2, Axis};

use crate::codebook::values;
use crate::error::Exl3Error;
use crate::hadamard::transform;

/// The number of values in a ring of an embedding.
pub const GROUP: usize = 256;

/// Rings that are stored one after another, each with a scale of its own.
///
/// A ring takes `words` values of 16 bits. The first is its scale, an `f16`. The others have the bits of its places one
/// after another, from the lowest bit of each value to its highest, and those of each place lowest first. The values of
/// the ring are those of the codebook times the scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rings {
    width: usize,
    bits: usize,
}

impl Rings {
    /// Rings of `width` values, each in `words` values of 16 bits with its scale.
    ///
    /// # Errors
    ///
    /// Returns [`Exl3Error::Ring`] if `width` is not a multiple of 16, or if the rings do not have a whole rate from 1
    /// to 8 bits.
    pub fn new(width: usize, words: usize) -> Result<Self, Exl3Error> {
        // 16 places take as many values of 16 bits as each place has bits.
        let runs = width / 16;
        (1..=8)
            .find(|bits| width.is_multiple_of(16) && runs > 0 && words == 1 + runs * bits)
            .map(|bits| Self { width, bits })
            .ok_or(Exl3Error::Ring { width, words })
    }

    /// The bits per value.
    pub fn bits(&self) -> usize {
        self.bits
    }

    /// The number of bytes of a ring.
    pub fn bytes(&self) -> usize {
        // `new` checked that the width is a multiple of 16. The width times the bits can be too large for a `usize`.
        2 + self.width / 8 * self.bits
    }

    /// The values of the rings in `bytes`, of shape `[rings, width]`.
    ///
    /// # Panics
    ///
    /// Panics if `bytes` are not whole rings.
    pub fn decode(&self, bytes: &[u8]) -> Array2<f32> {
        assert!(
            bytes.len().is_multiple_of(self.bytes()),
            "{} bytes are not whole rings of {} bytes",
            bytes.len(),
            self.bytes()
        );
        let values = values();
        let mut rings = Array2::zeros((bytes.len() / self.bytes(), self.width));
        for (bytes, mut ring) in bytes.chunks_exact(self.bytes()).zip(rings.rows_mut()) {
            let scale = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
            let stream = &bytes[2..];
            // The states of the first places go back to the last places: to 15 of them at 1 bit per value.
            let last = self.width - 15..self.width;
            let mut state = last.fold(0, |state, place| self.next(state, stream, place));
            for (place, value) in ring.iter_mut().enumerate() {
                state = self.next(state, stream, place);
                *value = values[usize::from(state)] * scale;
            }
        }
        rings
    }

    /// The state of `place`, after the state `state` of the place before it.
    fn next(&self, state: u16, stream: &[u8], place: usize) -> u16 {
        let bit = place * self.bits;
        let low = u16::from(stream[bit / 8]);
        // The bits of a place are in one byte or in two. Those of the last place end with the last byte.
        let high = stream.get(bit / 8 + 1).copied().map_or(0, u16::from);
        let symbol = ((high << 8 | low) >> (bit % 8)) & ((1 << self.bits) - 1);
        (u32::from(state) << self.bits) as u16 | symbol
    }
}

/// A token embedding, whose rows are in groups of 256 values ([`GROUP`]), each group in a ring. The values of a group
/// are the Hadamard transform of those of its ring, normalised, times the signs of the group, which are the same for
/// every row.
#[derive(Debug, Clone)]
pub struct Embedding {
    rings: Rings,
    signs: Array2<f32>,
    width: usize,
}

impl Embedding {
    /// An embedding with rows of `width` values, each in `words` values of 16 bits.
    ///
    /// `signs` is the tensor of the same name, of shape `[groups, 256]`. If the groups of a row have more than `width`
    /// values, the converter filled the rest with zeros, and [`Embedding::rows`] leaves it out.
    ///
    /// # Errors
    ///
    /// Returns an error if the groups are not as many as `width` needs, or if their rings do not have a whole rate
    /// from 1 to 8 bits.
    pub fn new(signs: Array2<f32>, words: usize, width: usize) -> Result<Self, Exl3Error> {
        let (groups, group) = signs.dim();
        if group != GROUP || groups == 0 || groups != width.div_ceil(GROUP) {
            return Err(Exl3Error::Groups {
                signs: [groups, group],
                width,
            });
        }
        if !words.is_multiple_of(groups) {
            return Err(Exl3Error::Ring {
                width: groups * GROUP,
                words,
            });
        }
        let rings = Rings::new(GROUP, words / groups)?;
        Ok(Self { rings, signs, width })
    }

    /// The bits per value.
    pub fn bits(&self) -> usize {
        self.rings.bits()
    }

    /// The number of bytes of a row.
    pub fn bytes(&self) -> usize {
        self.signs.nrows() * self.rings.bytes()
    }

    /// The values of the rows in `bytes`, of shape `[rows, width]`.
    ///
    /// # Panics
    ///
    /// Panics if `bytes` are not whole rows.
    pub fn rows(&self, bytes: &[u8]) -> Array2<f32> {
        assert!(
            bytes.len().is_multiple_of(self.bytes()),
            "{} bytes are not whole rows of {} bytes",
            bytes.len(),
            self.bytes()
        );
        let groups = self.rings.decode(bytes);
        let mut rows = Array2::zeros((bytes.len() / self.bytes(), self.width));
        for (mut row, groups) in rows
            .rows_mut()
            .into_iter()
            .zip(groups.axis_chunks_iter(Axis(0), self.signs.nrows()))
        {
            for (value, rotated) in row.iter_mut().zip(self.unrotated(groups)) {
                *value = rotated;
            }
        }
        rows
    }

    /// The values of the groups of one row, one after another.
    fn unrotated(&self, groups: ArrayView2<'_, f32>) -> Vec<f32> {
        let mut values: Vec<f32> = groups.iter().copied().collect();
        let (groups, _) = values.as_chunks_mut::<GROUP>();
        groups.iter_mut().for_each(|group| transform(group));
        for (value, sign) in values.iter_mut().zip(&self.signs) {
            // The root of `GROUP` is 16.
            *value *= sign / 16.0;
        }
        values
    }
}

#[cfg(test)]
mod tests {
    use ndarray::Array2;

    use super::{Embedding, Exl3Error, Rings};

    #[test]
    fn the_rate_comes_from_the_size() {
        for bits in 1..=8 {
            let rings = Rings::new(128, 1 + 8 * bits).unwrap();
            assert_eq!((rings.bits(), rings.bytes()), (bits, 2 * (1 + 8 * bits)));
        }
        assert_eq!(Rings::new(160, 41).unwrap().bits(), 4);
        for (width, words) in [
            (128, 0),
            (128, 1),
            (128, 8),
            (128, 10),
            (128, 73),
            (8, 2),
            (136, 17),
            (0, 1),
            (usize::MAX, 9),
            (usize::MAX, 0),
            (usize::MAX, usize::MAX),
        ] {
            assert_eq!(Rings::new(width, words), Err(Exl3Error::Ring { width, words }));
        }
    }

    #[test]
    fn the_size_of_a_very_wide_ring_does_not_overflow() {
        let width = 1 << 62;
        for bits in [4, 7] {
            let rings = Rings::new(width, 1 + width / 16 * bits).unwrap();
            assert_eq!((rings.bits(), rings.bytes()), (bits, 2 + (bits << 59)));
        }
    }

    #[test]
    fn refuses_groups_that_do_not_fit() {
        let new = |signs, words, width| Embedding::new(Array2::ones(signs), words, width).map(|_| ());
        assert_eq!(new((2, 256), 2 * 97, 512), Ok(()));
        assert_eq!(new((2, 256), 2 * 97, 257), Ok(()));
        for (signs, width) in [((2, 256), 256), ((2, 256), 513), ((2, 128), 256), ((0, 256), 0)] {
            let error = Exl3Error::Groups {
                signs: [signs.0, signs.1],
                width,
            };
            assert_eq!(new(signs, 2 * 97, width), Err(error));
        }
        assert_eq!(
            new((2, 256), 2 * 97 + 1, 512),
            Err(Exl3Error::Ring { width: 512, words: 195 })
        );
        assert_eq!(
            new((2, 256), 2 * 98, 512),
            Err(Exl3Error::Ring { width: 256, words: 98 })
        );
    }

    #[test]
    #[should_panic(expected = "131 bytes are not whole rings of 130 bytes")]
    fn a_part_of_a_ring_panics() {
        Rings::new(128, 65).unwrap().decode(&[0; 131]);
    }

    #[test]
    #[should_panic(expected = "194 bytes are not whole rows of 388 bytes")]
    fn a_part_of_a_row_panics() {
        let embedding = Embedding::new(Array2::ones((2, 256)), 2 * 97, 512).unwrap();
        embedding.rows(&[0; 194]);
    }
}
