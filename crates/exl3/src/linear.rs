//! The weight of a linear layer.

use std::array;
use std::ops::Range;

use ndarray::Array2;

use crate::codebook::values;
use crate::error::Exl3Error;
use crate::hadamard::{transform, transform_columns};
use crate::rate::Rate;

/// The inputs and the outputs of a linear layer are rotated in blocks of this many.
pub const BLOCK: usize = 128;

/// The rows and the columns of a tile.
const TILE: usize = 16;

/// The tiles on one side of a block.
const TILES: usize = BLOCK / TILE;

/// The most words of 32 bits that a tile takes, at 8 bits per value.
const MAX_WORDS: usize = 64;

/// The bytes of a linear layer, which [`Linear::weight`] decodes.
///
/// The format holds the rotated weight `R`, of shape `[inputs, outputs]`, in tiles of 16 by 16 values. The weight, of
/// shape `[outputs, inputs]`, is the transpose of `diag(suh) · H · R · H · diag(svh)`. `H` is the Hadamard transform
/// of each block of 128 inputs or outputs, normalised, so that it is its own inverse.
///
/// The converter extends a layer whose sizes are not multiples of 128 with zeros. The sizes here are the extended
/// ones.
#[derive(Debug, Clone, Copy)]
pub struct Linear<'a> {
    trellis: &'a [u8],
    suh: &'a [f32],
    svh: &'a [f32],
    rate: Rate,
}

impl<'a> Linear<'a> {
    /// A linear layer from its tensors. The layer must have the codebook `mul1`, which the caller checks: the tensor
    /// `mul1` is beside its `trellis`. Nothing in the tensors here shows another codebook.
    ///
    /// - `trellis`: the bytes of the tensor of the same name, with its shape: `[inputs / 16, outputs / 16, words]`,
    ///   with `words` values of 16 bits for each tile.
    /// - `suh`: the scale of each input.
    /// - `svh`: the scale of each output.
    ///
    /// # Errors
    ///
    /// Returns an error if the tiles do not have a rate of the format or are not in whole blocks, or if the tensors
    /// do not have the sizes that the shape gives.
    pub fn new(trellis: &'a [u8], shape: [usize; 3], suh: &'a [f32], svh: &'a [f32]) -> Result<Self, Exl3Error> {
        let [rows, columns, words] = shape;
        let rate = Rate::from_tile_words(words).ok_or(Exl3Error::Rate { words })?;
        if !rows.is_multiple_of(TILES) || !columns.is_multiple_of(TILES) {
            return Err(Exl3Error::Tiles { shape });
        }
        let size = |tensor, found, expected| match found == expected {
            true => Ok(()),
            false => Err(Exl3Error::Size {
                tensor,
                found,
                expected,
            }),
        };
        // Sizes that no tensor can have saturate, and then no tensor has them.
        size("suh", suh.len(), rows.saturating_mul(TILE))?;
        size("svh", svh.len(), columns.saturating_mul(TILE))?;
        let bytes = rows.saturating_mul(columns).saturating_mul(2 * words);
        size("trellis", trellis.len(), bytes)?;
        Ok(Self {
            trellis,
            suh,
            svh,
            rate,
        })
    }

    /// The number of inputs.
    pub fn inputs(&self) -> usize {
        self.suh.len()
    }

    /// The number of outputs.
    pub fn outputs(&self) -> usize {
        self.svh.len()
    }

    /// The bits per value.
    pub fn rate(&self) -> Rate {
        self.rate
    }

    /// The rotated weight `R`, of shape `[inputs, outputs]`: the values of the codebook, bit for bit.
    pub fn rotated(&self) -> Array2<f32> {
        let mut rotated = Array2::zeros((self.inputs(), self.outputs()));
        let targets = rotated.exact_chunks_mut((BLOCK, BLOCK));
        for ((input, output), mut target) in blocks(0..self.inputs(), self.outputs()).zip(targets) {
            let block = self.block(input, output);
            for (target, &value) in target.iter_mut().zip(block.as_flattened()) {
                *target = value;
            }
        }
        rotated
    }

    /// The weight, of shape `[outputs, inputs]`.
    pub fn weight(&self) -> Array2<f32> {
        self.weight_of(0..self.outputs())
    }

    /// The rows of the weight for the outputs `outputs`, of shape `[outputs.len(), inputs]`.
    ///
    /// # Panics
    ///
    /// Panics if the ends of `outputs` are not multiples of [`BLOCK`], or if it does not lie in the outputs.
    pub fn weight_of(&self, outputs: Range<usize>) -> Array2<f32> {
        assert!(
            outputs.start.is_multiple_of(BLOCK) && outputs.end.is_multiple_of(BLOCK),
            "the outputs {outputs:?} are not whole blocks of {BLOCK}"
        );
        assert!(
            outputs.start <= outputs.end && outputs.end <= self.outputs(),
            "the outputs {outputs:?} are not in the {} outputs of the layer",
            self.outputs()
        );
        let mut weight = Array2::zeros((outputs.len(), self.inputs()));
        let targets = weight.exact_chunks_mut((BLOCK, BLOCK));
        for ((output, input), mut target) in blocks(outputs, self.inputs()).zip(targets) {
            let mut block = self.block(input, output);
            block.iter_mut().for_each(|row| transform(row));
            transform_columns(block.as_mut_slice());
            let suh = &self.suh[input..input + BLOCK];
            for (column, mut target) in target.rows_mut().into_iter().enumerate() {
                let svh = self.svh[output + column];
                for ((target, row), suh) in target.iter_mut().zip(block.iter()).zip(suh) {
                    // Each of the two transforms is normalised by the root of `BLOCK`.
                    *target = row[column] / BLOCK as f32 * suh * svh;
                }
            }
        }
        weight
    }

    /// The block of the rotated weight from input `input` and output `output`.
    fn block(&self, input: usize, output: usize) -> Box<[[f32; BLOCK]; BLOCK]> {
        let mut block = Box::new([[0.0; BLOCK]; BLOCK]);
        for row in 0..TILES {
            for column in 0..TILES {
                let tile = self.tile(input / TILE + row, output / TILE + column);
                for (place, value) in tile.into_iter().enumerate() {
                    let (tile_row, tile_column) = position(place);
                    block[TILE * row + tile_row][TILE * column + tile_column] = value;
                }
            }
        }
        block
    }

    /// The values of one tile, by their places in its ring.
    fn tile(&self, row: usize, column: usize) -> [f32; TILE * TILE] {
        let bytes = 2 * self.rate.tile_words();
        let first = (row * (self.outputs() / TILE) + column) * bytes;
        let mut words = [0; MAX_WORDS];
        let (tile, _) = self.trellis[first..first + bytes].as_chunks::<4>();
        for (word, &bytes) in words.iter_mut().zip(tile) {
            *word = u32::from_le_bytes(bytes);
        }
        let words = &words[..tile.len()];
        let values = values();
        array::from_fn(|place| values[usize::from(state(words, self.rate.end(place)))])
    }
}

/// The first row and the first column of each block of a matrix with the rows `rows` and `columns` columns, in the
/// order in which ndarray's `exact_chunks_mut` gives them.
fn blocks(rows: Range<usize>, columns: usize) -> impl Iterator<Item = (usize, usize)> {
    rows.step_by(BLOCK)
        .flat_map(move |row| (0..columns).step_by(BLOCK).map(move |column| (row, column)))
}

/// The state whose last bit is the one before bit `end` of a ring. A tile stores the bits of its places one after
/// another, from the highest bit of each word to its lowest, and those of each place highest first. So a state is 16
/// bits that follow one another.
fn state(words: &[u32], end: usize) -> u16 {
    let bits = 32 * words.len();
    let start = (end + bits - 16) % bits;
    let word = start / 32;
    let pair = (u64::from(words[word]) << 32) | u64::from(words[(word + 1) % words.len()]);
    (pair >> (48 - start % 32)) as u16
}

/// The row and the column in a tile of place `place` of its ring. Each 8 places fill two pairs of rows, 8 apart, in
/// two columns, 8 apart.
fn position(place: usize) -> (usize, usize) {
    let (group, member) = (place / 8, place % 8);
    let row = 2 * (group % 4) + member % 2 + 8 * (member / 2 % 2);
    let column = group / 4 + 8 * (member / 4);
    (row, column)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::{Exl3Error, Linear, position, state};

    #[test]
    fn a_state_is_the_16_bits_before_its_end_and_goes_round_the_ring() {
        let words = [0x9234_5678, 0x9abc_def0];
        assert_eq!(state(&words, 16), 0x9234);
        assert_eq!(state(&words, 24), 0x3456);
        assert_eq!(state(&words, 40), 0x789a);
        assert_eq!(state(&words, 64), 0xdef0);
        assert_eq!(state(&words, 8), 0xf092);
        // The last 15 bits of the second word, 0x5ef0, and the first bit of the first.
        assert_eq!(state(&words, 1), 0xbde1);
    }

    #[test]
    fn the_places_of_a_ring_fill_its_tile() {
        let positions: BTreeSet<(usize, usize)> = (0..256).map(position).collect();
        assert_eq!(positions.len(), 256);
        assert!(positions.iter().all(|&(row, column)| row < 16 && column < 16));
        assert_eq!([0, 1, 2, 3].map(position), [(0, 0), (1, 0), (8, 0), (9, 0)]);
        assert_eq!([4, 8, 32, 255].map(position), [(0, 8), (2, 0), (0, 1), (15, 15)]);
    }

    #[test]
    fn refuses_tensors_that_do_not_fit() {
        let (trellis, scales) = (vec![0; 8 * 8 * 64], vec![1.0; 256]);
        let new = |bytes: usize, shape, suh: usize, svh: usize| {
            Linear::new(&trellis[..bytes], shape, &scales[..suh], &scales[..svh]).map(|_| ())
        };
        assert_eq!(new(4096, [8, 8, 32], 128, 128), Ok(()));
        assert_eq!(new(0, [0, 8, 32], 0, 128), Ok(()));
        assert_eq!(new(4096, [8, 8, 33], 128, 128), Err(Exl3Error::Rate { words: 33 }));
        assert_eq!(
            new(4096, [4, 16, 32], 64, 256),
            Err(Exl3Error::Tiles { shape: [4, 16, 32] })
        );
        assert_eq!(
            new(4096, [16, 4, 32], 256, 64),
            Err(Exl3Error::Tiles { shape: [16, 4, 32] })
        );
        let size = |tensor, found, expected| {
            Err(Exl3Error::Size {
                tensor,
                found,
                expected,
            })
        };
        assert_eq!(new(4096, [8, 8, 32], 127, 128), size("suh", 127, 128));
        assert_eq!(new(4096, [8, 8, 32], 128, 129), size("svh", 129, 128));
        assert_eq!(new(4095, [8, 8, 32], 128, 128), size("trellis", 4095, 4096));
    }

    #[test]
    #[should_panic(expected = "are not whole blocks of 128")]
    fn a_part_of_a_block_of_outputs_panics() {
        let (trellis, scales) = (vec![0; 8 * 8 * 64], vec![1.0; 128]);
        Linear::new(&trellis, [8, 8, 32], &scales, &scales)
            .unwrap()
            .weight_of(0..64);
    }

    #[test]
    #[should_panic(expected = "are not in the 128 outputs")]
    fn outputs_past_the_end_panic() {
        let (trellis, scales) = (vec![0; 8 * 8 * 64], vec![1.0; 128]);
        Linear::new(&trellis, [8, 8, 32], &scales, &scales)
            .unwrap()
            .weight_of(128..256);
    }
}
