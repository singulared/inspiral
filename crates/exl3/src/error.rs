//! The reasons why tensors are refused.

use std::error::Error;
use std::fmt::{self, Display, Formatter};

/// The reason why some tensors are not a part of the EXL3 format.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Exl3Error {
    /// The last size of the `trellis` of a linear layer is not that of a rate of the format.
    Rate {
        /// The size.
        words: usize,
    },
    /// The inputs or the outputs of a linear layer are not whole blocks of 128, 8 tiles.
    Tiles {
        /// The shape of the `trellis`.
        shape: [usize; 3],
    },
    /// A tensor does not have the size that the others give it.
    Size {
        /// The tensor.
        tensor: &'static str,
        /// Its size.
        found: usize,
        /// The size that it must have.
        expected: usize,
    },
    /// The rings of a row do not have a whole rate from 1 to 8, or their width is not a multiple of 16.
    Ring {
        /// The number of values of the rings.
        width: usize,
        /// The number of values of 16 bits that the rings take, with their scales.
        words: usize,
    },
    /// The rings of an embedding's row do not hold a row: the `signs` are not in groups of 256, or the groups are not
    /// as many as the width of a row needs.
    Groups {
        /// The shape of the `signs`.
        signs: [usize; 2],
        /// The number of values of a row.
        width: usize,
    },
}

impl Display for Exl3Error {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Rate { words } => write!(
                f,
                "a tile of {words} values of 16 bits does not have a rate of 1 to 8, 1.5, 2.5 or 3.5 bits"
            ),
            Self::Tiles { shape } => write!(
                f,
                "a trellis of shape {shape:?} does not have tiles in whole blocks of 8"
            ),
            Self::Size {
                tensor,
                found,
                expected,
            } => write!(f, "`{tensor}` has the size {found}, not {expected}"),
            Self::Ring { width, words } => write!(
                f,
                "rings of {width} values in {words} values of 16 bits do not have a rate of 1 to 8 bits and a width \
                 that is a multiple of 16"
            ),
            Self::Groups { signs, width } => write!(
                f,
                "signs of shape {signs:?} do not fit rows of {width} values in groups of 256"
            ),
        }
    }
}

impl Error for Exl3Error {}
