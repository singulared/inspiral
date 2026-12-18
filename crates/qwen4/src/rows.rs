//! Matrices whose rows are read when they are needed.
//!
//! A model reads only some rows of its largest matrices in a pass: the rows of the embedding for the tokens of the
//! input, and the rows of the n-gram tables that the hash names. The output head is read in blocks of rows. A matrix
//! in memory gives its rows at once; a matrix in a checkpoint ([`crate::checkpoint::CheckpointRows`]) reads them
//! from the files, and the read can fail.

use std::convert::Infallible;

use ndarray::{Array2, Axis};

/// A matrix of `f32` values whose rows a caller asks for by their numbers.
pub trait Rows {
    /// The error of a read. A matrix in memory has none: [`Infallible`].
    type Error;

    /// The number of rows and the number of values in a row.
    fn size(&self) -> (usize, usize);

    /// The rows `indices`, in the order of `indices`, with shape `[indices.len(), values in a row]`. `indices` may
    /// name a row more than once.
    ///
    /// # Panics
    ///
    /// Panics if an index is not below the number of rows.
    fn gather(&self, indices: &[usize]) -> Result<Array2<f32>, Self::Error>;
}

impl Rows for Array2<f32> {
    type Error = Infallible;

    fn size(&self) -> (usize, usize) {
        self.dim()
    }

    fn gather(&self, indices: &[usize]) -> Result<Array2<f32>, Infallible> {
        Ok(self.select(Axis(0), indices))
    }
}

#[cfg(test)]
mod tests {
    use ndarray::{Array2, array};

    use super::Rows;

    #[test]
    fn a_matrix_in_memory_gives_its_rows_in_the_order_asked() {
        let matrix = array![[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]];
        assert_eq!(matrix.size(), (3, 2));
        let Ok(rows) = matrix.gather(&[2, 0, 2]);
        assert_eq!(rows, array![[4.0, 5.0], [0.0, 1.0], [4.0, 5.0]]);
        let Ok(rows) = matrix.gather(&[]);
        assert_eq!(rows, Array2::<f32>::zeros((0, 2)));
    }

    #[test]
    #[should_panic]
    fn a_row_outside_the_matrix_panics() {
        let _ = array![[0.0_f32]].gather(&[1]);
    }
}
