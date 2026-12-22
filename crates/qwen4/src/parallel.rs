//! Work on all cores, with results that do not depend on the number of cores.
//!
//! Each value is computed by one job, in the same order of operations as on one core. So the results are the same bit
//! for bit on any number of cores.

use std::num::NonZero;
use std::sync::Mutex;
use std::thread;

use ndarray::linalg::general_mat_mul;
use ndarray::{Array2, ArrayView2, Axis, Slice};

/// The rows that a job takes where a job is a block of tokens. A product packs its matrix once for each job, which with
/// fewer rows takes a larger part of the time. With more rows, a short sequence has too few jobs for the cores.
pub const ROWS: usize = 128;

/// Calls `run` with each of `jobs`, on all cores. A job starts when a core is free, in the order of `jobs`.
pub fn in_parallel<T: Send>(jobs: Vec<T>, run: impl Fn(T) + Sync) {
    let threads = thread::available_parallelism().map_or(1, NonZero::get).min(jobs.len());
    let jobs = Mutex::new(jobs.into_iter());
    let next = || jobs.lock().expect("no thread panics while it takes a job").next();
    let work = || {
        while let Some(job) = next() {
            run(job);
        }
    };
    thread::scope(|scope| {
        // This thread works too.
        for _ in 1..threads {
            scope.spawn(work);
        }
        work();
    });
}

/// `x` times the transpose of `matrix`, on all cores, in standard layout. It has the bits of `x.dot(&matrix.t())`: the
/// product of a row does not depend on the other rows (see [`crate::model`]).
pub fn product(x: ArrayView2<'_, f32>, matrix: ArrayView2<'_, f32>) -> Array2<f32> {
    let mut product = Array2::zeros((x.nrows(), matrix.nrows()));
    let blocks = product.axis_chunks_iter_mut(Axis(0), ROWS).enumerate().collect();
    in_parallel(blocks, |(block, mut rows)| {
        let first = block * ROWS;
        let x = x.slice_axis(Axis(0), Slice::from(first..first + rows.nrows()));
        general_mat_mul(1.0, &x, &matrix.t(), 0.0, &mut rows);
    });
    product
}

#[cfg(test)]
mod tests {
    use ndarray::{Array2, ShapeBuilder};

    use super::{ROWS, in_parallel, product};

    #[test]
    fn every_job_runs_once() {
        for count in [0, 1, 1000] {
            let mut runs = vec![0; count];
            in_parallel(runs.iter_mut().collect(), |run| *run += 1);
            assert!(runs.iter().all(|&run| run == 1));
        }
    }

    #[test]
    fn a_product_in_blocks_has_the_bits_of_the_whole() {
        // 300 values a row, more than one block of matrixmultiply's depth.
        let value =
            |seed: usize| move |(row, column): (usize, usize)| ((row * 301 + column + seed) as f32 * 0.37).sin();
        let matrix = Array2::from_shape_fn((37, 300), value(1));
        for rows in [0, 1, ROWS - 1, ROWS, ROWS + 1, 3 * ROWS + 5] {
            let x = Array2::from_shape_fn((rows, 300), value(0));
            assert_eq!(product(x.view(), matrix.view()), x.dot(&matrix.t()), "{rows} rows");
            let x = Array2::from_shape_fn((rows, 300).f(), value(0));
            assert_eq!(
                product(x.view(), matrix.view()),
                x.dot(&matrix.t()),
                "{rows} rows, by columns"
            );
        }
    }
}
