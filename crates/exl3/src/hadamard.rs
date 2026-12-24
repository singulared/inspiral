//! The Hadamard transform, in the natural order: entry `(i, j)` of the matrix is 1 or -1, by whether the number of
//! bits that are set in `i & j` is even or odd. The transforms here are not normalised.

/// Transforms `values`, whose number is a power of two.
pub fn transform(values: &mut [f32]) {
    debug_assert!(values.len().is_power_of_two());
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

/// Transforms each column of the rows `rows`, whose number is a power of two.
pub fn transform_columns<const N: usize>(rows: &mut [[f32; N]]) {
    debug_assert!(rows.len().is_power_of_two());
    let mut half = 1;
    while half < rows.len() {
        for pair in rows.chunks_exact_mut(2 * half) {
            let (low, high) = pair.split_at_mut(half);
            for (low, high) in low.as_flattened_mut().iter_mut().zip(high.as_flattened_mut()) {
                (*low, *high) = (*low + *high, *low - *high);
            }
        }
        half *= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::{transform, transform_columns};

    /// The entry `(i, j)` of the matrix.
    fn entry(i: usize, j: usize) -> f32 {
        if (i & j).count_ones().is_multiple_of(2) {
            1.0
        } else {
            -1.0
        }
    }

    #[test]
    fn both_transforms_multiply_by_the_matrix() {
        for size in [1, 2, 8, 128] {
            for j in 0..size {
                let mut unit = vec![0.0; size];
                unit[j] = 1.0;
                let mut columns: Vec<[f32; 2]> = unit.iter().map(|&value| [value, 3.0 * value]).collect();
                transform(&mut unit);
                transform_columns(&mut columns);
                for i in 0..size {
                    assert_eq!(unit[i], entry(i, j), "{size}: ({i}, {j})");
                    assert_eq!(columns[i], [entry(i, j), 3.0 * entry(i, j)], "{size}: ({i}, {j})");
                }
            }
        }
    }
}
