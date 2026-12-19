//! The matrices that a pack of ExLlamaV3 holds quantized, decoded on all cores.

use std::fmt::{self, Debug, Formatter};
use std::num::NonZero;
use std::sync::Mutex;
use std::thread;

use inspiral_exl3::{BLOCK, Embedding, Linear, Rings};
use ndarray::{Array2, Array3, Axis};

/// The tensors of a linear layer. `B` holds the bytes of its `trellis`: borrowed from a read, or owned.
pub struct QuantizedLinear<B> {
    /// The bytes of `trellis`.
    pub trellis: B,
    /// The shape of `trellis`.
    pub shape: [usize; 3],
    /// The scales of the inputs.
    pub suh: Vec<f32>,
    /// The scales of the outputs.
    pub svh: Vec<f32>,
}

impl<B> Debug for QuantizedLinear<B> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("QuantizedLinear")
            .field("shape", &self.shape)
            .finish_non_exhaustive()
    }
}

impl<B: AsRef<[u8]>> QuantizedLinear<B> {
    /// The layer, whose tensors the check of the checkpoint took.
    pub fn linear(&self) -> Linear<'_> {
        Linear::new(self.trellis.as_ref(), self.shape, &self.suh, &self.svh).expect("the checkpoint was checked")
    }

    /// The weight, of shape `[outputs, inputs]`, decoded on all cores.
    pub fn weight(&self) -> Array2<f32> {
        let linear = self.linear();
        let mut weight = Array2::zeros((linear.outputs(), linear.inputs()));
        let blocks = weight.axis_chunks_iter_mut(Axis(0), BLOCK).enumerate().collect();
        in_parallel(blocks, |(block, mut rows)| {
            rows.assign(&linear.weight_of(block * BLOCK..(block + 1) * BLOCK));
        });
        weight
    }

    /// The rows `indices` of the weight, decoded on all cores. It decodes each block of outputs that has one of them
    /// once, and no other block.
    pub fn rows(&self, indices: &[usize]) -> Array2<f32> {
        let linear = self.linear();
        let mut blocks: Vec<usize> = indices.iter().map(|index| index / BLOCK).collect();
        blocks.sort_unstable();
        blocks.dedup();
        let mut decoded = Array3::zeros((blocks.len(), BLOCK, linear.inputs()));
        in_parallel(decoded.outer_iter_mut().zip(&blocks).collect(), |(mut rows, &block)| {
            rows.assign(&linear.weight_of(block * BLOCK..(block + 1) * BLOCK));
        });
        let mut rows = Array2::zeros((indices.len(), linear.inputs()));
        for (mut row, index) in rows.outer_iter_mut().zip(indices) {
            let place = blocks
                .binary_search(&(index / BLOCK))
                .expect("the block of each index is decoded");
            row.assign(&decoded.index_axis(Axis(0), place).row(index % BLOCK));
        }
        rows
    }
}

/// How the bytes of a row give its values.
#[derive(Debug, Clone)]
pub enum RowCodec {
    /// They are the values.
    Plain,
    /// The row is a row of a quantized embedding.
    Embedding(Embedding),
    /// The row is a row of a quantized n-gram table.
    Ngram(NgramRows),
}

/// The rows of a quantized n-gram table: each is a ring plus the bias of its head.
#[derive(Debug, Clone)]
pub struct NgramRows {
    /// The rings.
    pub rings: Rings,
    /// The bias of each head, of shape `[heads, width]`.
    pub bias: Array2<f32>,
    /// The first row of each head.
    pub offsets: Vec<i64>,
}

impl NgramRows {
    /// The values of the rows `indices`, whose rings are `bytes`.
    pub fn decode(&self, indices: &[usize], bytes: &[u8]) -> Array2<f32> {
        let mut rows = self.rings.decode(bytes);
        for (mut row, &index) in rows.outer_iter_mut().zip(indices) {
            // The nearest head that starts at the row or before it, in whatever order the heads are. The rows after
            // those of the last head are its too.
            let starts = self.offsets.iter().enumerate();
            let head = starts
                .filter(|&(_, &offset)| offset <= index as i64)
                .max_by_key(|&(_, &offset)| offset)
                .map_or(0, |(head, _)| head);
            row += &self.bias.row(head);
        }
        rows
    }
}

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

#[cfg(test)]
mod tests {
    use inspiral_exl3::Rings;
    use ndarray::{Array1, Array2, Axis, array, concatenate};

    use super::{NgramRows, QuantizedLinear, in_parallel};

    /// A layer of 256 inputs and 384 outputs at 2 bits, with bytes that do not repeat soon.
    fn layer() -> QuantizedLinear<Vec<u8>> {
        let mut state = 1_u32;
        let mut byte = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        };
        QuantizedLinear {
            trellis: (0..16 * 24 * 32 * 2).map(|_| byte()).collect(),
            shape: [16, 24, 32],
            suh: (0..256).map(|input| 0.5 + input as f32 / 256.0).collect(),
            svh: (0..384).map(|output| 1.0 - output as f32 / 512.0).collect(),
        }
    }

    #[test]
    fn the_blocks_of_a_weight_are_in_their_places() {
        let layer = layer();
        assert_eq!(layer.weight(), layer.linear().weight());
    }

    #[test]
    fn rows_in_any_order_are_those_of_the_weight() {
        let layer = layer();
        let weight = layer.linear().weight();
        for indices in [&[383, 0, 127, 128, 0, 300][..], &[130], &[]] {
            assert_eq!(layer.rows(indices), weight.select(Axis(0), indices));
        }
    }

    #[test]
    fn a_row_of_a_table_has_the_bias_of_its_head() {
        let rings = Rings::new(16, 2).unwrap();
        let bytes: Vec<u8> = [[0x00, 0x3c, 0x5a, 0xc3]; 5].concat();
        let table = NgramRows {
            rings,
            bias: concatenate![
                Axis(0),
                Array2::from_elem((1, 16), 10.0),
                Array2::from_elem((1, 16), 20.0)
            ],
            offsets: vec![0, 7],
        };
        let plain = rings.decode(&bytes);
        let bias: Array1<f32> = array![10.0, 10.0, 20.0, 20.0, 10.0];
        assert_eq!(
            table.decode(&[0, 6, 7, 1000, 3], &bytes),
            &plain + &bias.insert_axis(Axis(1))
        );

        // The same table with its heads in another order.
        let table = NgramRows {
            rings,
            bias: table.bias.select(Axis(0), &[1, 0]),
            offsets: vec![7, 0],
        };
        let bias: Array1<f32> = array![10.0, 10.0, 20.0, 20.0, 10.0];
        assert_eq!(
            table.decode(&[0, 6, 7, 1000, 3], &bytes),
            &plain + &bias.insert_axis(Axis(1))
        );
    }

    #[test]
    fn every_job_runs_once() {
        for count in [0, 1, 1000] {
            let mut runs = vec![0; count];
            in_parallel(runs.iter_mut().collect(), |run| *run += 1);
            assert!(runs.iter().all(|&run| run == 1));
        }
    }
}
