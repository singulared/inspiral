//! The files that the program writes.

use std::error::Error;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use ndarray::{Array2, ArrayView, Dimension};
use safetensors::tensor::{Dtype, TensorView};
use safetensors::{SafeTensorError, serialize};

use crate::experts::Routed;

/// The file for the results of one sequence. An empty file with the end `.part` holds its place from before the run, so
/// that a place that cannot be written is found then, and no other run takes it. A file under its own name is whole.
#[derive(Debug)]
pub struct OutputFile {
    path: PathBuf,
    part: PathBuf,
}

impl OutputFile {
    /// Takes the place of `NAME.safetensors` in the directory `out`.
    ///
    /// # Errors
    ///
    /// Returns an error if the file or its part is there, or if the part cannot be made.
    pub fn take(out: &Path, name: &str) -> Result<Self, String> {
        let path = out.join(format!("{name}.safetensors"));
        // The part has the longer name, so if the system takes it, it takes the other too.
        let part = out.join(format!("{name}.safetensors.part"));
        if let Err(error) = File::create_new(&part) {
            let what = if part.exists() {
                "is there: another run writes it, or a run that was stopped left it".to_owned()
            } else {
                format!("could not be made: {error}")
            };
            return Err(format!("{} {what}", part.display()));
        }
        let file = Self { path, part };
        // After the part is made: a run that ended before that has left the file.
        if file.path.exists() {
            return Err(format!("{} is there already", file.path.display()));
        }
        Ok(file)
    }

    /// Writes the results of the sequence.
    ///
    /// # Errors
    ///
    /// Returns an error that names the file.
    pub fn write(self, replayed: &Replayed<'_>) -> Result<(), String> {
        let write = || -> Result<(), Box<dyn Error>> {
            fs::write(&self.part, replayed.bytes()?)?;
            Ok(fs::rename(&self.part, &self.path)?)
        };
        write().map_err(|error| format!("{} could not be written: {error}", self.path.display()))
    }
}

impl Drop for OutputFile {
    /// Removes the part. After [`OutputFile::write`] it has its own name, and there is none.
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.part);
    }
}

/// What a pass gave for one sequence.
pub struct Replayed<'a> {
    /// The token ids.
    pub tokens: &'a [i64],
    /// The vectors that the output head reads.
    pub vectors: Array2<f32>,
    /// Those of the retry rows.
    pub retry_vectors: Option<Array2<f32>>,
    /// What the routers did.
    pub routed: Routed,
}

/// A tensor of a file: its name, its type, its shape and its bytes.
type Tensor = (&'static str, Dtype, Vec<usize>, Vec<u8>);

impl Replayed<'_> {
    /// The safetensors file.
    fn bytes(&self) -> Result<Vec<u8>, SafeTensorError> {
        let tokens = ArrayView::from(self.tokens);
        let mut tensors = vec![
            tensor("tokens", Dtype::I64, tokens, i64::to_le_bytes),
            tensor("vectors", Dtype::F32, self.vectors.view(), f32::to_le_bytes),
            tensor("experts", Dtype::U16, self.routed.experts.view(), u16::to_le_bytes),
            tensor("weights", Dtype::F32, self.routed.weights.view(), f32::to_le_bytes),
        ];
        if let Some(vectors) = &self.retry_vectors {
            tensors.push(tensor("retry_vectors", Dtype::F32, vectors.view(), f32::to_le_bytes));
        }
        if let Some(change) = &self.routed.change {
            tensors.push(tensor("change", Dtype::F32, change.view(), f32::to_le_bytes));
        }
        let views: Result<Vec<_>, SafeTensorError> = tensors
            .iter()
            .map(|(name, dtype, shape, bytes)| Ok((*name, TensorView::new(*dtype, shape.clone(), bytes)?)))
            .collect();
        serialize(views?, None)
    }
}

fn tensor<T: Copy, D: Dimension, const N: usize>(
    name: &'static str,
    dtype: Dtype,
    values: ArrayView<'_, T, D>,
    bytes: impl Fn(T) -> [u8; N],
) -> Tensor {
    let shape = values.shape().to_vec();
    (
        name,
        dtype,
        shape,
        values.iter().flat_map(|&value| bytes(value)).collect(),
    )
}
