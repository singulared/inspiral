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
            tensor("tokens", tokens),
            tensor("vectors", self.vectors.view()),
            tensor("experts", self.routed.experts.view()),
            tensor("weights", self.routed.weights.view()),
        ];
        if let Some(vectors) = &self.retry_vectors {
            tensors.push(tensor("retry_vectors", vectors.view()));
        }
        if let Some(change) = &self.routed.change {
            tensors.push(tensor("change", change.view()));
        }
        let views: Result<Vec<_>, SafeTensorError> = tensors
            .iter()
            .map(|(name, dtype, shape, bytes)| Ok((*name, TensorView::new(*dtype, shape.clone(), bytes)?)))
            .collect();
        serialize(views?, None)
    }
}

/// A type of the values of a tensor in the output, with its name in the file and its bytes there.
trait Element: Copy {
    const DTYPE: Dtype;
    fn le_bytes(self) -> impl IntoIterator<Item = u8>;
}

macro_rules! element {
    ($ty:ty, $dtype:ident) => {
        impl Element for $ty {
            const DTYPE: Dtype = Dtype::$dtype;
            fn le_bytes(self) -> impl IntoIterator<Item = u8> {
                self.to_le_bytes()
            }
        }
    };
}
element!(i64, I64);
element!(f32, F32);
element!(u16, U16);

fn tensor<T: Element, D: Dimension>(name: &'static str, values: ArrayView<'_, T, D>) -> Tensor {
    (
        name,
        T::DTYPE,
        values.shape().to_vec(),
        values.iter().copied().flat_map(T::le_bytes).collect(),
    )
}
