//! Writing a safetensors file whose tensors come from other files, with only a part of them in memory.

use std::collections::{BTreeMap, VecDeque};
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::num::NonZeroUsize;
use std::path::Path;

use inspiral_loader::{Checkpoint, Span, Tensor};
use safetensors::tensor::{Metadata, TensorInfo};

/// The bytes that [`write()`] reads ahead for a pack.
pub const AHEAD: NonZeroUsize = NonZeroUsize::new(256 << 20).unwrap();

/// A tensor in a file of a checkpoint.
#[derive(Debug, Clone, Copy)]
pub struct Stored<'a> {
    /// The checkpoint.
    pub checkpoint: &'a Checkpoint,
    /// The tensor.
    pub tensor: &'a Tensor,
}

/// Writes a new file `path` with the bytes of `tensors`, in the order of their names. Gives the number of the bytes of the
/// tensors. The file is on the disk when this returns.
///
/// Reads start until they have `ahead` bytes together. The last tensor can go past that. With no bytes ahead no read would
/// start, and the file would have a header only.
pub fn write(path: &Path, tensors: &BTreeMap<&str, Stored<'_>>, ahead: NonZeroUsize) -> Result<usize, Box<dyn Error>> {
    let mut end = 0;
    let infos = tensors.iter().map(|(&name, Stored { tensor, .. })| {
        let start = end;
        end += tensor.byte_len();
        let info = TensorInfo {
            dtype: tensor.dtype(),
            shape: tensor.shape().to_vec(),
            data_offsets: (start, end),
        };
        (name.to_owned(), info)
    });
    let header = Metadata::new(None, infos.collect())?;
    let mut header = serde_json::to_vec(&header)?;
    // The data start at a multiple of 8 bytes, as in the files of the `safetensors` crate.
    header.resize(header.len().next_multiple_of(8), b' ');

    let mut file = BufWriter::new(File::create_new(path)?);
    file.write_all(&(header.len() as u64).to_le_bytes())?;
    file.write_all(&header)?;
    let (mut reads, mut reading) = (VecDeque::new(), 0);
    let mut rest = tensors.values();
    loop {
        while reading < ahead.get()
            && let Some(Stored { checkpoint, tensor }) = rest.next()
        {
            reads.push_back(checkpoint.read(&[Span::whole(tensor)])?);
            reading += tensor.byte_len();
        }
        let Some(read) = reads.pop_front() else { break };
        let bytes = read.wait()?;
        file.write_all(bytes.as_slice())?;
        reading -= bytes.as_slice().len();
    }
    file.into_inner()?.sync_all()?;
    Ok(end)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::path::Path;
    use std::{env, fs, process};

    use inspiral_loader::{Checkpoint, Span};

    use super::{Stored, write};

    #[test]
    fn a_file_is_the_same_with_any_number_of_bytes_ahead() {
        let fixture = "../qwen4/tests/fixtures/pack/model.safetensors.index.json";
        let checkpoint = Checkpoint::open(Path::new(env!("CARGO_MANIFEST_DIR")).join(fixture)).unwrap();
        let stored = |tensor| Stored {
            checkpoint: &checkpoint,
            tensor,
        };
        let tensors = checkpoint
            .tensors()
            .map(|(name, tensor)| (name, stored(tensor)))
            .collect();
        let bytes = |checkpoint: &Checkpoint| {
            let spans: Vec<_> = checkpoint.tensors().map(|(_, tensor)| Span::whole(tensor)).collect();
            checkpoint.read(&spans).unwrap().wait().unwrap().into_vec()
        };
        let expected = bytes(&checkpoint);
        for ahead in [1, 1000, 1 << 30].map(|ahead| NonZeroUsize::new(ahead).unwrap()) {
            let path = env::temp_dir().join(format!("inspiral-mix-{}-{ahead}.safetensors", process::id()));
            assert_eq!(write(&path, &tensors, ahead).unwrap(), expected.len());
            let written = Checkpoint::open(&path).unwrap();
            for ((name, tensor), (expected_name, expected)) in written.tensors().zip(checkpoint.tensors()) {
                assert_eq!(
                    (name, tensor.dtype(), tensor.shape()),
                    (expected_name, expected.dtype(), expected.shape())
                );
            }
            assert!(bytes(&written) == expected, "{ahead}");
            fs::remove_file(path).unwrap();
        }
    }
}
