//! Opening a checkpoint, its tensors, and the spans that a read takes.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Debug, Formatter};
use std::fs::{self, File};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use safetensors::Dtype;
use safetensors::tensor::Metadata;
use serde::Deserialize;

use crate::error::LoaderError;
use crate::read::{Backend, Pending, Reader, Request};

/// The longest header that a checkpoint may have, in bytes. It is the limit of the `safetensors` crate.
pub(crate) const MAX_HEADER: u64 = 100_000_000;

/// The number that the next checkpoint takes, so that a span can show which checkpoint its tensor is from.
static NEXT_CHECKPOINT: AtomicU64 = AtomicU64::new(0);

/// The part of an index that the checkpoint uses.
#[derive(Deserialize)]
struct Index {
    /// The shard of each tensor: tensor name to file name.
    weight_map: BTreeMap<String, String>,
}

/// One tensor of a checkpoint: its type, its shape and where its bytes are.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tensor {
    checkpoint: u64,
    file: usize,
    offset: u64,
    len: usize,
    dtype: Dtype,
    shape: Vec<usize>,
}

impl Tensor {
    /// The type of the values.
    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// The shape.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The number of bytes.
    pub fn byte_len(&self) -> usize {
        self.len
    }

    /// The number of rows: the size of the first dimension, or 1 for a tensor with no dimensions.
    pub fn rows(&self) -> usize {
        self.shape.first().copied().unwrap_or(1)
    }
}

/// Rows of one tensor that follow one another, for [`Checkpoint::read`]. The rows of a tensor are the entries of its
/// first dimension: the rows of a matrix, or the experts of a `[experts, rows, columns]` tensor. A span is checked
/// when a read takes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    checkpoint: u64,
    file: usize,
    offset: u64,
    len: usize,
    dtype: Dtype,
    rows: usize,
    first: usize,
    count: usize,
}

impl Span {
    /// `count` rows of `tensor` from row `first`.
    pub fn rows(tensor: &Tensor, first: usize, count: usize) -> Self {
        Self {
            checkpoint: tensor.checkpoint,
            file: tensor.file,
            offset: tensor.offset,
            len: tensor.len,
            dtype: tensor.dtype,
            rows: tensor.rows(),
            first,
            count,
        }
    }

    /// The whole tensor.
    pub fn whole(tensor: &Tensor) -> Self {
        Self::rows(tensor, 0, tensor.rows())
    }

    /// One row of `tensor`.
    pub fn row(tensor: &Tensor, row: usize) -> Self {
        Self::rows(tensor, row, 1)
    }
}

/// A checkpoint whose headers have been read and checked, with the thread that reads its tensors. Dropping it waits
/// until the thread has done the requests that it has.
pub struct Checkpoint {
    id: u64,
    paths: Vec<PathBuf>,
    tensors: BTreeMap<String, Tensor>,
    reader: Reader,
}

impl Debug for Checkpoint {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("Checkpoint")
            .field("shards", &self.paths)
            .field("tensors", &self.tensors.len())
            .field("backend", &self.reader.backend())
            .finish_non_exhaustive()
    }
}

impl Checkpoint {
    /// Opens a checkpoint: a safetensors file, or an index whose name ends in `.json` and the shards that it names.
    /// It reads and checks every header (see the [crate] documentation). It reads with io_uring where it can, or as
    /// the variable `INSPIRAL_LOADER_BACKEND` chooses ([`Backend::Auto`]).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, LoaderError> {
        Self::open_with(path, Backend::Auto)
    }

    /// Opens a checkpoint as [`open`](Self::open) does, and reads it with `backend`.
    pub fn open_with(path: impl AsRef<Path>, backend: Backend) -> Result<Self, LoaderError> {
        Self::open_files(path, &[], backend)
    }

    /// Opens a checkpoint as [`open_with`](Self::open_with) does, together with the safetensors files `more`, whose
    /// tensors the index does not name. Each file of `more` is a path of its own, not a name in the directory of the
    /// index. A path that is also the path of a shard, in the same form, is left out. A tensor may be in one file only.
    pub fn open_files(path: impl AsRef<Path>, more: &[PathBuf], backend: Backend) -> Result<Self, LoaderError> {
        let path = path.as_ref();
        let index = if path.extension().is_some_and(|extension| extension == "json") {
            Some(read_index(path)?)
        } else {
            None
        };
        // The shards in the order of their names, which is the order of the checkpoint's files.
        let shards: Vec<&String> = match &index {
            Some(index) => index.weight_map.values().collect::<BTreeSet<_>>().into_iter().collect(),
            None => Vec::new(),
        };
        let mut paths: Vec<PathBuf> = match &index {
            Some(_) => {
                let directory = path.parent().unwrap_or(Path::new(""));
                shards.iter().map(|shard| directory.join(shard)).collect()
            }
            None => vec![path.to_path_buf()],
        };
        for file in more {
            if !paths.contains(file) {
                paths.push(file.clone());
            }
        }

        let mut files = Vec::with_capacity(paths.len());
        let mut lengths = Vec::with_capacity(paths.len());
        for path in &paths {
            let io = |source| LoaderError::Io {
                path: path.clone(),
                source,
            };
            let file = File::open(path).map_err(io)?;
            let length = file.metadata().map_err(io)?.len();
            if length < 8 {
                return Err(LoaderError::Short {
                    path: path.clone(),
                    length,
                });
            }
            files.push(file);
            lengths.push(length);
        }
        let reader = Reader::new(files, paths.clone(), backend)?;

        let prefixes = (0..paths.len())
            .map(|file| Request {
                file,
                offset: 0,
                len: 8,
            })
            .collect();
        let prefixes = reader.submit(prefixes).wait()?;
        let mut headers = Vec::with_capacity(paths.len());
        for (file, prefix) in prefixes.iter().enumerate() {
            let mut bytes = [0; 8];
            bytes.copy_from_slice(prefix);
            let header = u64::from_le_bytes(bytes);
            if header > MAX_HEADER || header > lengths[file] - 8 {
                return Err(LoaderError::HeaderLength {
                    path: paths[file].clone(),
                    header,
                    file: lengths[file],
                });
            }
            headers.push(Request {
                file,
                offset: 8,
                // At most `MAX_HEADER`, which fits in a `usize`.
                len: header as usize,
            });
        }

        let id = NEXT_CHECKPOINT.fetch_add(1, Ordering::Relaxed);
        let mut tensors: BTreeMap<String, Tensor> = BTreeMap::new();
        let read = reader.submit(headers.clone()).wait()?;
        for (file, header) in read.iter().enumerate() {
            let path = &paths[file];
            let metadata: Metadata = serde_json::from_slice(header).map_err(|error| LoaderError::Header {
                path: path.clone(),
                reason: error.to_string(),
            })?;
            let start = 8 + headers[file].len as u64;
            let data = metadata.data_len() as u64;
            if data != lengths[file] - start {
                return Err(LoaderError::DataLength {
                    path: path.clone(),
                    header: data,
                    file: lengths[file] - start,
                });
            }
            // In the order of the names, so that the same files give the same error.
            let mut infos: Vec<_> = metadata.tensors().into_iter().collect();
            infos.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));
            for (name, info) in infos {
                if let Some(earlier) = tensors.get(&name) {
                    return Err(LoaderError::Duplicate {
                        first: paths[earlier.file].clone(),
                        second: path.clone(),
                        name,
                    });
                }
                let (first, end) = info.data_offsets;
                let tensor = Tensor {
                    checkpoint: id,
                    file,
                    offset: start + first as u64,
                    len: end - first,
                    dtype: info.dtype,
                    shape: info.shape.clone(),
                };
                tensors.insert(name, tensor);
            }
        }

        if let Some(index) = &index {
            check_index(index, &shards, &paths, &tensors)?;
        }
        Ok(Self {
            id,
            paths,
            tensors,
            reader,
        })
    }

    /// The backend that the checkpoint reads with: [`Backend::IoUring`] or [`Backend::Pread`].
    pub fn backend(&self) -> Backend {
        self.reader.backend()
    }

    /// The tensor with this name.
    pub fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name)
    }

    /// Every tensor, in the order of the names.
    pub fn tensors(&self) -> impl Iterator<Item = (&str, &Tensor)> {
        self.tensors.iter().map(|(name, tensor)| (name.as_str(), tensor))
    }

    /// The shard that holds `tensor`, or `None` if `tensor` is from a different checkpoint.
    pub fn path(&self, tensor: &Tensor) -> Option<&Path> {
        (tensor.checkpoint == self.id).then(|| self.paths[tensor.file].as_path())
    }

    /// Starts to read `spans`, all in one request, and returns at once. With io_uring, the request shares the reads in
    /// flight with the requests before it; with `pread`, it waits for them (see the [crate] documentation). A span
    /// that is not valid refuses the whole request before any read starts: a span whose tensor is from a different
    /// checkpoint, a span that is not inside its tensor's rows, and a span that is a part of a tensor whose rows are
    /// not whole bytes (a type of fewer than 8 bits).
    pub fn read(&self, spans: &[Span]) -> Result<Pending, LoaderError> {
        let requests = spans
            .iter()
            .enumerate()
            .map(|(index, span)| self.request(index, span))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(self.reader.submit(requests))
    }

    /// Where the bytes of `span`, the span at `index` of a request, are.
    fn request(&self, index: usize, span: &Span) -> Result<Request, LoaderError> {
        if span.checkpoint != self.id {
            return Err(LoaderError::Foreign { index });
        }
        if span.first.checked_add(span.count).is_none_or(|end| end > span.rows) {
            return Err(LoaderError::Span {
                index,
                first: span.first,
                count: span.count,
                rows: span.rows,
            });
        }
        if span.first == 0 && span.count == span.rows {
            return Ok(Request {
                file: span.file,
                offset: span.offset,
                len: span.len,
            });
        }
        // Here `rows` is not 0: a span of a tensor with no rows is the whole tensor, or it is refused above.
        if !span.len.is_multiple_of(span.rows) {
            return Err(LoaderError::SubByte {
                index,
                dtype: span.dtype,
            });
        }
        let row = span.len / span.rows;
        Ok(Request {
            file: span.file,
            offset: span.offset + (span.first * row) as u64,
            len: span.count * row,
        })
    }
}

/// Reads an index, and checks that it names a tensor and that each shard's name is one file name.
fn read_index(path: &Path) -> Result<Index, LoaderError> {
    let bytes = fs::read(path).map_err(|source| LoaderError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let refused = |reason: String| LoaderError::Index {
        path: path.to_path_buf(),
        reason,
    };
    let index: Index = serde_json::from_slice(&bytes).map_err(|error| refused(error.to_string()))?;
    if index.weight_map.is_empty() {
        return Err(refused("it names no tensors".to_owned()));
    }
    for shard in index.weight_map.values() {
        let mut components = Path::new(shard).components();
        if !matches!(
            (components.next(), components.next()),
            (Some(Component::Normal(_)), None)
        ) {
            return Err(refused(format!("the shard `{shard}` is not one file name")));
        }
    }
    Ok(index)
}

/// Checks that the index names every tensor of its shards, each in the shard that has it. `shards` are the names of the
/// shards, in the order of `paths`, which can have more files after them.
fn check_index(
    index: &Index,
    shards: &[&String],
    paths: &[PathBuf],
    tensors: &BTreeMap<String, Tensor>,
) -> Result<(), LoaderError> {
    let files: BTreeMap<&String, usize> = shards.iter().enumerate().map(|(file, &shard)| (shard, file)).collect();
    for (name, shard) in &index.weight_map {
        let file = files[shard];
        if tensors.get(name).is_none_or(|tensor| tensor.file != file) {
            return Err(LoaderError::Missing {
                name: name.clone(),
                path: paths[file].clone(),
            });
        }
    }
    let unindexed = |name: &str, tensor: &Tensor| tensor.file < shards.len() && !index.weight_map.contains_key(name);
    if let Some((name, tensor)) = tensors.iter().find(|(name, tensor)| unindexed(name, tensor)) {
        return Err(LoaderError::Unindexed {
            name: name.clone(),
            path: paths[tensor.file].clone(),
        });
    }
    Ok(())
}
