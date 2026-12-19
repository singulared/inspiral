//! The reasons why a checkpoint is refused or a read fails.

use std::error::Error;
use std::fmt::{self, Display, Formatter};
use std::io;
use std::path::PathBuf;

use safetensors::Dtype;

use crate::checkpoint::MAX_HEADER;
use crate::read::BACKEND_VARIABLE;

/// The reason why a checkpoint could not be opened, or a read or a conversion failed.
#[derive(Debug)]
#[non_exhaustive]
pub enum LoaderError {
    /// A file could not be opened or read.
    Io {
        /// The file.
        path: PathBuf,
        /// The error of the system.
        source: io::Error,
    },
    /// A thread that reads could not be started.
    Spawn {
        /// The error of the system.
        source: io::Error,
    },
    /// The thread that reads stopped before it gave the bytes.
    Stopped,
    /// io_uring could not be set up for [`Backend::IoUring`](crate::Backend::IoUring), or the ring failed while it
    /// read.
    Ring {
        /// The error of the system.
        source: io::Error,
    },
    /// The variable `INSPIRAL_LOADER_BACKEND` is set to a value other than `io_uring` and `pread`. An empty value
    /// counts as not set.
    Backend {
        /// The value.
        value: String,
    },
    /// An index is not JSON with a `weight_map` of tensor names to shard names, it names no tensors, or the name of
    /// a shard is not one file name.
    Index {
        /// The index.
        path: PathBuf,
        /// What is wrong.
        reason: String,
    },
    /// A file is shorter than the 8 bytes that give the length of its header.
    Short {
        /// The file.
        path: PathBuf,
        /// The length of the file.
        length: u64,
    },
    /// The length of a header is more than 100 MB, or the header goes past the end of its file.
    HeaderLength {
        /// The file.
        path: PathBuf,
        /// The length of the header that the file gives.
        header: u64,
        /// The length of the file.
        file: u64,
    },
    /// A header is not valid. For example, it is not JSON, it has a type that is not known, or its byte ranges do
    /// not follow one another or do not have the sizes of their tensors.
    Header {
        /// The file.
        path: PathBuf,
        /// What is wrong.
        reason: String,
    },
    /// The data of a file does not end where the file ends.
    DataLength {
        /// The file.
        path: PathBuf,
        /// The length of the data that the header gives.
        header: u64,
        /// The length of the data in the file.
        file: u64,
    },
    /// Two files have a tensor with the same name.
    Duplicate {
        /// The name of the tensor.
        name: String,
        /// The file that comes first: the shards are in the order of their names, and the files that the index does not
        /// name ([`Checkpoint::open_files`](crate::Checkpoint::open_files)) are after them, in the order given.
        first: PathBuf,
        /// The other file.
        second: PathBuf,
    },
    /// The index names a tensor in a shard that does not have it.
    Missing {
        /// The name of the tensor.
        name: String,
        /// The shard that the index names.
        path: PathBuf,
    },
    /// A shard has a tensor that the index does not name.
    Unindexed {
        /// The name of the tensor.
        name: String,
        /// The shard.
        path: PathBuf,
    },
    /// The tensor of a span is from a different checkpoint.
    Foreign {
        /// The position of the span in the request.
        index: usize,
    },
    /// A span is not inside the rows of its tensor.
    Span {
        /// The position of the span in the request.
        index: usize,
        /// The first row of the span.
        first: usize,
        /// The number of rows of the span.
        count: usize,
        /// The number of rows of the tensor.
        rows: usize,
    },
    /// A span is a part of a tensor whose rows are not whole bytes.
    SubByte {
        /// The position of the span in the request.
        index: usize,
        /// The type of the tensor.
        dtype: Dtype,
    },
    /// The conversion does not take values of this type.
    Convert {
        /// The type of the values.
        dtype: Dtype,
        /// The type of the conversion's results.
        to: &'static str,
    },
    /// The number of bytes is not a whole number of values of the type.
    Bytes {
        /// The type of the values.
        dtype: Dtype,
        /// The number of bytes.
        len: usize,
    },
}

impl Display for LoaderError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => write!(f, "could not open or read `{}`: {source}", path.display()),
            Self::Spawn { source } => write!(f, "could not start a thread that reads: {source}"),
            Self::Stopped => write!(f, "the thread that reads stopped"),
            Self::Ring { source } => write!(f, "io_uring could not be used: {source}"),
            Self::Backend { value } => write!(
                f,
                "`{BACKEND_VARIABLE}` is `{value}`, and it can be `io_uring`, `pread` or not set"
            ),
            Self::Index { path, reason } => write!(f, "`{}` is not a valid index: {reason}", path.display()),
            Self::Short { path, length } => write!(
                f,
                "`{}` has {length} bytes, fewer than the 8 that give the length of its header",
                path.display()
            ),
            Self::HeaderLength { path, header, file } => write!(
                f,
                "`{}` gives its header {header} bytes, more than {MAX_HEADER} or past the end of its {file} bytes",
                path.display()
            ),
            Self::Header { path, reason } => write!(f, "the header of `{}` is not valid: {reason}", path.display()),
            Self::DataLength { path, header, file } => write!(
                f,
                "the header of `{}` gives {header} bytes of data, and the file has {file}",
                path.display()
            ),
            Self::Duplicate { name, first, second } => write!(
                f,
                "`{name}` is in two shards, `{}` and `{}`",
                first.display(),
                second.display()
            ),
            Self::Missing { name, path } => {
                write!(
                    f,
                    "the index names `{name}` in `{}`, which does not have it",
                    path.display()
                )
            }
            Self::Unindexed { name, path } => {
                write!(f, "`{}` has `{name}`, which the index does not name", path.display())
            }
            Self::Foreign { index } => write!(f, "the tensor of span {index} is from a different checkpoint"),
            Self::Span {
                index,
                first,
                count,
                rows,
            } => write!(
                f,
                "span {index}, of {count} from row {first}, is not inside the {rows} rows of its tensor"
            ),
            Self::SubByte { index, dtype } => write!(
                f,
                "span {index} is a part of a tensor of {dtype} values whose rows are not whole bytes"
            ),
            Self::Convert { dtype, to } => write!(f, "values of type {dtype} do not convert to {to}"),
            Self::Bytes { dtype, len } => write!(f, "{len} bytes are not a whole number of {dtype} values"),
        }
    }
}

impl Error for LoaderError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. } | Self::Spawn { source } | Self::Ring { source } => Some(source),
            _ => None,
        }
    }
}
