//! Reads safetensors checkpoints for inspiral.
//!
//! A checkpoint is one safetensors file, or an index (`model.safetensors.index.json`) that names the file of each
//! tensor. These files are the shards. A safetensors file has three parts: 8 bytes that give the length of the
//! header as a little-endian number, the header in JSON, and the data. The header gives the type, the shape and the
//! byte range in the data of each tensor. [`Checkpoint::open_files`] opens more files together with these, whose
//! tensors the index does not name.
//!
//! [`Checkpoint::open`] reads and checks every header before it gives a checkpoint:
//!
//! - A header is at most 100 MB long and ends inside its file.
//! - The byte ranges of a file follow one another from 0, and each has the size of its tensor's shape and type. The
//!   `safetensors` crate does this check.
//! - The data ends where the file ends.
//! - With an index, the index names at least one tensor. Each tensor is in exactly one shard, and that shard is the
//!   one that the index names. The index names every tensor of every shard. The name of a shard in the index is a
//!   file name with no directory, and the shards are in the directory of the index.
//!
//! # Reading
//!
//! [`Checkpoint::read`] reads whole tensors and runs of rows of tensors ([`Span`]) from any of the shards, all in
//! one request. It returns a [`Pending`] at once, and the reads continue in a thread of the checkpoint. Thus a
//! caller can ask for what it needs next before it computes with what it has. [`Pending::wait`] gives the bytes of
//! the spans, one after another in one buffer ([`SpanBytes`]), and [`f32s`] and [`i64s`] give their values.
//!
//! The thread reads with io_uring where the kernel can (Linux 5.6 or later, with io_uring not turned off). It cuts
//! the reads of a request into pieces of at most 8 MiB, and keeps up to 32 pieces and 64 MiB in flight. Each free
//! slot goes to the request with the fewest pieces in flight, so a small request does not wait until a large one
//! before it is done. Where io_uring cannot be used, the thread reads with `pread`: one request at a time, in the
//! order of the requests, with its pieces divided among up to 4 threads by their bytes. [`Checkpoint::backend`]
//! tells which, and [`Checkpoint::open_with`] or the variable `INSPIRAL_LOADER_BACKEND` (`io_uring` or `pread`)
//! chooses.
//!
//! The thread does not start a request whose [`Pending`] was dropped. With io_uring, it also stops a request whose
//! [`Pending`] is dropped while it reads, once its reads in flight are done. Dropping a checkpoint waits until the
//! thread has done the requests that it has. A [`Pending`] can outlive its checkpoint.
//!
//! The reads go through the page cache: while the cache keeps some bytes, another read of them comes from memory.
//! The crate runs on Linux.
//!
//! Only the module that reads with io_uring has `unsafe` code. Its documentation gives the rules that keep the
//! buffers safe while the kernel writes into them.

#![deny(unsafe_code)]

mod checkpoint;
mod convert;
mod error;
mod read;
mod uring;

pub use checkpoint::{Checkpoint, Span, Tensor};
pub use convert::{f32s, i64s};
pub use error::LoaderError;
pub use read::{Backend, Pending, SpanBytes};
pub use safetensors::Dtype;
