//! Reads safetensors checkpoints for inspiral.
//!
//! A checkpoint is one safetensors file, or an index (`model.safetensors.index.json`) that names the file of each
//! tensor. These files are the shards. A safetensors file has three parts: 8 bytes that give the length of the
//! header as a little-endian number, the header in JSON, and the data. The header gives the type, the shape and the
//! byte range in the data of each tensor.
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
//! The thread does one request at a time, in the order of the requests, so a request waits for the requests before
//! it. It does not do a request whose [`Pending`] was dropped before the request started. It cuts the reads of a
//! request into pieces of at most 8 MiB and divides them among up to 4 threads by their bytes. Dropping a
//! checkpoint waits until the thread has done the requests that it has. A [`Pending`] can outlive its checkpoint.
//!
//! The reads go through the page cache: while the cache keeps some bytes, another read of them comes from memory.
//! The crate reads with `pread`, so it runs on Unix.

#![forbid(unsafe_code)]

mod checkpoint;
mod convert;
mod error;
mod read;

pub use checkpoint::{Checkpoint, Span, Tensor};
pub use convert::{f32s, i64s};
pub use error::LoaderError;
pub use read::{Pending, SpanBytes};
pub use safetensors::Dtype;
