//! Decodes the EXL3 format, in which [ExLlamaV3](https://github.com/turboderp-org/exllamav3) stores quantized
//! weights.
//!
//! The crate turns the bytes of EXL3 tensors into `f32` values. It reads no files and knows no model.
//!
//! # Rings
//!
//! The unit of the format is a ring: a run of values whose places are in a circle, so that the last place comes
//! before the first. Each place has a few bits of its own, 1 to 8, and this number is the rate. The state of a place
//! is 16 bits: the bits of the place are the lowest, those of the place before it are above them, and so on back
//! round the ring until the 16 bits are full. A codebook gives the value of each of the 65,536 states. So
//! neighbouring values share bits, and any bits are a valid ring.
//!
//! ExLlamaV3 has three codebooks. This crate has only `mul1`, the one that its converter uses by default. Embeddings
//! and n-gram tables always have `mul1`. A linear layer says which one it has with a tensor beside its `trellis`:
//! `mul1`, `mcg`, or neither for the third one. The caller must check this, because a layer with another codebook
//! has the same shapes, and it decodes to wrong values without an error.
//!
//! # What is stored in rings
//!
//! - [`Linear`], the weight of a linear layer: rings of 256 values, each a tile of 16 by 16 values of the rotated
//!   weight. The rotation is a Hadamard transform on both sides, with a scale for each input and each output.
//! - [`Embedding`], a token embedding: each row is in rings of 256 values, each ring with its own scale. The values
//!   of a ring are rotated too.
//! - An n-gram table: each row is one ring with its own scale and no rotation, which [`Rings`] decodes. To get the
//!   row, the caller adds the bias of the row's hash head.
//!
//! The tiles of a linear layer and the rings of rows store the bits of their places in different orders. A linear
//! layer can also have the rates 1.5, 2.5 and 3.5, whose places have two different numbers of bits in turn.
//!
//! Two things are left to the caller or not supported. The bias of a linear layer is a tensor of its own, which
//! needs no decoding. Older files can have the signs of a linear layer in `su` and `sv`, one bit each, in place of the
//! scales `suh` and `svh`; this crate does not read them.
//!
//! # Precision
//!
//! The values of the codebook are `f16` values, and they are exact here. The scales and the Hadamard transform are
//! computed in `f32`. Some kernels of ExLlamaV3 round to `f16` or to 8 bits in this part, and not all at the same
//! places, so the weights that they use can differ from these.
//!
//! # Origin
//!
//! The format and its constants are those of ExLlamaV3, and this crate follows its source. ExLlamaV3 is under the MIT
//! license. The parts of this crate that are derived from it also remain under that license: a copy of them must keep
//! the notice in `licenses/exllamav3.txt`, and so must a binary that contains them.

#![forbid(unsafe_code)]

mod codebook;
mod error;
mod hadamard;
mod linear;
mod rate;
mod rows;

pub use error::Exl3Error;
pub use linear::{BLOCK, Linear};
pub use rate::Rate;
pub use rows::{Embedding, GROUP, Rings};
