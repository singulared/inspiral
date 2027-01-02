//! Qwen4-35B-A3B on inspiral's GPU runtime.
//!
//! The crate takes an EXL3 pack of the model and puts it on the device in the forms that the builders of
//! `inspiral-runtime` read, and runs it over the tokens of a text: a prompt in chunks of up to 2,048 tokens, and then
//! one token at a time.
//!
//! - [`weights`]: the weights of all layers, each layer in one region of device memory. The matrices stay quantized.
//! - [`states`]: what a text leaves on the device for its next token, as one list, and its memory.
//! - [`chunk`]: the tokens that one plan takes, and what the CPU makes for them.
//! - [`graph`]: joins these. It records the output head.
//! - [`layer`]: the layers over a chunk, and what is before the first and after the last one. Up to 8 tokens go through
//!   other kernels than more of them.
//! - [`model`]: the whole model over a text, from its tokens to the logits of the next one.
//!
//! `inspiral-qwen4` is the reference for what the graph computes. It also reads and checks the pack.
//!
//! The crate is outside the Cargo workspace, as the runtime is: its build needs the pinned nightly of the GPU kernels
//! and the headers of ROCm.

#![deny(unsafe_op_in_unsafe_fn)]

pub mod chunk;
mod error;
pub mod graph;
pub mod layer;
pub mod model;
pub mod states;
pub mod weights;

pub use error::Error;
