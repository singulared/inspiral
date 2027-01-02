//! Qwen4-35B-A3B on inspiral's GPU runtime.
//!
//! The crate takes an EXL3 pack of the model and puts it on the device in the forms that the builders of
//! `inspiral-runtime` read. So far it has the parts that the layers need, and not yet the layers:
//!
//! - [`weights`]: the weights of all layers, each layer in one region of device memory. The matrices stay quantized.
//! - [`states`]: what a text leaves on the device for its next token, as one list, and its memory.
//! - [`graph`]: joins both. It records the output head.
//!
//! `inspiral-qwen4` is the reference for what the graph computes. It also reads and checks the pack.
//!
//! The crate is outside the Cargo workspace, as the runtime is: its build needs the pinned nightly of the GPU kernels
//! and the headers of ROCm.

#![deny(unsafe_op_in_unsafe_fn)]

mod error;
pub mod graph;
pub mod states;
pub mod weights;

pub use error::Error;
