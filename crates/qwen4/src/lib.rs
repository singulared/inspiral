//! Qwen4-35B-A3B for inspiral.
//!
//! This crate holds a CPU reference implementation of the model, one component at a time: Gated DeltaNet, the
//! sparse attention with its block indexer, the gated residual, the n-gram embedding and the mixture of experts.
//! Each component is checked against the outputs of Hugging Face transformers on small random configurations. The
//! MTP layer is left out: transformers does not run it, so nothing could check it.
//!
//! The reference is the ground truth for the GPU kernels and the calibration front end of the EXL3 converter. Its
//! code favours clarity. Its matrix products go through `ndarray`, so that they can be made fast enough for a
//! forward pass over a real model; its speed at real sizes is not measured yet.
//!
//! Components so far: [`gated_delta_net`], [`gated_residual`], [`moe`], [`ngram_embedding`] and
//! [`sparse_attention`] with its [`rope`]. [`model`] joins them into the whole model, without the MTP layer.
//! [`config`] reads the published model's configuration, and [`checkpoint`] checks the tensors of a checkpoint
//! against it.

#![forbid(unsafe_code)]

pub mod checkpoint;
pub mod config;
pub mod gated_delta_net;
pub mod gated_residual;
pub mod model;
pub mod moe;
pub mod ngram_embedding;
pub mod rope;
pub mod sparse_attention;

mod shape;
