//! Qwen4-35B-A3B for inspiral.
//!
//! This crate holds a CPU reference implementation of the model, one component at a time: Gated DeltaNet, the
//! sparse attention with its block indexer, the gated residual, the n-gram embedding and the mixture of experts.
//! Each component is checked against the outputs of Hugging Face transformers on small random configurations. The
//! MTP layer is left out: transformers does not run it, so nothing could check it.
//!
//! The reference is the ground truth for the GPU kernels. Its code favours clarity. It uses all cores, and its results
//! are the same bit for bit on any number of cores. 4,096 tokens through all layers of the published model, from an
//! EXL3 pack, take about two minutes of computing on 8 cores of a Ryzen AI Max+ PRO 395.
//!
//! Components so far: [`gated_delta_net`], [`gated_residual`], [`moe`], [`ngram_embedding`] and
//! [`sparse_attention`] with its [`rope`]. [`model`] joins them into the whole model, without the MTP layer, and runs
//! it with every part in memory or one layer at a time. [`config`] reads the published model's configuration, and
//! [`checkpoint`] checks the tensors of a checkpoint against it and gives its layers one at a time. [`rows`] is for
//! the matrices of which a pass reads only some rows. A checkpoint is in the layout of the published one, or it is a
//! pack of ExLlamaV3 in the EXL3 format. An [`expert_table`] names some of the experts of each layer.

#![forbid(unsafe_code)]

pub mod checkpoint;
pub mod config;
pub mod expert_table;
pub mod gated_delta_net;
pub mod gated_residual;
pub mod model;
pub mod moe;
pub mod ngram_embedding;
pub mod rope;
pub mod rows;
pub mod sparse_attention;

mod parallel;
mod quantized;
mod shape;
