//! Qwen4-35B-A3B for inspiral.
//!
//! This crate will hold a CPU reference implementation of the model, one component at a time: Gated DeltaNet, the
//! sparse attention with its block indexer, the gated residual, the n-gram embedding, the MoE router and the MTP
//! layer. Each component is checked against the outputs of Hugging Face transformers on small random configurations.
//!
//! The reference favours clarity over speed. It is the ground truth for the GPU kernels and the calibration front
//! end of the EXL3 converter.

#![forbid(unsafe_code)]
