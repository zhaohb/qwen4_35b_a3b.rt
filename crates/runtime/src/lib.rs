//! Engine runtime: weights resident in GPU-visible memory and the decode step.
pub mod cpu;
pub mod engine;
pub mod kvcpu;
pub mod offload;
pub mod weights;
