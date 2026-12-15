//! Convolutional (PAC), cyclic parity-check (PC-Polar), and causal dynamic precoders.

mod pac;
mod pc;

pub use pac::{DEFAULT_DEPENDENCY_LIMIT, Pac};
pub use pc::ParityChecks;
