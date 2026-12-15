//! Polar rate matching, Boolean-lattice shortening certification, dematching, and HARQ combining.

mod binary;
mod plan;

pub use binary::{Harq, dematch_into, transmit_bits_into, transmit_word_into};
pub use plan::{MAX_EVIDENCE_OBS, RatePlan};
