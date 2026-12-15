//! Core polar code presentations (`PolarCode`, `AffineCode`), causal constraints,
//! syndrome checking workspaces, and bit/field-element conversions.

mod affine;
mod bits;
mod constraint;
mod linear;

pub use affine::AffineCode;
pub(crate) use bits::validate_bits_slice;
pub use bits::{bits_to_word_into, word_to_bits_into};
pub(crate) use constraint::CodeRepr;
pub use constraint::{CheckWorkspace, Constraint, PolarPresentation};
pub use linear::PolarCode;
