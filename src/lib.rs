//! Natural-order binary polar codes: static, CRC-aided, parity-check,
//! polarization-adjusted convolutional (PAC), and 5G NR single-block codes.
//!
//! `polar` composes successive-cancellation and list decoding engines from
//! `sc-engine`, finite-field and bit-representation primitives from `fgf`,
//! linear-code capability contracts from `linear-code`, likelihoods and widened
//! evidence accumulators from `softmetric`, and coordinate rate-matching
//! schedules from `ratematch` inside `#![forbid(unsafe_code)]` and `#![no_std]`
//! + `alloc`.

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

mod alloc_util;
pub mod code;
pub mod construction;
pub mod crc;
pub mod decode;
pub mod encode;
pub mod error;
pub mod nr;
pub mod precode;
pub mod rate;
