//! 3GPP 5G NR (TS 38.212 Release 18) single-block uplink, downlink, and DCI polar pipelines.

mod params;
mod plan;
mod tables;

pub use params::{Parameters, Profile, RateMode, mother_length, rate_mode};
pub use plan::NrPlan;
pub use tables::{PI_IL_MAX, Q_1024, SUBBLOCK_P};
