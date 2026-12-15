//! Non-reflected MSB-first CRC generation, verification, input interleavers, and CA-SCL policies.

mod interleave;
mod plan;
mod poly;

pub use interleave::InputInterleaver;
pub use plan::{CrcPlan, CrcPolicy, CrcWorkspace};
pub use poly::Crc;
