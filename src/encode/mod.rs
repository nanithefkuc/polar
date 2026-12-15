//! Non-systematic, universal recursive static systematic, and coordinate-extraction encoders.

mod extract;
mod static_enc;
mod systematic;
mod workspace;

pub use extract::extract_info_bits_into;
pub use static_enc::Encoder;
pub use systematic::SystematicEncoder;
pub use workspace::EncodeWorkspace;
