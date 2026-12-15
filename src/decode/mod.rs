//! Single-path SC, list SCL, CA-SCL, and prepared serial/parallel batch decoders.

mod batch;
mod outcome;
mod sc;
mod scl;

pub use batch::{
    BatchScWorkspaces, BatchSclWorkspaces, decode_sc_batch_into, decode_scl_batch_into,
};
#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
pub use batch::{decode_sc_batch_par_into, decode_scl_batch_par_into};
pub use outcome::{Outcome, OuterCheckStatus, Report};
pub use sc::{ScDecoder, ScWorkspace};
pub use scl::{SclDecoder, SclWorkspace};
