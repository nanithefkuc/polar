use crate::alloc_util::alloc_vec_filled;
use crate::error::Error;
use alloc::vec::Vec;

/// Reusable scratch workspace for polar encoding and info-bit extraction.
///
/// Prepared by [`Encoder::workspace`](super::Encoder::workspace) or
/// [`SystematicEncoder::workspace`](super::SystematicEncoder::workspace) and
/// reusable across any polar code with matching block length `N` without heap
/// allocations during steady-state encoding or extraction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodeWorkspace {
    pub(crate) buf_u: Vec<u8>,
    pub(crate) buf_v: Vec<u8>,
}

impl EncodeWorkspace {
    pub(crate) fn new_for_len(len: usize) -> Result<Self, Error> {
        let buf_u = alloc_vec_filled(len, 0u8)?;
        let buf_v = alloc_vec_filled(len, 0u8)?;
        Ok(Self { buf_u, buf_v })
    }

    /// Block length `N` for which this workspace is prepared.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.buf_u.len()
    }

    /// Returns `true` if this workspace has zero length.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.buf_u.is_empty()
    }

    /// Zeros all internal scratch buffers while preserving allocated capacity.
    #[inline]
    pub fn reset(&mut self) {
        self.buf_u.fill(0);
        self.buf_v.fill(0);
    }

    #[inline]
    #[track_caller]
    pub(crate) fn assert_compatible(&self, expected_len: usize, op: &str) {
        assert_eq!(
            self.buf_u.len(),
            expected_len,
            "{op}: workspace buffer length {} does not match code length {expected_len}",
            self.buf_u.len()
        );
        assert_eq!(
            self.buf_v.len(),
            expected_len,
            "{op}: workspace auxiliary buffer length {} does not match code length {expected_len}",
            self.buf_v.len()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_len_and_reset() {
        let mut ws = EncodeWorkspace::new_for_len(8).unwrap();
        assert_eq!(ws.len(), 8);
        assert!(!ws.is_empty());
        ws.buf_u.fill(1);
        ws.buf_v.fill(1);
        ws.reset();
        assert_eq!(ws.buf_u, [0; 8]);
        assert_eq!(ws.buf_v, [0; 8]);
    }
}
