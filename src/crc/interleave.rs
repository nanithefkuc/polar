//! Bijective outer input interleavers (including 3GPP TS 38.212 master-table subsequencing).

use crate::alloc_util::{alloc_vec_filled, try_reserve_vec};
use crate::error::Error;
use alloc::boxed::Box;

/// Bijective outer-code input interleaver mapping logical bits `c[0..K]`
/// to interleaved bits `c'[m] = c[perm[m]]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputInterleaver {
    perm: Box<[u32]>,
    inv: Box<[u32]>,
    is_identity: bool,
}

impl InputInterleaver {
    /// Constructs the identity interleaver on `0..len`.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::GeometryOverflow`] if `len` exceeds `u32::MAX`.
    /// - Returns [`Error::ReserveFailed`] if heap allocation fails.
    pub fn identity(len: usize) -> Result<Self, Error> {
        let len_u32 = u32::try_from(len).map_err(|_| Error::GeometryOverflow {
            count: len,
            factor: 1,
        })?;
        let mut perm = try_reserve_vec::<u32>(len)?;
        let mut inv = try_reserve_vec::<u32>(len)?;
        perm.extend(0..len_u32);
        inv.extend(0..len_u32);
        Ok(Self {
            perm: perm.into_boxed_slice(),
            inv: inv.into_boxed_slice(),
            is_identity: true,
        })
    }

    /// Constructs an [`InputInterleaver`] from an explicit forward permutation
    /// `perm` of `0..perm.len()`.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::GeometryOverflow`] if `perm.len()` exceeds `u32::MAX`.
    /// - Returns [`Error::InvalidRanking`] if any entry in `perm` is `>= perm.len()`.
    /// - Returns [`Error::DuplicateIndex`] if any coordinate repeats in `perm`.
    /// - Returns [`Error::ReserveFailed`] if heap allocation fails.
    pub fn from_permutation(perm: &[usize]) -> Result<Self, Error> {
        let len = perm.len();
        u32::try_from(len).map_err(|_| Error::GeometryOverflow {
            count: len,
            factor: 1,
        })?;

        let mut inv = alloc_vec_filled::<u32>(len, u32::MAX)?;
        let mut out_perm = try_reserve_vec::<u32>(len)?;
        let mut is_identity = true;

        for (position, &index) in perm.iter().enumerate() {
            if index >= len {
                return Err(Error::InvalidRanking { position, index });
            }
            if inv[index] != u32::MAX {
                return Err(Error::DuplicateIndex { index });
            }
            #[allow(clippy::cast_possible_truncation)]
            {
                inv[index] = position as u32;
                out_perm.push(index as u32);
            }
            if index != position {
                is_identity = false;
            }
        }

        Ok(Self {
            perm: out_perm.into_boxed_slice(),
            inv: inv.into_boxed_slice(),
            is_identity,
        })
    }

    /// Constructs an [`InputInterleaver`] of length `k` by filtering a master
    /// permutation table `master` according to 3GPP TS 38.212 §5.3.1.1:
    /// keeping entries `v >= master.len() - k` mapped to `v - (master.len() - k)`
    /// in order.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::InvalidDimension`] if `k > master.len()`.
    /// - Returns [`Error::InvalidRanking`] if any entry in `master` is `>= master.len()`.
    /// - Returns [`Error::DuplicateIndex`] if `master` contains duplicate entries.
    /// - Returns [`Error::ReserveFailed`] if heap allocation fails.
    pub fn from_master_subsequence(master: &[u8], k: usize) -> Result<Self, Error> {
        let max_len = master.len();
        if k > max_len {
            return Err(Error::InvalidDimension {
                length: max_len,
                dimension: k,
            });
        }

        let mut seen = alloc_vec_filled::<bool>(max_len, false)?;
        for (position, &entry) in master.iter().enumerate() {
            let index = usize::from(entry);
            if index >= max_len {
                return Err(Error::InvalidRanking { position, index });
            }
            if seen[index] {
                return Err(Error::DuplicateIndex { index });
            }
            seen[index] = true;
        }

        let delta = max_len - k;
        let mut perm = try_reserve_vec::<u32>(k)?;
        let mut inv = alloc_vec_filled::<u32>(k, 0)?;
        let mut is_identity = true;

        for &entry in master {
            let val = usize::from(entry);
            if val >= delta {
                let mapped = val - delta;
                let out_pos = perm.len();
                if mapped != out_pos {
                    is_identity = false;
                }
                #[allow(clippy::cast_possible_truncation)]
                {
                    perm.push(mapped as u32);
                    inv[mapped] = out_pos as u32;
                }
            }
        }

        Ok(Self {
            perm: perm.into_boxed_slice(),
            inv: inv.into_boxed_slice(),
            is_identity,
        })
    }

    /// Constructs the 3GPP TS 38.212 §5.3.1.1 downlink input interleaver of
    /// length `k` (`0..=164`) from [`crate::nr::PI_IL_MAX`].
    ///
    /// # Errors
    ///
    /// - Returns [`Error::InvalidDimension`] if `k > 164`.
    /// - Returns [`Error::ReserveFailed`] if heap allocation fails.
    pub fn nr_downlink(k: usize) -> Result<Self, Error> {
        Self::from_master_subsequence(&crate::nr::PI_IL_MAX, k)
    }

    /// Returns the interleaved block length `K`.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.perm.len()
    }

    /// Returns `true` if `self.len() == 0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.perm.is_empty()
    }

    /// Returns `true` if this interleaver acts as the identity permutation.
    #[inline]
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.is_identity
    }

    /// Forward permutation slice `perm`, where `dst[m] = src[perm[m]]`.
    #[inline]
    #[must_use]
    pub fn perm(&self) -> &[u32] {
        &self.perm
    }

    /// Inverse permutation slice `inv`, where `dst[t] = src[inv[t]]`.
    #[inline]
    #[must_use]
    pub fn inv_perm(&self) -> &[u32] {
        &self.inv
    }

    /// Interleaves `src` (`len == self.len()`) into `dst` (`len == self.len()`)
    /// via `dst[m] = src[self.perm()[m]]` with zero heap allocation.
    ///
    /// # Panics
    ///
    /// Panics if `src.len() != self.len()` or `dst.len() != self.len()`,
    /// before mutating `dst`.
    #[track_caller]
    pub fn interleave_into(&self, src: &[u8], dst: &mut [u8]) {
        let k = self.len();
        assert_eq!(
            src.len(),
            k,
            "InputInterleaver::interleave_into: src length {} does not match interleaver length {k}",
            src.len()
        );
        assert_eq!(
            dst.len(),
            k,
            "InputInterleaver::interleave_into: dst length {} does not match interleaver length {k}",
            dst.len()
        );
        if self.is_identity {
            dst.copy_from_slice(src);
            return;
        }
        for (out, &idx) in dst.iter_mut().zip(self.perm.iter()) {
            *out = src[idx as usize];
        }
    }

    /// Deinterleaves `src` (`len == self.len()`) into `dst` (`len == self.len()`)
    /// via `dst[t] = src[self.inv_perm()[t]]` with zero heap allocation.
    ///
    /// # Panics
    ///
    /// Panics if `src.len() != self.len()` or `dst.len() != self.len()`,
    /// before mutating `dst`.
    #[track_caller]
    pub fn deinterleave_into(&self, src: &[u8], dst: &mut [u8]) {
        let k = self.len();
        assert_eq!(
            src.len(),
            k,
            "InputInterleaver::deinterleave_into: src length {} does not match interleaver length {k}",
            src.len()
        );
        assert_eq!(
            dst.len(),
            k,
            "InputInterleaver::deinterleave_into: dst length {} does not match interleaver length {k}",
            dst.len()
        );
        if self.is_identity {
            dst.copy_from_slice(src);
            return;
        }
        for (out, &idx) in dst.iter_mut().zip(self.inv.iter()) {
            *out = src[idx as usize];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn identity_and_permutation_round_trip() {
        let empty = InputInterleaver::identity(0).unwrap();
        assert_eq!(empty.len(), 0);
        assert!(empty.is_empty());
        assert!(empty.is_identity());
        empty.interleave_into(&[], &mut []);
        empty.deinterleave_into(&[], &mut []);

        let id = InputInterleaver::from_permutation(&[0, 1, 2, 3]).unwrap();
        assert_eq!(id, InputInterleaver::identity(4).unwrap());
        assert!(id.is_identity());
        assert!(!id.is_empty());

        let pi = InputInterleaver::from_permutation(&[2, 0, 3, 1]).unwrap();
        assert!(!pi.is_identity());
        assert_eq!(pi.perm(), &[2, 0, 3, 1]);
        assert_eq!(pi.inv_perm(), &[1, 3, 0, 2]);

        let src = [10u8, 20, 30, 40];
        let mut ilv = [0u8; 4];
        let mut deilv = [0u8; 4];
        pi.interleave_into(&src, &mut ilv);
        assert_eq!(ilv, [30, 10, 40, 20]);
        pi.deinterleave_into(&ilv, &mut deilv);
        assert_eq!(deilv, src);
    }

    #[test]
    fn master_subsequence_matches_ts_38_212_rule() {
        let master = [2u8, 0, 4, 1, 5, 3];
        // delta = 6 - 4 = 2 => keep {2, 4, 5, 3} -> [0, 2, 3, 1]
        let sub4 = InputInterleaver::from_master_subsequence(&master, 4).unwrap();
        assert_eq!(sub4.perm(), &[0, 2, 3, 1]);
        assert_eq!(sub4.inv_perm(), &[0, 3, 1, 2]);

        let sub0 = InputInterleaver::from_master_subsequence(&master, 0).unwrap();
        assert_eq!(sub0, InputInterleaver::identity(0).unwrap());

        let sub6 = InputInterleaver::from_master_subsequence(&master, 6).unwrap();
        assert_eq!(sub6.perm(), &[2, 0, 4, 1, 5, 3]);

        // Round-trip for every valid subsequence length.
        for k in 0..=master.len() {
            let ilv = InputInterleaver::from_master_subsequence(&master, k).unwrap();
            let src: alloc::vec::Vec<u8> = (0..k).map(|i| i as u8).collect();
            let mut mid = vec![0u8; k];
            let mut back = vec![0u8; k];
            ilv.interleave_into(&src, &mut mid);
            ilv.deinterleave_into(&mid, &mut back);
            assert_eq!(back, src);
        }
    }

    #[test]
    fn interleaver_error_validation() {
        assert_eq!(
            InputInterleaver::from_permutation(&[0, 3, 1]),
            Err(Error::InvalidRanking {
                position: 1,
                index: 3
            })
        );
        assert_eq!(
            InputInterleaver::from_permutation(&[1, 1, 0]),
            Err(Error::DuplicateIndex { index: 1 })
        );
        assert_eq!(
            InputInterleaver::from_master_subsequence(&[0, 1, 2], 4),
            Err(Error::InvalidDimension {
                length: 3,
                dimension: 4
            })
        );
        assert_eq!(
            InputInterleaver::from_master_subsequence(&[0, 5, 1], 2),
            Err(Error::InvalidRanking {
                position: 1,
                index: 5
            })
        );
        assert_eq!(
            InputInterleaver::from_master_subsequence(&[1, 1, 0], 2),
            Err(Error::DuplicateIndex { index: 1 })
        );
    }

    #[test]
    fn nr_downlink_subsequence_round_trip_and_bounds() {
        let ilv_0 = InputInterleaver::nr_downlink(0).unwrap();
        assert_eq!(ilv_0, InputInterleaver::identity(0).unwrap());

        for k in [1usize, 25, 39, 64, 164] {
            let ilv = InputInterleaver::nr_downlink(k).unwrap();
            assert_eq!(ilv.len(), k);
            let src: alloc::vec::Vec<u8> = (0..k).map(|i| (i & 1) as u8).collect();
            let mut interleaved = vec![0u8; k];
            let mut recovered = vec![0u8; k];
            ilv.interleave_into(&src, &mut interleaved);
            ilv.deinterleave_into(&interleaved, &mut recovered);
            assert_eq!(recovered, src);
        }

        // First few entries for K = 164 match PI_IL_MAX verbatim.
        let full = InputInterleaver::nr_downlink(164).unwrap();
        assert_eq!(full.perm()[..6], [0, 2, 4, 7, 9, 14]);
        assert!(!full.is_identity());

        // K = 25 keeps entries >= 139 shifted down by 139: 139->0, 140->1, 141->2, ...
        let k25 = InputInterleaver::nr_downlink(25).unwrap();
        assert_eq!(k25.perm()[..5], [0, 1, 2, 3, 4]);

        assert_eq!(
            InputInterleaver::nr_downlink(165),
            Err(Error::InvalidDimension {
                length: 164,
                dimension: 165,
            })
        );
    }

    #[test]
    #[should_panic(
        expected = "InputInterleaver::interleave_into: dst length 3 does not match interleaver length 4"
    )]
    fn interleave_panics_on_length_mismatch() {
        let ilv = InputInterleaver::identity(4).unwrap();
        let mut dst = [0u8; 3];
        ilv.interleave_into(&[0, 1, 2, 3], &mut dst);
    }

    #[test]
    #[should_panic(
        expected = "InputInterleaver::deinterleave_into: src length 2 does not match interleaver length 4"
    )]
    fn deinterleave_panics_on_length_mismatch() {
        let ilv = InputInterleaver::identity(4).unwrap();
        let mut dst = [0u8; 4];
        ilv.deinterleave_into(&[0, 1], &mut dst);
    }
}
