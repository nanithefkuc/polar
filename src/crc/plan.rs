//! Outer CRC attachment plans, reusable zero-alloc workspaces, and causal constraint compilation.

use crate::alloc_util::{alloc_boxed_filled, alloc_vec_filled, try_reserve_vec};
use crate::code::Constraint;
use crate::construction::FrozenSet;
use crate::crc::poly::build_crc_table;
use crate::crc::{Crc, InputInterleaver};
use crate::error::Error;
use alloc::boxed::Box;
use alloc::vec::Vec;

#[derive(Debug, Clone)]
enum CrcTable {
    Static(&'static [u32; 256]),
    Owned(Box<[u32; 256]>),
}

impl CrcTable {
    fn for_crc(crc: Crc) -> Result<Self, Error> {
        if let Some(table) = crc.static_table() {
            Ok(Self::Static(table))
        } else {
            let mut boxed = alloc_boxed_filled(256, 0u32)?;
            boxed.copy_from_slice(&build_crc_table(crc.degree() as u8, crc.feedback_mask()));
            let arr: Box<[u32; 256]> = boxed
                .try_into()
                .expect("256-entry CRC table length is exact");
            Ok(Self::Owned(arr))
        }
    }

    #[inline]
    fn as_array(&self) -> &[u32; 256] {
        match self {
            Self::Static(t) => t,
            Self::Owned(t) => t,
        }
    }
}

/// Policy governing how CRC parity checks integrate with the inner polar decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrcPolicy {
    /// Leave CRC coordinates unconstrained in the inner polar code and verify
    /// surviving SCL list candidates after decoding (`CA-SCL`).
    PostList,
    /// Compile CRC parity equations directly into causal dynamic affine
    /// constraints inside the polar transform tree.
    CausalAffine,
}

/// Reusable scratch buffer for zero-allocation steady-state CRC encoding,
/// verification, and payload extraction via [`CrcPlan`].
#[derive(Debug, Clone)]
pub struct CrcWorkspace {
    pub(crate) buf: Vec<u8>,
}

impl CrcWorkspace {
    /// Returns the total coded length (`payload_len + degree`) owned by this workspace.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Returns `true` if `self.len() == 0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Clears all buffered scratch bits to `0` without releasing capacity.
    #[inline]
    pub fn reset(&mut self) {
        self.buf.fill(0);
    }
}

impl PartialEq for CrcTable {
    fn eq(&self, other: &Self) -> bool {
        self.as_array() == other.as_array()
    }
}

impl Eq for CrcTable {}

/// Prepared outer CRC attachment, interleaving, verification, and causal
/// compilation plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrcPlan {
    crc: Crc,
    interleaver: InputInterleaver,
    policy: CrcPolicy,
    table: CrcTable,
}

impl CrcPlan {
    /// Constructs a [`CrcPlan`] pairing `crc` with `interleaver` and `policy`.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::InvalidDimension`] if `interleaver.len() < crc.degree()`.
    /// - Returns [`Error::ReserveFailed`] if custom CRC table allocation fails.
    pub fn new(crc: Crc, interleaver: InputInterleaver, policy: CrcPolicy) -> Result<Self, Error> {
        if interleaver.len() < crc.degree() {
            return Err(Error::InvalidDimension {
                length: interleaver.len(),
                dimension: crc.degree(),
            });
        }
        let table = CrcTable::for_crc(crc)?;
        Ok(Self {
            crc,
            interleaver,
            policy,
            table,
        })
    }

    /// Returns the uncoded payload bit count `A = coded_len() - crc().degree()`.
    #[inline]
    #[must_use]
    pub fn payload_len(&self) -> usize {
        self.interleaver.len() - self.crc.degree()
    }

    /// Returns the total CRC-coded outer length `K = A + r = interleaver().len()`.
    #[inline]
    #[must_use]
    pub fn coded_len(&self) -> usize {
        self.interleaver.len()
    }

    /// Returns the configured CRC polynomial specification.
    #[inline]
    #[must_use]
    pub fn crc(&self) -> Crc {
        self.crc
    }

    /// Returns the outer input interleaver.
    #[inline]
    #[must_use]
    pub fn interleaver(&self) -> &InputInterleaver {
        &self.interleaver
    }

    /// Returns the configured CRC integration policy.
    #[inline]
    #[must_use]
    pub fn policy(&self) -> CrcPolicy {
        self.policy
    }

    /// Allocates a [`CrcWorkspace`] sized for `self.coded_len()`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] if heap allocation fails.
    pub fn workspace(&self) -> Result<CrcWorkspace, Error> {
        let buf = alloc_vec_filled::<u8>(self.coded_len(), 0)?;
        Ok(CrcWorkspace { buf })
    }

    /// Appends CRC parity bits to `payload` and writes the interleaved `coded_len()`
    /// outer bits into `out_interleaved_k` with zero heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBit`] if any byte in `payload` exceeds `1`,
    /// before mutating `out_interleaved_k`.
    ///
    /// # Panics
    ///
    /// Panics if `payload.len() != self.payload_len()`,
    /// `out_interleaved_k.len() != self.coded_len()`, or
    /// `ws.len() != self.coded_len()`, before mutating `out_interleaved_k` or `ws`.
    #[track_caller]
    pub fn encode_into(
        &self,
        payload: &[u8],
        out_interleaved_k: &mut [u8],
        ws: &mut CrcWorkspace,
    ) -> Result<(), Error> {
        assert_eq!(
            payload.len(),
            self.payload_len(),
            "CrcPlan::encode_into: payload length {} does not match expected {}",
            payload.len(),
            self.payload_len()
        );
        assert_eq!(
            out_interleaved_k.len(),
            self.coded_len(),
            "CrcPlan::encode_into: output length {} does not match coded length {}",
            out_interleaved_k.len(),
            self.coded_len()
        );
        assert_eq!(
            ws.len(),
            self.coded_len(),
            "CrcPlan::encode_into: workspace length {} does not match coded length {}",
            ws.len(),
            self.coded_len()
        );

        self.crc
            .append_with_table_into(payload, &mut ws.buf, self.table.as_array())?;
        self.interleaver.interleave_into(&ws.buf, out_interleaved_k);
        Ok(())
    }

    /// Deinterleaves `interleaved_k` and verifies its CRC parity bits with zero
    /// heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBit`] if any byte in `interleaved_k` exceeds `1`.
    ///
    /// # Panics
    ///
    /// Panics if `interleaved_k.len() != self.coded_len()` or
    /// `ws.len() != self.coded_len()`.
    #[track_caller]
    pub fn verify_interleaved(
        &self,
        interleaved_k: &[u8],
        ws: &mut CrcWorkspace,
    ) -> Result<bool, Error> {
        assert_eq!(
            interleaved_k.len(),
            self.coded_len(),
            "CrcPlan::verify_interleaved: input length {} does not match coded length {}",
            interleaved_k.len(),
            self.coded_len()
        );
        assert_eq!(
            ws.len(),
            self.coded_len(),
            "CrcPlan::verify_interleaved: workspace length {} does not match coded length {}",
            ws.len(),
            self.coded_len()
        );

        self.interleaver
            .deinterleave_into(interleaved_k, &mut ws.buf);
        self.crc.verify_with_table(&ws.buf, self.table.as_array())
    }

    /// Deinterleaves `interleaved_k` and copies its `payload_len()` payload bits
    /// into `out_payload` with zero heap allocation.
    ///
    /// # Panics
    ///
    /// Panics if `interleaved_k.len() != self.coded_len()`,
    /// `out_payload.len() != self.payload_len()`, or
    /// `ws.len() != self.coded_len()`, before mutating `out_payload` or `ws`.
    #[track_caller]
    pub fn extract_payload_into(
        &self,
        interleaved_k: &[u8],
        out_payload: &mut [u8],
        ws: &mut CrcWorkspace,
    ) {
        assert_eq!(
            interleaved_k.len(),
            self.coded_len(),
            "CrcPlan::extract_payload_into: input length {} does not match coded length {}",
            interleaved_k.len(),
            self.coded_len()
        );
        assert_eq!(
            out_payload.len(),
            self.payload_len(),
            "CrcPlan::extract_payload_into: output length {} does not match payload length {}",
            out_payload.len(),
            self.payload_len()
        );
        assert_eq!(
            ws.len(),
            self.coded_len(),
            "CrcPlan::extract_payload_into: workspace length {} does not match coded length {}",
            ws.len(),
            self.coded_len()
        );

        self.interleaver
            .deinterleave_into(interleaved_k, &mut ws.buf);
        out_payload.copy_from_slice(&ws.buf[..self.payload_len()]);
    }

    /// Compiles this CRC and interleaver schedule over `base_frozen` into a
    /// length-`base_frozen.length()` vector of causal transform-input [`Constraint`]s.
    ///
    /// Un-interleaved outer coordinate `t in 0..coded_len()` maps to transform
    /// coordinate `p(t) = base_frozen.info_indices()[interleaver.inv_perm()[t]]`.
    /// Payload coordinates `p(0..payload_len())` remain [`Constraint::Free`];
    /// frozen coordinates outside `info_indices` become [`Constraint::FrozenZero`];
    /// and each CRC parity coordinate `p(payload_len() + s)` becomes
    /// [`Constraint::Causal`] (or [`Constraint::FrozenZero`]/[`Constraint::FrozenOne`]
    /// when its payload dependency set is empty) with `constant` matching the
    /// all-zero-payload CRC bit (capturing any `prefix_ones` or `xor_mask` offset).
    ///
    /// # Errors
    ///
    /// - Returns [`Error::InvalidDimension`] if `base_frozen.dimension() != self.coded_len()`.
    /// - Returns [`Error::NonCausalParity`] if any CRC parity coordinate `target = p(A + s)`
    ///   depends on a payload coordinate `dep = p(j) >= target`.
    /// - Returns [`Error::ReserveFailed`] if heap allocation fails.
    pub fn to_causal_constraints(&self, base_frozen: &FrozenSet) -> Result<Vec<Constraint>, Error> {
        let n = base_frozen.length();
        let coded_len = self.coded_len();
        if base_frozen.dimension() != coded_len {
            return Err(Error::InvalidDimension {
                length: n,
                dimension: base_frozen.dimension(),
            });
        }

        let payload_len = self.payload_len();
        let r = self.crc.degree();
        let info_indices = base_frozen.info_indices();
        let inv_perm = self.interleaver.inv_perm();

        // Compute the linear CRC remainder row_masks[j] = D^r * D^{A - 1 - j} mod g(D)
        // in O(A) backwards shift steps, plus the affine constant vector on all-zero payload.
        let const_reg = self
            .crc
            .compute_all_zero_with_table(payload_len, self.table.as_array());
        let mut row_masks = alloc_vec_filled::<u32>(payload_len, 0)?;
        if payload_len > 0 {
            let mask_r = self.crc.mask_r();
            let feedback = self.crc.feedback_mask();
            let shift_msb = r - 1;
            let mut reg = feedback;
            row_masks[payload_len - 1] = reg;
            for j in (0..payload_len - 1).rev() {
                let msb = (reg >> shift_msb) & 1;
                reg = (reg << 1) & mask_r;
                if msb != 0 {
                    reg ^= feedback;
                }
                row_masks[j] = reg;
            }
        }

        let mut constraints = alloc_vec_filled::<Constraint>(n, Constraint::FrozenZero)?;
        for &coord in info_indices {
            constraints[coord as usize] = Constraint::Free;
        }

        for s in 0..r {
            let target = info_indices[inv_perm[payload_len + s] as usize] as usize;
            let bit_pos = r - 1 - s;
            let const_bit = ((const_reg >> bit_pos) & 1) != 0;

            let mut count = 0usize;
            for (j, &mask) in row_masks.iter().enumerate() {
                if ((mask >> bit_pos) & 1) != 0 {
                    let dep = info_indices[inv_perm[j] as usize] as usize;
                    if dep >= target {
                        return Err(Error::NonCausalParity {
                            target,
                            dependency: dep,
                        });
                    }
                    count += 1;
                }
            }

            if count == 0 {
                constraints[target] = if const_bit {
                    Constraint::FrozenOne
                } else {
                    Constraint::FrozenZero
                };
            } else {
                let mut deps = try_reserve_vec::<usize>(count)?;
                for (j, &mask) in row_masks.iter().enumerate() {
                    if ((mask >> bit_pos) & 1) != 0 {
                        deps.push(info_indices[inv_perm[j] as usize] as usize);
                    }
                }
                deps.sort_unstable();
                constraints[target] = Constraint::Causal {
                    constant: const_bit,
                    dependencies: deps,
                };
            }
        }

        Ok(constraints)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::construction::from_frozen_mask;
    use alloc::vec;

    fn verify_compiled_constraints(
        plan: &CrcPlan,
        frozen: &FrozenSet,
        constraints: &[Constraint],
        payload: &[u8],
    ) {
        let mut ws = plan.workspace().unwrap();
        let mut interleaved = vec![0u8; plan.coded_len()];
        plan.encode_into(payload, &mut interleaved, &mut ws)
            .unwrap();

        let mut u = vec![0u8; frozen.length()];
        for (&coord, &bit) in frozen.info_indices().iter().zip(interleaved.iter()) {
            u[coord as usize] = bit;
        }

        for (idx, (c, &ui)) in constraints.iter().zip(u.iter()).enumerate() {
            match c {
                Constraint::Free => {}
                Constraint::FrozenZero => assert_eq!(ui, 0, "expected u[{idx}] == 0"),
                Constraint::FrozenOne => assert_eq!(ui, 1, "expected u[{idx}] == 1"),
                Constraint::Causal {
                    constant,
                    dependencies,
                } => {
                    let mut rhs = u8::from(*constant);
                    for &dep in dependencies {
                        assert!(dep < idx, "non-causal dependency {dep} >= {idx}");
                        rhs ^= u[dep];
                    }
                    assert_eq!(ui, rhs, "CRC constraint mismatch at coordinate {idx}");
                }
            }
        }
    }

    #[test]
    fn crc_plan_encode_verify_extract_round_trip() {
        let crc = Crc::crc11();
        let perm = [14usize, 0, 7, 13, 2, 10, 5, 12, 1, 8, 4, 11, 3, 9, 6];
        let ilv = InputInterleaver::from_permutation(&perm).unwrap();
        let plan = CrcPlan::new(crc, ilv, CrcPolicy::PostList).unwrap();

        assert_eq!(plan.payload_len(), 4);
        assert_eq!(plan.coded_len(), 15);
        assert_eq!(plan.crc(), crc);
        assert_eq!(plan.policy(), CrcPolicy::PostList);
        assert_eq!(plan.interleaver().len(), 15);

        let mut ws = plan.workspace().unwrap();
        assert_eq!(ws.len(), 15);
        assert!(!ws.is_empty());

        let payload = [1u8, 0, 1, 1];
        let mut interleaved = [0u8; 15];
        plan.encode_into(&payload, &mut interleaved, &mut ws)
            .unwrap();
        assert!(plan.verify_interleaved(&interleaved, &mut ws).unwrap());

        let mut extracted = [0u8; 4];
        plan.extract_payload_into(&interleaved, &mut extracted, &mut ws);
        assert_eq!(extracted, payload);

        // Bit flip in interleaved block causes verification failure.
        interleaved[5] ^= 1;
        assert!(!plan.verify_interleaved(&interleaved, &mut ws).unwrap());

        ws.reset();
        assert_eq!(ws.buf, vec![0u8; 15]);
    }

    #[test]
    fn crc_plan_rejects_short_interleaver_and_invalid_payload_bits() {
        let ilv_short = InputInterleaver::identity(5).unwrap();
        assert_eq!(
            CrcPlan::new(Crc::crc6(), ilv_short, CrcPolicy::CausalAffine),
            Err(Error::InvalidDimension {
                length: 5,
                dimension: 6
            })
        );

        let ilv_exact = InputInterleaver::identity(6).unwrap();
        let plan_empty_payload = CrcPlan::new(Crc::crc6(), ilv_exact, CrcPolicy::PostList).unwrap();
        assert_eq!(plan_empty_payload.payload_len(), 0);
        let mut ws = plan_empty_payload.workspace().unwrap();
        let mut out = [9u8; 6];
        plan_empty_payload
            .encode_into(&[], &mut out, &mut ws)
            .unwrap();
        assert_eq!(out, [0u8; 6]);
        assert!(
            plan_empty_payload
                .verify_interleaved(&out, &mut ws)
                .unwrap()
        );

        // Invalid bit in payload leaves output untouched.
        let plan = CrcPlan::new(
            Crc::crc6(),
            InputInterleaver::identity(8).unwrap(),
            CrcPolicy::PostList,
        )
        .unwrap();
        let mut ws2 = plan.workspace().unwrap();
        let mut out2 = [5u8; 8];
        assert_eq!(
            plan.encode_into(&[0, 3], &mut out2, &mut ws2),
            Err(Error::InvalidBit { index: 1, value: 3 })
        );
        assert_eq!(out2, [5u8; 8]);
    }

    #[test]
    #[should_panic(
        expected = "CrcPlan::encode_into: workspace length 6 does not match coded length 8"
    )]
    fn encode_panics_on_mismatched_workspace() {
        let plan6 = CrcPlan::new(
            Crc::crc6(),
            InputInterleaver::identity(6).unwrap(),
            CrcPolicy::PostList,
        )
        .unwrap();
        let mut bad_ws = plan6.workspace().unwrap();
        let plan8 = CrcPlan::new(
            Crc::crc6(),
            InputInterleaver::identity(8).unwrap(),
            CrcPolicy::PostList,
        )
        .unwrap();
        let mut out = [0u8; 8];
        let _ = plan8.encode_into(&[0, 1], &mut out, &mut bad_ws);
    }

    #[test]
    #[should_panic(
        expected = "CrcPlan::extract_payload_into: output length 3 does not match payload length 2"
    )]
    fn extract_panics_on_wrong_payload_len() {
        let plan = CrcPlan::new(
            Crc::crc6(),
            InputInterleaver::identity(8).unwrap(),
            CrcPolicy::PostList,
        )
        .unwrap();
        let mut ws = plan.workspace().unwrap();
        let mut out = [0u8; 3];
        plan.extract_payload_into(&[0; 8], &mut out, &mut ws);
    }

    #[test]
    fn causal_and_non_causal_crc_compilation() {
        // Dimension mismatch against FrozenSet.
        let frozen_mismatch = from_frozen_mask(&[true; 8]).unwrap();
        let plan_6 = CrcPlan::new(
            Crc::crc6(),
            InputInterleaver::identity(8).unwrap(),
            CrcPolicy::CausalAffine,
        )
        .unwrap();
        assert_eq!(
            plan_6.to_causal_constraints(&frozen_mismatch),
            Err(Error::InvalidDimension {
                length: 8,
                dimension: 0
            })
        );

        // Causal linear CRC-6 on N=16, A=6, K=12 with identity and causal permutation.
        let mut mask_16 = [false; 16];
        mask_16[..4].fill(true);
        let frozen_16 = from_frozen_mask(&mask_16).unwrap();

        let causal_plan = CrcPlan::new(
            Crc::crc6(),
            InputInterleaver::identity(12).unwrap(),
            CrcPolicy::CausalAffine,
        )
        .unwrap();
        let c_lin = causal_plan.to_causal_constraints(&frozen_16).unwrap();
        assert!(c_lin[0..4].iter().all(|c| *c == Constraint::FrozenZero));
        assert!(c_lin[4..10].iter().all(|c| *c == Constraint::Free));
        for constraint in &c_lin[10..16] {
            assert!(matches!(
                constraint,
                Constraint::Causal {
                    constant: false,
                    ..
                }
            ));
        }
        verify_compiled_constraints(&causal_plan, &frozen_16, &c_lin, &[1, 0, 1, 1, 0, 1]);
        verify_compiled_constraints(&causal_plan, &frozen_16, &c_lin, &[0, 0, 0, 0, 0, 0]);

        // Interleaver that reorders payload bits within 0..6 and parity bits within 6..12 stays causal.
        let perm_causal = [5usize, 2, 0, 4, 1, 3, 11, 6, 9, 7, 10, 8];
        let plan_perm_causal = CrcPlan::new(
            Crc::crc6(),
            InputInterleaver::from_permutation(&perm_causal).unwrap(),
            CrcPolicy::CausalAffine,
        )
        .unwrap();
        let c_perm = plan_perm_causal.to_causal_constraints(&frozen_16).unwrap();
        verify_compiled_constraints(&plan_perm_causal, &frozen_16, &c_perm, &[1, 1, 0, 1, 0, 1]);

        // Affine DCI CRC-24C with prefix_ones=true and nonzero RNTI mask on N=32, A=6, K=30.
        let mut mask_32 = [false; 32];
        mask_32[..2].fill(true);
        let frozen_32 = from_frozen_mask(&mask_32).unwrap();
        let dci_plan = CrcPlan::new(
            Crc::crc24c_dci(0xCAFE),
            InputInterleaver::identity(30).unwrap(),
            CrcPolicy::CausalAffine,
        )
        .unwrap();
        let c_dci = dci_plan.to_causal_constraints(&frozen_32).unwrap();
        verify_compiled_constraints(&dci_plan, &frozen_32, &c_dci, &[0, 0, 0, 0, 0, 0]);
        verify_compiled_constraints(&dci_plan, &frozen_32, &c_dci, &[1, 0, 1, 1, 1, 0]);

        // Empty-dependency parity bits canonicalize to FrozenZero / FrozenOne based on affine offset.
        // For A=1 and g(D)=D^4 + D + 1 (0b10011): e_0 remainder is D + 1 (bits 2,3 = 1; bits 0,1 = 0),
        // and all-zero payload with prefix_ones=true, xor_mask=0b1101 yields 0b0100 ^ 0b1101 = 0b1001.
        let affine_empty_dep = Crc::custom(4, 0b10011, true, 0b1101).unwrap();
        let mask_8 = [true, true, true, false, false, false, false, false];
        let frozen_8 = from_frozen_mask(&mask_8).unwrap();
        let plan_a1 = CrcPlan::new(
            affine_empty_dep,
            InputInterleaver::identity(5).unwrap(),
            CrcPolicy::CausalAffine,
        )
        .unwrap();
        let c_a1 = plan_a1.to_causal_constraints(&frozen_8).unwrap();
        verify_compiled_constraints(&plan_a1, &frozen_8, &c_a1, &[0]);
        verify_compiled_constraints(&plan_a1, &frozen_8, &c_a1, &[1]);
        assert_eq!(c_a1[4], Constraint::FrozenOne);
        assert_eq!(c_a1[5], Constraint::FrozenZero);

        // Non-causal interleaver: swap bit 0 and parity bit 6 (places p_0 before payload bits).
        let mut non_causal_perm: Vec<usize> = (0..12).collect();
        non_causal_perm.swap(0, 6);
        let non_causal_plan = CrcPlan::new(
            Crc::crc6(),
            InputInterleaver::from_permutation(&non_causal_perm).unwrap(),
            CrcPolicy::CausalAffine,
        )
        .unwrap();
        let err = non_causal_plan
            .to_causal_constraints(&frozen_16)
            .unwrap_err();
        assert!(matches!(
            err,
            Error::NonCausalParity { target: 4, dependency } if dependency >= 4
        ));
    }
}
