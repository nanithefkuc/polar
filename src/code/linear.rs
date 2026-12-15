use super::constraint::{
    CheckWorkspace, CodeRepr, Constraint, PolarPresentation, contains_bits_into, contains_word,
    eval_constraints_into, eval_word_syndrome_into, private,
};
use crate::construction::FrozenSet;
use crate::error::Error;
use crate::precode::{Pac, ParityChecks};
use linear_code::code::{Code, Dimension, Gf1, Membership, Symbol, Syndrome};
use sc_engine::tree::PolarTree;

/// Homogeneous linear polar code over [`Gf1`] in natural index order.
///
/// Represents static polar codes, causal parity-check polar (PC-Polar) codes,
/// polarization-adjusted convolutional (PAC) codes, and general homogeneous
/// causal linear constraints `u_i = xor_{j < i} u_j`.
///
/// Nonzero static or affine constants (`FrozenOne` or `Causal { constant: true, .. }`)
/// are rejected with [`Error::NonLinearConstraint`]; use [`AffineCode`](super::AffineCode)
/// for affine cosets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolarCode {
    repr: CodeRepr,
}

impl PolarCode {
    /// Constructs a static homogeneous polar code from a [`FrozenSet`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidDimension`], [`Error::GeometryOverflow`],
    /// [`Error::ReserveFailed`], or [`Error::Engine`] if the frozen set has
    /// invalid geometry or compilation fails.
    pub fn from_frozen_set(frozen: &FrozenSet) -> Result<Self, Error> {
        Ok(Self {
            repr: CodeRepr::from_frozen_set(frozen)?,
        })
    }

    /// Constructs a homogeneous linear polar code from length-`len` transform-input constraints.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::InvalidDimension`] if `len` is not a nonzero power of two or
    ///   `constraints.len() != len`.
    /// - Returns [`Error::NonLinearConstraint`] if any constraint carries a nonzero constant
    ///   (`FrozenOne` or `Causal { constant: true, .. }`).
    /// - Returns [`Error::Engine`] if any `Causal` constraint has a non-causal (`>= i`) or
    ///   duplicate dependency.
    /// - Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`] if capacity bounds
    ///   or heap reservations fail.
    pub fn from_constraints(len: usize, constraints: &[Constraint]) -> Result<Self, Error> {
        let repr = CodeRepr::from_constraints(len, constraints)?;
        if let Some(index) = repr.first_nonzero_index {
            return Err(Error::NonLinearConstraint { index });
        }
        Ok(Self { repr })
    }

    /// Constructs a homogeneous PAC polar code from a [`FrozenSet`] and convolutional precoder [`Pac`].
    ///
    /// Expands causal constraints up to `dependency_limit` to compile the decoding [`PolarTree`],
    /// while retaining [`Pac`] directly so membership and syndrome checks evaluate in
    /// `O(N log N + N d)` without storing an expanded constraint matrix.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DependencyLimit`] if expanded dependencies exceed `dependency_limit`,
    /// or [`Error::InvalidDimension`], [`Error::NonLinearConstraint`], [`Error::Engine`],
    /// [`Error::GeometryOverflow`], or [`Error::ReserveFailed`] on invalid parameters.
    pub fn from_pac(frozen: &FrozenSet, pac: &Pac, dependency_limit: usize) -> Result<Self, Error> {
        Ok(Self {
            repr: CodeRepr::from_pac(frozen, pac, dependency_limit)?,
        })
    }

    /// Constructs a homogeneous PC-Polar code from a validated [`ParityChecks`] plan.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonLinearConstraint`] if any check carries a nonzero constant,
    /// or [`Error::InvalidDimension`], [`Error::InvalidRanking`], [`Error::DuplicateIndex`],
    /// [`Error::Engine`], [`Error::GeometryOverflow`], or [`Error::ReserveFailed`] if the
    /// check plan is malformed.
    pub fn from_parity_checks(checks: &ParityChecks) -> Result<Self, Error> {
        Ok(Self {
            repr: CodeRepr::from_parity_checks(checks)?,
        })
    }

    /// Borrows the compiled [`PolarTree`] plan for SC/SCL decoding.
    #[inline]
    #[must_use]
    pub const fn tree(&self) -> &PolarTree {
        &self.repr.tree
    }

    /// Unconstrained information coordinates in strictly ascending order (`len == dimension()`).
    #[inline]
    #[must_use]
    pub fn free_indices(&self) -> &[u32] {
        &self.repr.free_indices
    }

    /// Constrained check coordinates (both frozen and causal) in strictly ascending order
    /// (`len == check_count()`).
    #[inline]
    #[must_use]
    pub fn check_indices(&self) -> &[u32] {
        &self.repr.check_indices
    }

    /// Parity-check coordinates registered by [`PolarCode::from_parity_checks`], or empty.
    #[inline]
    #[must_use]
    pub fn pc_coords(&self) -> &[u32] {
        &self.repr.pc_coords
    }

    /// Returns `true` if all constrained coordinates are static constants without precoding.
    #[inline]
    #[must_use]
    pub const fn is_static(&self) -> bool {
        self.repr.is_static
    }

    /// Reports whether transform-input coordinate `index` is constrained (frozen or causal).
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.length()`.
    #[inline]
    #[must_use]
    #[track_caller]
    pub fn is_frozen(&self, index: usize) -> bool {
        self.repr.is_frozen(index, "PolarCode::is_frozen")
    }

    /// Boolean mask of constrained coordinates (`true` at frozen/causal indices, `false` at free).
    #[inline]
    #[must_use]
    pub fn frozen_mask(&self) -> &[bool] {
        &self.repr.is_frozen
    }

    /// Borrows the attached [`Pac`] convolutional precoder if this code was built via
    /// [`PolarCode::from_pac`].
    #[inline]
    #[must_use]
    pub const fn pac(&self) -> Option<&Pac> {
        self.repr.pac.as_ref()
    }

    /// Allocates a reusable [`CheckWorkspace`] matching this code's block length.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] if scratch buffer reservation fails.
    pub fn check_workspace(&self) -> Result<CheckWorkspace, Error> {
        CheckWorkspace::new_for_len(self.repr.len)
    }

    /// Reports whether canonical unpacked bytes `bits` (`0 | 1`) form a valid codeword.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBit`] if any byte in `bits` is greater than `1`.
    ///
    /// # Panics
    ///
    /// Panics if `bits.len() != self.length()` or `ws` has incompatible length.
    #[track_caller]
    pub fn contains_bits_into(&self, bits: &[u8], ws: &mut CheckWorkspace) -> Result<bool, Error> {
        contains_bits_into(&self.repr, bits, ws, "PolarCode::contains_bits_into")
    }

    /// Evaluates the constraint syndrome of unpacked bytes `bits` (`0 | 1`) into `out_syndrome`.
    ///
    /// Output entries follow [`PolarCode::check_indices`] order (`0` indicates a satisfied check).
    /// Validates `bits` before mutating `out_syndrome`, performing zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBit`] if any byte in `bits` is greater than `1`.
    ///
    /// # Panics
    ///
    /// Panics if `bits.len() != self.length()`, `out_syndrome.len() != self.check_count()`,
    /// or `ws` has incompatible length.
    #[track_caller]
    pub fn syndrome_bits_into(
        &self,
        bits: &[u8],
        out_syndrome: &mut [u8],
        ws: &mut CheckWorkspace,
    ) -> Result<(), Error> {
        eval_constraints_into(
            &self.repr,
            bits,
            out_syndrome,
            ws,
            "PolarCode::syndrome_bits_into",
        )
    }

    #[inline]
    pub(crate) fn into_repr(self) -> CodeRepr {
        self.repr
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn fingerprint(&self) -> u64 {
        self.repr.fingerprint()
    }
}

impl private::Sealed for PolarCode {}

#[allow(private_interfaces)]
impl private::PolarReprAccess for PolarCode {
    #[inline]
    fn repr(&self) -> &CodeRepr {
        &self.repr
    }
}

impl PolarPresentation for PolarCode {}

impl Code for PolarCode {
    type Field = Gf1;

    #[inline]
    fn length(&self) -> usize {
        self.repr.len
    }
}

impl Dimension for PolarCode {
    #[inline]
    fn dimension(&self) -> usize {
        self.repr.dimension()
    }
}

impl Membership for PolarCode {
    type Workspace = CheckWorkspace;
    type Error = Error;

    fn membership_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        self.check_workspace()
    }

    #[track_caller]
    fn contains(
        &self,
        word: &[Symbol<Self>],
        workspace: &mut Self::Workspace,
    ) -> Result<bool, Self::Error> {
        Ok(contains_word(
            &self.repr,
            word,
            workspace,
            "PolarCode::contains",
        ))
    }
}

impl Syndrome for PolarCode {
    type Workspace = CheckWorkspace;
    type Error = Error;

    #[inline]
    fn check_count(&self) -> usize {
        self.repr.check_count()
    }

    fn syndrome_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        self.check_workspace()
    }

    #[track_caller]
    fn syndrome_into(
        &self,
        word: &[Symbol<Self>],
        out: &mut [Symbol<Self>],
        workspace: &mut Self::Workspace,
    ) -> Result<(), Self::Error> {
        eval_word_syndrome_into(&self.repr, word, out, workspace, "PolarCode::syndrome_into");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::bits_to_word_into;
    use alloc::vec;
    use fgf::Elem;
    use sc_engine::tree::polar_transform_in_place;

    #[test]
    fn rejects_nonlinear_constraints() {
        assert_eq!(
            PolarCode::from_constraints(2, &[Constraint::FrozenOne, Constraint::Free]).unwrap_err(),
            Error::NonLinearConstraint { index: 0 }
        );
        assert_eq!(
            PolarCode::from_constraints(
                4,
                &[
                    Constraint::FrozenZero,
                    Constraint::Free,
                    Constraint::Causal {
                        constant: true,
                        dependencies: vec![1],
                    },
                    Constraint::Free,
                ],
            )
            .unwrap_err(),
            Error::NonLinearConstraint { index: 2 }
        );
    }

    #[test]
    fn static_endpoints_and_traits() {
        // N = 1, K = 0
        let zero1 = PolarCode::from_constraints(1, &[Constraint::FrozenZero]).unwrap();
        assert_eq!(zero1.length(), 1);
        assert_eq!(zero1.dimension(), 0);
        assert_eq!(zero1.check_count(), 1);
        assert!(zero1.is_static());
        assert!(zero1.is_frozen(0));
        let mut ws1 = zero1.membership_workspace().unwrap();
        assert!(zero1.contains_bits_into(&[0], &mut ws1).unwrap());
        assert!(!zero1.contains_bits_into(&[1], &mut ws1).unwrap());

        // N = 1, K = 1
        let full1 = PolarCode::from_constraints(1, &[Constraint::Free]).unwrap();
        assert_eq!(full1.length(), 1);
        assert_eq!(full1.dimension(), 1);
        assert_eq!(full1.check_count(), 0);
        assert!(!full1.is_frozen(0));
        assert!(full1.contains_bits_into(&[1], &mut ws1).unwrap());
        full1.syndrome_bits_into(&[1], &mut [], &mut ws1).unwrap();

        // N = 8, K = 4 static polar code
        let code = PolarCode::from_constraints(
            8,
            &[
                Constraint::FrozenZero,
                Constraint::FrozenZero,
                Constraint::FrozenZero,
                Constraint::Free,
                Constraint::FrozenZero,
                Constraint::Free,
                Constraint::Free,
                Constraint::Free,
            ],
        )
        .unwrap();
        assert_eq!(code.length(), 8);
        assert_eq!(code.dimension(), 4);
        assert_eq!(code.check_count(), 4);
        assert_eq!(code.free_indices(), &[3, 5, 6, 7]);
        assert_eq!(code.check_indices(), &[0, 1, 2, 4]);
        assert_eq!(code.pc_coords(), &[]);
        assert!(code.pac().is_none());
        assert_eq!(code.tree().len(), 8);
        assert_eq!(
            code.frozen_mask(),
            &[true, true, true, false, true, false, false, false]
        );

        let mut ws = code.check_workspace().unwrap();
        let mut x = [0, 0, 0, 1, 0, 0, 1, 1];
        polar_transform_in_place(&mut x);
        assert!(code.contains_bits_into(&x, &mut ws).unwrap());

        let mut word = [Elem::<Gf1>::ZERO; 8];
        bits_to_word_into(&x, &mut word).unwrap();
        assert!(code.contains(&word, &mut ws).unwrap());
        let mut syn_word = [Elem::<Gf1>::ONE; 4];
        code.syndrome_into(&word, &mut syn_word, &mut ws).unwrap();
        assert_eq!(syn_word, [Elem::<Gf1>::ZERO; 4]);

        // Perturb a check position in u and verify syndrome highlights that exact check.
        let mut bad_u = [0, 0, 1, 1, 0, 0, 1, 1];
        polar_transform_in_place(&mut bad_u);
        let mut syn_bits = [0u8; 4];
        code.syndrome_bits_into(&bad_u, &mut syn_bits, &mut ws)
            .unwrap();
        assert_eq!(syn_bits, [0, 0, 1, 0]);
        assert!(!code.contains_bits_into(&bad_u, &mut ws).unwrap());

        // InvalidBit leaves out_syndrome untouched.
        let mut sentinel = [9u8; 4];
        assert_eq!(
            code.syndrome_bits_into(&[0, 1, 2, 0, 0, 0, 0, 0], &mut sentinel, &mut ws),
            Err(Error::InvalidBit { index: 2, value: 2 })
        );
        assert_eq!(sentinel, [9u8; 4]);
    }

    #[test]
    fn causal_linear_membership_and_syndrome() {
        // u = [0, u1, u2, u1 ^ u2]
        let code = PolarCode::from_constraints(
            4,
            &[
                Constraint::FrozenZero,
                Constraint::Free,
                Constraint::Free,
                Constraint::Causal {
                    constant: false,
                    dependencies: vec![2, 1],
                },
            ],
        )
        .unwrap();
        assert!(!code.is_static());
        assert_eq!(code.free_indices(), &[1, 2]);
        assert_eq!(code.check_indices(), &[0, 3]);
        assert_eq!(code.dimension(), 2);
        assert_eq!(code.check_count(), 2);

        let mut ws = code.check_workspace().unwrap();
        let mut u = [0, 1, 1, 0];
        polar_transform_in_place(&mut u);
        assert!(code.contains_bits_into(&u, &mut ws).unwrap());

        let mut syn = [1u8; 2];
        code.syndrome_bits_into(&u, &mut syn, &mut ws).unwrap();
        assert_eq!(syn, [0, 0]);

        let mut bad = [0, 1, 1, 1];
        polar_transform_in_place(&mut bad);
        assert!(!code.contains_bits_into(&bad, &mut ws).unwrap());
        code.syndrome_bits_into(&bad, &mut syn, &mut ws).unwrap();
        assert_eq!(syn, [0, 1]);
    }

    #[test]
    #[should_panic(expected = "PolarCode::is_frozen: coordinate 4 out of bounds for length 4")]
    fn is_frozen_panics_oob() {
        let code = PolarCode::from_constraints(4, &[const { Constraint::Free }; 4]).unwrap();
        let _ = code.is_frozen(4);
    }

    #[test]
    #[should_panic(expected = "does not match code length")]
    fn workspace_mismatch_panics() {
        let code = PolarCode::from_constraints(4, &[const { Constraint::Free }; 4]).unwrap();
        let other = PolarCode::from_constraints(2, &[const { Constraint::Free }; 2]).unwrap();
        let mut ws = other.check_workspace().unwrap();
        let _ = code.contains_bits_into(&[0, 0, 0, 0], &mut ws);
    }
}
