use super::constraint::{
    CheckWorkspace, CodeRepr, Constraint, PolarPresentation, contains_bits_into,
    eval_constraints_into, private,
};
use super::linear::PolarCode;
use crate::error::Error;
use crate::precode::Pac;
use sc_engine::tree::PolarTree;

/// Affine coset polar code over natural-order binary Arıkan transforms.
///
/// Unlike [`PolarCode`], `AffineCode` accepts nonzero static frozen bits
/// (`FrozenOne`) and nonzero causal affine constants (`Causal { constant: true, .. }`),
/// and intentionally does not implement `linear_code` subspace traits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffineCode {
    repr: CodeRepr,
}

impl AffineCode {
    /// Constructs an affine polar code from length-`len` transform-input constraints.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::InvalidDimension`] if `len` is not a nonzero power of two or
    ///   `constraints.len() != len`.
    /// - Returns [`Error::Engine`] if any `Causal` constraint has a non-causal (`>= i`) or
    ///   duplicate dependency.
    /// - Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`] if capacity bounds
    ///   or heap reservations fail.
    pub fn from_constraints(len: usize, constraints: &[Constraint]) -> Result<Self, Error> {
        Ok(Self {
            repr: CodeRepr::from_constraints(len, constraints)?,
        })
    }

    /// Converts a homogeneous linear [`PolarCode`] into an [`AffineCode`] coset view.
    #[inline]
    #[must_use]
    pub fn from_polar_code(code: PolarCode) -> Self {
        Self {
            repr: code.into_repr(),
        }
    }

    /// Mother block length `N`.
    #[inline]
    #[must_use]
    pub const fn length(&self) -> usize {
        self.repr.len
    }

    /// Information dimension `K` (number of `Free` coordinates).
    #[inline]
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.repr.dimension()
    }

    /// Number of constrained transform-input coordinates (`N - K`).
    #[inline]
    #[must_use]
    pub fn check_count(&self) -> usize {
        self.repr.check_count()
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

    /// Constrained check coordinates in strictly ascending order (`len == check_count()`).
    #[inline]
    #[must_use]
    pub fn check_indices(&self) -> &[u32] {
        &self.repr.check_indices
    }

    /// Parity-check coordinates inherited from a PC-Polar [`PolarCode`], or empty.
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

    /// Reports whether transform-input coordinate `index` is constrained.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.length()`.
    #[inline]
    #[must_use]
    #[track_caller]
    pub fn is_frozen(&self, index: usize) -> bool {
        self.repr.is_frozen(index, "AffineCode::is_frozen")
    }

    /// Boolean mask of constrained coordinates (`true` at frozen/causal indices, `false` at free).
    #[inline]
    #[must_use]
    pub fn frozen_mask(&self) -> &[bool] {
        &self.repr.is_frozen
    }

    /// Borrows an attached [`Pac`] precoder if converted from a PAC [`PolarCode`].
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

    /// Reports whether canonical unpacked bytes `bits` (`0 | 1`) lie in this affine coset.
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
        contains_bits_into(&self.repr, bits, ws, "AffineCode::contains_bits_into")
    }

    /// Evaluates affine constraint residuals of unpacked bytes `bits` (`0 | 1`) into `out_syndrome`.
    ///
    /// Output entries follow [`AffineCode::check_indices`] order (`0` indicates a satisfied check).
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
            "AffineCode::syndrome_bits_into",
        )
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn fingerprint(&self) -> u64 {
        self.repr.fingerprint()
    }
}

impl From<PolarCode> for AffineCode {
    #[inline]
    fn from(code: PolarCode) -> Self {
        Self::from_polar_code(code)
    }
}

impl private::Sealed for AffineCode {}

#[allow(private_interfaces)]
impl private::PolarReprAccess for AffineCode {
    #[inline]
    fn repr(&self) -> &CodeRepr {
        &self.repr
    }
}

impl PolarPresentation for AffineCode {}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use sc_engine::tree::polar_transform_in_place;

    #[test]
    fn static_and_causal_affine_membership() {
        let code = AffineCode::from_constraints(
            4,
            &[
                Constraint::FrozenOne,
                Constraint::Free,
                Constraint::Free,
                Constraint::Causal {
                    constant: true,
                    dependencies: vec![1, 2],
                },
            ],
        )
        .unwrap();
        assert_eq!(code.length(), 4);
        assert_eq!(code.dimension(), 2);
        assert_eq!(code.check_count(), 2);
        assert!(!code.is_static());
        assert_eq!(code.free_indices(), &[1, 2]);
        assert_eq!(code.check_indices(), &[0, 3]);
        assert!(code.pc_coords().is_empty());
        assert!(code.pac().is_none());
        assert_eq!(code.tree().len(), 4);
        assert_eq!(code.frozen_mask(), &[true, false, false, true]);
        assert!(code.is_frozen(0));
        assert!(!code.is_frozen(1));

        let mut ws = code.check_workspace().unwrap();
        // Zero vector is NOT in affine coset.
        assert!(!code.contains_bits_into(&[0, 0, 0, 0], &mut ws).unwrap());

        // u = [1, 1, 0, 1 ^ 1 ^ 0 = 0] -> x = u * G_4
        let mut x = [1, 1, 0, 0];
        polar_transform_in_place(&mut x);
        assert!(code.contains_bits_into(&x, &mut ws).unwrap());

        let mut residual = [1u8; 2];
        code.syndrome_bits_into(&x, &mut residual, &mut ws).unwrap();
        assert_eq!(residual, [0, 0]);

        code.syndrome_bits_into(&[0, 0, 0, 0], &mut residual, &mut ws)
            .unwrap();
        assert_eq!(residual, [1, 1]);
    }

    #[test]
    fn convert_from_polar_code() {
        let linear =
            PolarCode::from_constraints(2, &[Constraint::FrozenZero, Constraint::Free]).unwrap();
        let fp = linear.fingerprint();
        let affine = AffineCode::from_polar_code(linear);
        assert_eq!(affine.length(), 2);
        assert_eq!(affine.dimension(), 1);
        assert!(affine.is_static());
        assert_eq!(affine.fingerprint(), fp);
        let mut ws = affine.check_workspace().unwrap();
        assert!(affine.contains_bits_into(&[1, 1], &mut ws).unwrap());
        assert!(!affine.contains_bits_into(&[1, 0], &mut ws).unwrap());
    }

    #[test]
    #[should_panic(expected = "AffineCode::is_frozen: coordinate 2 out of bounds for length 2")]
    fn affine_is_frozen_panics_oob() {
        let code =
            AffineCode::from_constraints(2, &[Constraint::FrozenOne, Constraint::Free]).unwrap();
        let _ = code.is_frozen(2);
    }
}
