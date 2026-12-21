use super::workspace::EncodeWorkspace;
use crate::code::{CodeRepr, PolarCode, PolarPresentation, bits_to_word_into, validate_bits_slice};
use crate::error::Error;
use core::fmt;
use fgf::Elem;
use linear_code::code::{Encoder as EncoderTrait, Gf1, Symbol};
use sc_engine::tree::polar_transform_in_place;

/// Systematic encoder for static polar codes.
///
/// Uses the two-transform Arıkan/Vangala fast path for homogeneous (`FrozenZero`)
/// codes whose information set is upward-closed (decreasing/monotone frozen set)
/// in the natural-order Boolean lattice, and falls back to the universal
/// `O(N log N)` recursive Plotkin solver with pure-subtree pruning for
/// non-monotone frozen sets and static affine (`FrozenOne`) codes.
pub struct SystematicEncoder<'c, C: PolarPresentation = PolarCode> {
    code: &'c C,
    monotone_fast_path: bool,
}

impl<C: PolarPresentation> Clone for SystematicEncoder<'_, C> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<C: PolarPresentation> Copy for SystematicEncoder<'_, C> {}

impl<C: PolarPresentation> fmt::Debug for SystematicEncoder<'_, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let repr = self.code.repr();
        f.debug_struct("SystematicEncoder")
            .field("length", &repr.len)
            .field("dimension", &repr.dimension())
            .finish_non_exhaustive()
    }
}

impl<C: PolarPresentation + PartialEq> PartialEq for SystematicEncoder<'_, C> {
    fn eq(&self, other: &Self) -> bool {
        self.code == other.code
    }
}

impl<C: PolarPresentation + Eq> Eq for SystematicEncoder<'_, C> {}

impl<'c, C: PolarPresentation> SystematicEncoder<'c, C> {
    /// Creates a systematic encoder for a static polar code presentation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidDimension`] if `code` has dynamic causal parity or
    /// convolutional precoding (`!code.is_static()`).
    pub fn new(code: &'c C) -> Result<Self, Error> {
        let repr = code.repr();
        if !repr.is_static {
            return Err(Error::InvalidDimension {
                length: repr.len,
                dimension: repr.dimension(),
            });
        }
        let monotone_fast_path =
            !repr.has_nonzero_constant && is_upward_closed_info_set(&repr.is_frozen);
        Ok(Self {
            code,
            monotone_fast_path,
        })
    }

    /// Borrows the underlying static code presentation.
    #[inline]
    #[must_use]
    pub const fn code(&self) -> &'c C {
        self.code
    }

    /// Allocates a reusable [`EncodeWorkspace`] matching this encoder's block length.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] if scratch buffer reservation fails.
    pub fn workspace(&self) -> Result<EncodeWorkspace, Error> {
        EncodeWorkspace::new_for_len(self.code.repr().len)
    }

    /// Systematically encodes unpacked bytes `message` (`0 | 1`) into codeword `out_x`
    /// such that `out_x[free_indices[j]] == message[j]` and `(out_x * G_N)[F] == f`.
    ///
    /// Validates `message` before mutating `out_x`, performing zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBit`] if any byte in `message` is greater than `1`.
    ///
    /// # Panics
    ///
    /// Panics if `message.len() != dimension`, `out_x.len() != length`, or
    /// `ws` was prepared for a different block length.
    #[track_caller]
    pub fn encode_bits_into(
        &self,
        message: &[u8],
        out_x: &mut [u8],
        ws: &mut EncodeWorkspace,
    ) -> Result<(), Error> {
        let repr = self.code.repr();
        let n = repr.len;
        let k = repr.free_indices.len();
        assert_eq!(
            message.len(),
            k,
            "SystematicEncoder::encode_bits_into: message length {} does not match dimension {k}",
            message.len()
        );
        assert_eq!(
            out_x.len(),
            n,
            "SystematicEncoder::encode_bits_into: out_x length {} does not match code length {n}",
            out_x.len()
        );
        ws.assert_compatible(n, "SystematicEncoder::encode_bits_into");
        validate_bits_slice(message)?;

        if self.monotone_fast_path {
            if k == n {
                out_x.copy_from_slice(message);
            } else if k == 0 {
                out_x.fill(0);
            } else {
                out_x.fill(0);
                for (&coord, &bit) in repr.free_indices.iter().zip(message) {
                    out_x[coord as usize] = bit;
                }
                encode_monotone_two_transform(out_x, &repr.check_indices);
            }
            return Ok(());
        }

        populate_frozen_u(repr, &mut ws.buf_u);
        for (&coord, &bit) in repr.free_indices.iter().zip(message) {
            out_x[coord as usize] = bit;
        }
        solve_systematic(out_x, &repr.is_frozen, &ws.buf_u, repr.has_nonzero_constant);
        Ok(())
    }

    /// Systematically encodes typed `Elem<Gf1>` message symbols into codeword `out`.
    ///
    /// # Errors
    ///
    /// Infallible after validation; returns `Result` for uniform trait compatibility.
    ///
    /// # Panics
    ///
    /// Panics if `message.len() != dimension`, `out.len() != length`, or
    /// `ws` was prepared for a different block length.
    #[track_caller]
    pub fn encode_into(
        &self,
        message: &[Elem<Gf1>],
        out: &mut [Elem<Gf1>],
        ws: &mut EncodeWorkspace,
    ) -> Result<(), Error> {
        let repr = self.code.repr();
        let n = repr.len;
        let k = repr.free_indices.len();
        assert_eq!(
            message.len(),
            k,
            "SystematicEncoder::encode_into: message length {} does not match dimension {k}",
            message.len()
        );
        assert_eq!(
            out.len(),
            n,
            "SystematicEncoder::encode_into: output length {} does not match code length {n}",
            out.len()
        );
        ws.assert_compatible(n, "SystematicEncoder::encode_into");

        if self.monotone_fast_path {
            if k == n {
                out.copy_from_slice(message);
                return Ok(());
            }
            if k == 0 {
                out.fill(Elem::<Gf1>::ZERO);
                return Ok(());
            }
            ws.buf_v.fill(0);
            for (&coord, &sym) in repr.free_indices.iter().zip(message) {
                ws.buf_v[coord as usize] = u8::from(!sym.is_zero());
            }
            encode_monotone_two_transform(&mut ws.buf_v, &repr.check_indices);
            return bits_to_word_into(&ws.buf_v, out);
        }

        populate_frozen_u(repr, &mut ws.buf_u);
        for (&coord, &sym) in repr.free_indices.iter().zip(message) {
            ws.buf_v[coord as usize] = u8::from(!sym.is_zero());
        }
        solve_systematic(
            &mut ws.buf_v,
            &repr.is_frozen,
            &ws.buf_u,
            repr.has_nonzero_constant,
        );
        bits_to_word_into(&ws.buf_v, out)
    }

    /// Extracts the systematic `K` information bits directly from codeword estimate `x_hat`.
    ///
    /// Validates `x_hat` before mutating `out_message`, performing zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBit`] if any byte in `x_hat` is greater than `1`.
    ///
    /// # Panics
    ///
    /// Panics if `x_hat.len() != length` or `out_message.len() != dimension`.
    #[track_caller]
    pub fn extract_info_bits_into(
        &self,
        x_hat: &[u8],
        out_message: &mut [u8],
    ) -> Result<(), Error> {
        let repr = self.code.repr();
        let n = repr.len;
        let k = repr.free_indices.len();
        assert_eq!(
            x_hat.len(),
            n,
            "SystematicEncoder::extract_info_bits_into: x_hat length {} does not match code length {n}",
            x_hat.len()
        );
        assert_eq!(
            out_message.len(),
            k,
            "SystematicEncoder::extract_info_bits_into: out_message length {} does not match dimension {k}",
            out_message.len()
        );
        validate_bits_slice(x_hat)?;
        for (dst, &coord) in out_message.iter_mut().zip(repr.free_indices.iter()) {
            *dst = x_hat[coord as usize];
        }
        Ok(())
    }
}

impl EncoderTrait for SystematicEncoder<'_, PolarCode> {
    type Code = PolarCode;
    type Workspace = EncodeWorkspace;
    type Error = Error;

    fn code(&self) -> &Self::Code {
        self.code
    }

    fn encoder_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        self.workspace()
    }

    #[track_caller]
    fn encode_into(
        &self,
        message: &[Symbol<Self::Code>],
        out: &mut [Symbol<Self::Code>],
        workspace: &mut Self::Workspace,
    ) -> Result<(), Self::Error> {
        SystematicEncoder::encode_into(self, message, out, workspace)
    }
}

/// Returns `true` iff the free set `A = {i : !is_frozen[i]}` is upward-closed
/// under the natural-order Boolean lattice (`i in A` and `(i & j) == i => j in A`),
/// which implies `(G_N)_{F, A} = 0` so the Arıkan/Vangala two-transform encoder is exact.
fn is_upward_closed_info_set(is_frozen: &[bool]) -> bool {
    let n = is_frozen.len();
    let stages = n.trailing_zeros();
    for b in 0..stages {
        let bit = 1usize << b;
        for block in is_frozen.chunks_exact(bit << 1) {
            let (lo, hi) = block.split_at(bit);
            for (&f_lo, &f_hi) in lo.iter().zip(hi.iter()) {
                if !f_lo && f_hi {
                    return false;
                }
            }
        }
    }
    true
}

#[inline]
fn encode_monotone_two_transform(buf: &mut [u8], check_indices: &[u32]) {
    polar_transform_in_place(buf);
    for &coord in check_indices {
        buf[coord as usize] = 0;
    }
    polar_transform_in_place(buf);
}

#[inline]
fn populate_frozen_u(repr: &CodeRepr, frozen_u: &mut [u8]) {
    frozen_u.fill(0);
    if repr.has_nonzero_constant {
        for (k, &coord) in repr.check_indices.iter().enumerate() {
            frozen_u[coord as usize] = repr.check_constants[k];
        }
    }
}

/// Universal `O(N log N)` recursive Plotkin systematic polar solver with pure-subtree pruning.
///
/// Precondition: `slice_x` holds desired `x[i] = m_i` at all `!is_frozen[i]` indices,
/// and `frozen_u[i]` holds the static frozen value `f_i` at all `is_frozen[i]` indices.
/// Postcondition: `slice_x` holds the unique codeword `x = u * G_N` satisfying both
/// `x[i] == m_i` on free indices and `u[i] == f_i` on frozen indices.
fn solve_systematic(slice_x: &mut [u8], is_frozen: &[bool], frozen_u: &[u8], has_nonzero: bool) {
    let len = slice_x.len();
    debug_assert_eq!(is_frozen.len(), len);
    debug_assert_eq!(frozen_u.len(), len);
    if len == 1 {
        if is_frozen[0] {
            slice_x[0] = frozen_u[0];
        }
        return;
    }

    // Pure-frozen subtree: x = frozen_u * G_len (or all zeros when homogeneous).
    if !is_frozen.contains(&false) {
        if has_nonzero {
            slice_x.copy_from_slice(frozen_u);
            polar_transform_in_place(slice_x);
        } else {
            slice_x.fill(0);
        }
        return;
    }

    // Pure-free subtree: unconstrained u = x * G_len, so desired systematic x is already exact.
    if !is_frozen.contains(&true) {
        return;
    }

    let half = len / 2;
    let (left, right) = slice_x.split_at_mut(half);
    let (frozen_left, frozen_right) = is_frozen.split_at(half);
    let (u_left, u_right) = frozen_u.split_at(half);

    // 1. Solve right half directly: x_R = u_R * G_{N/2}
    solve_systematic(right, frozen_right, u_right, has_nonzero);

    // 2. Shift left systematic targets by x_R (frozen lanes are overwritten in steps 3-4).
    for (dst, &rhs) in left.iter_mut().zip(right.iter()) {
        *dst ^= rhs;
    }

    // 3. Solve left half for u_L * G_{N/2} = x_L ^ x_R
    solve_systematic(left, frozen_left, u_left, has_nonzero);

    // 4. Recover x_L = (u_L * G_{N/2}) ^ x_R
    for (dst, &rhs) in left.iter_mut().zip(right.iter()) {
        *dst ^= rhs;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::{AffineCode, Constraint};
    use alloc::vec;
    use alloc::vec::Vec;
    use linear_code::code::{Code, Dimension, Membership};
    use sc_engine::tree::polar_transform_in_place;

    #[test]
    fn rejects_dynamic_codes() {
        let dyn_linear = PolarCode::from_constraints(
            4,
            &[
                Constraint::FrozenZero,
                Constraint::Free,
                Constraint::Free,
                Constraint::Causal {
                    constant: false,
                    dependencies: vec![1, 2],
                },
            ],
        )
        .unwrap();
        assert_eq!(
            SystematicEncoder::new(&dyn_linear).unwrap_err(),
            Error::InvalidDimension {
                length: 4,
                dimension: 2
            }
        );

        let dyn_affine = AffineCode::from_constraints(
            4,
            &[
                Constraint::FrozenOne,
                Constraint::Free,
                Constraint::Free,
                Constraint::Causal {
                    constant: true,
                    dependencies: vec![1],
                },
            ],
        )
        .unwrap();
        assert!(SystematicEncoder::new(&dyn_affine).is_err());
    }

    #[test]
    fn hand_checked_n4_homogeneous_and_affine() {
        // N = 4, A = {0, 1, 3}, F = {2}, m = [0, 0, 1]
        let linear = PolarCode::from_constraints(
            4,
            &[
                Constraint::Free,
                Constraint::Free,
                Constraint::FrozenZero,
                Constraint::Free,
            ],
        )
        .unwrap();
        let sys = SystematicEncoder::new(&linear).unwrap();
        let mut ws = sys.workspace().unwrap();
        let mut x = [9u8; 4];
        sys.encode_bits_into(&[0, 0, 1], &mut x, &mut ws).unwrap();
        assert_eq!(x, [0, 0, 1, 1]);
        let mut u = x;
        polar_transform_in_place(&mut u);
        assert_eq!(u, [0, 1, 0, 1]);

        let affine = AffineCode::from_constraints(
            4,
            &[
                Constraint::Free,
                Constraint::Free,
                Constraint::FrozenOne,
                Constraint::Free,
            ],
        )
        .unwrap();
        let sys_aff = SystematicEncoder::new(&affine).unwrap();
        sys_aff
            .encode_bits_into(&[0, 0, 1], &mut x, &mut ws)
            .unwrap();
        assert_eq!(x, [0, 0, 0, 1]);
        let mut u_aff = x;
        polar_transform_in_place(&mut u_aff);
        assert_eq!(u_aff, [1, 1, 1, 1]);
        let mut chk_ws = affine.check_workspace().unwrap();
        assert!(affine.contains_bits_into(&x, &mut chk_ws).unwrap());
    }

    #[test]
    fn exhaustive_all_masks_n1_n2_n4_and_n8() {
        for &n in &[1usize, 2, 4, 8] {
            let mask_count = 1usize << n;
            for mask in 0..mask_count {
                let mut constraints = Vec::with_capacity(n);
                let mut frozen_vals = Vec::with_capacity(n);
                for bit in 0..n {
                    if (mask >> bit) & 1 == 1 {
                        // Mix FrozenZero and FrozenOne for affine coverage on even/odd bits
                        if (mask ^ bit).is_multiple_of(3) {
                            constraints.push(Constraint::FrozenOne);
                            frozen_vals.push(1u8);
                        } else {
                            constraints.push(Constraint::FrozenZero);
                            frozen_vals.push(0u8);
                        }
                    } else {
                        constraints.push(Constraint::Free);
                        frozen_vals.push(0u8);
                    }
                }

                let code = AffineCode::from_constraints(n, &constraints).unwrap();
                let sys = SystematicEncoder::new(&code).unwrap();
                let mut ws = sys.workspace().unwrap();
                let mut chk_ws = code.check_workspace().unwrap();
                let k = code.dimension();
                let msg_count = if n <= 4 { 1usize << k } else { 7.min(1 << k) };

                for m_idx in 0..msg_count {
                    let msg: Vec<u8> = (0..k)
                        .map(|j| {
                            if n <= 4 {
                                ((m_idx >> j) & 1) as u8
                            } else {
                                (((m_idx * 5 + j * 3 + 1) >> 1) & 1) as u8
                            }
                        })
                        .collect();
                    let mut x = vec![7u8; n];
                    sys.encode_bits_into(&msg, &mut x, &mut ws).unwrap();
                    assert!(code.contains_bits_into(&x, &mut chk_ws).unwrap());

                    let mut u = x.clone();
                    polar_transform_in_place(&mut u);
                    for (i, &expected) in frozen_vals.iter().enumerate() {
                        if code.is_frozen(i) {
                            assert_eq!(u[i], expected);
                        }
                    }

                    let mut extracted = vec![0u8; k];
                    sys.extract_info_bits_into(&x, &mut extracted).unwrap();
                    assert_eq!(extracted, msg);
                }
            }
        }
    }

    #[test]
    fn large_n256_systematic_and_linear_trait() {
        let n = 256usize;
        let constraints: Vec<Constraint> = (0..n)
            .map(|i| {
                if i.count_ones() >= 4 || i.is_multiple_of(3) {
                    Constraint::Free
                } else {
                    Constraint::FrozenZero
                }
            })
            .collect();
        let code = PolarCode::from_constraints(n, &constraints).unwrap();
        let sys = SystematicEncoder::new(&code).unwrap();
        assert_eq!(sys.code().length(), n);
        let k = sys.code().dimension();

        let mut ws = EncoderTrait::encoder_workspace(&sys).unwrap();
        let mut chk_ws = code.membership_workspace().unwrap();

        let msg: Vec<Elem<Gf1>> = (0..k)
            .map(|i| {
                if (i * 7 + 2).is_multiple_of(5) {
                    Elem::<Gf1>::ONE
                } else {
                    Elem::<Gf1>::ZERO
                }
            })
            .collect();
        let mut cw = vec![Elem::<Gf1>::ZERO; n];
        EncoderTrait::encode_into(&sys, &msg, &mut cw, &mut ws).unwrap();
        assert!(code.contains(&cw, &mut chk_ws).unwrap());

        let msg_bits: Vec<u8> = msg.iter().map(|s| u8::from(!s.is_zero())).collect();
        let mut cw_bits = vec![0u8; n];
        sys.encode_bits_into(&msg_bits, &mut cw_bits, &mut ws)
            .unwrap();
        for (j, &coord) in code.free_indices().iter().enumerate() {
            assert_eq!(cw_bits[coord as usize], msg_bits[j]);
            assert_eq!(u8::from(!cw[coord as usize].is_zero()), msg_bits[j]);
        }
        let mut extracted = vec![0u8; k];
        sys.extract_info_bits_into(&cw_bits, &mut extracted)
            .unwrap();
        assert_eq!(extracted, msg_bits);

        // InvalidBit leaves out_x untouched
        let mut bad_msg = msg_bits;
        bad_msg[0] = 2;
        let mut sentinel = vec![4u8; n];
        assert_eq!(
            sys.encode_bits_into(&bad_msg, &mut sentinel, &mut ws),
            Err(Error::InvalidBit { index: 0, value: 2 })
        );
        assert!(sentinel.iter().all(|&b| b == 4));
    }

    #[test]
    fn monotone_fast_path_matches_recursive_solver() {
        use crate::construction::{FrozenSet, polarization_weight};

        // Check endpoints K=0 and K=N on both bit and Elem<Gf1> paths.
        for (n, all_free) in [(1usize, false), (1, true), (16, false), (16, true)] {
            let mask = vec![!all_free; n];
            let constraints: Vec<Constraint> = mask
                .iter()
                .map(|&f| {
                    if f {
                        Constraint::FrozenZero
                    } else {
                        Constraint::Free
                    }
                })
                .collect();
            let code = PolarCode::from_constraints(n, &constraints).unwrap();
            let sys = SystematicEncoder::new(&code).unwrap();
            assert!(sys.monotone_fast_path);
            let mut ws = sys.workspace().unwrap();
            let k = code.dimension();
            let msg: Vec<u8> = (0..k).map(|i| (i & 1) as u8).collect();
            let msg_w: Vec<Elem<Gf1>> = msg
                .iter()
                .map(|&b| {
                    if b == 0 {
                        Elem::<Gf1>::ZERO
                    } else {
                        Elem::<Gf1>::ONE
                    }
                })
                .collect();
            let mut fast_x = vec![9u8; n];
            let mut fast_w = vec![Elem::<Gf1>::ZERO; n];
            sys.encode_bits_into(&msg, &mut fast_x, &mut ws).unwrap();
            sys.encode_into(&msg_w, &mut fast_w, &mut ws).unwrap();

            let mut ref_x = vec![0u8; n];
            let zeros = vec![0u8; n];
            for (&coord, &bit) in code.free_indices().iter().zip(&msg) {
                ref_x[coord as usize] = bit;
            }
            solve_systematic(&mut ref_x, code.frozen_mask(), &zeros, false);
            assert_eq!(fast_x, ref_x);
            for (i, &sym) in fast_w.iter().enumerate() {
                assert_eq!(u8::from(!sym.is_zero()), ref_x[i]);
            }
        }

        // All monotone and non-monotone masks for N=1,2,4,8 match solve_systematic.
        for &n in &[1usize, 2, 4, 8] {
            for mask in 0..(1usize << n) {
                let is_frozen: Vec<bool> = (0..n).map(|b| ((mask >> b) & 1) == 1).collect();
                let constraints: Vec<Constraint> = is_frozen
                    .iter()
                    .map(|&f| {
                        if f {
                            Constraint::FrozenZero
                        } else {
                            Constraint::Free
                        }
                    })
                    .collect();
                let code = PolarCode::from_constraints(n, &constraints).unwrap();
                let sys = SystematicEncoder::new(&code).unwrap();
                let mut ws = sys.workspace().unwrap();
                let k = code.dimension();
                let msg: Vec<u8> = (0..k).map(|j| (((mask + j * 3) >> 1) & 1) as u8).collect();
                let mut actual = vec![0u8; n];
                sys.encode_bits_into(&msg, &mut actual, &mut ws).unwrap();
                let mut expected = vec![0u8; n];
                let zeros = vec![0u8; n];
                for (&coord, &bit) in code.free_indices().iter().zip(&msg) {
                    expected[coord as usize] = bit;
                }
                solve_systematic(&mut expected, code.frozen_mask(), &zeros, false);
                assert_eq!(actual, expected, "n={n} mask={mask}");
            }
        }

        for (n, k) in [(256usize, 128usize), (1024usize, 512usize)] {
            let order = polarization_weight(n).unwrap();
            let frozen = FrozenSet::from_order(&order, k).unwrap();
            let code = PolarCode::from_frozen_set(&frozen).unwrap();
            let sys = SystematicEncoder::new(&code).unwrap();
            assert!(sys.monotone_fast_path);
            let mut ws = sys.workspace().unwrap();
            let msg: Vec<u8> = (0..k).map(|j| ((j * 7 + 3) & 1) as u8).collect();
            let msg_w: Vec<Elem<Gf1>> = msg
                .iter()
                .map(|&b| {
                    if b == 0 {
                        Elem::<Gf1>::ZERO
                    } else {
                        Elem::<Gf1>::ONE
                    }
                })
                .collect();
            let mut fast_x = vec![0u8; n];
            let mut fast_w = vec![Elem::<Gf1>::ZERO; n];
            sys.encode_bits_into(&msg, &mut fast_x, &mut ws).unwrap();
            sys.encode_into(&msg_w, &mut fast_w, &mut ws).unwrap();

            let mut ref_x = vec![0u8; n];
            let zeros = vec![0u8; n];
            for (&coord, &bit) in code.free_indices().iter().zip(&msg) {
                ref_x[coord as usize] = bit;
            }
            solve_systematic(&mut ref_x, code.frozen_mask(), &zeros, false);
            assert_eq!(fast_x, ref_x);
            for (i, &sym) in fast_w.iter().enumerate() {
                assert_eq!(u8::from(!sym.is_zero()), ref_x[i]);
            }
        }

        // Static AffineCode with pure-frozen and pure-free subtrees.
        let mut aff_constraints = vec![Constraint::FrozenZero; 16];
        aff_constraints[2] = Constraint::FrozenOne;
        aff_constraints[7] = Constraint::FrozenOne;
        aff_constraints[8..16].fill(Constraint::Free);
        let aff = AffineCode::from_constraints(16, &aff_constraints).unwrap();
        let sys_aff = SystematicEncoder::new(&aff).unwrap();
        assert!(!sys_aff.monotone_fast_path);
        let mut ws = sys_aff.workspace().unwrap();
        let mut chk_ws = aff.check_workspace().unwrap();
        let msg = [1u8, 0, 1, 1, 0, 0, 1, 0];
        let mut x = [0u8; 16];
        sys_aff.encode_bits_into(&msg, &mut x, &mut ws).unwrap();
        assert!(aff.contains_bits_into(&x, &mut chk_ws).unwrap());
        assert_eq!(&x[8..16], &msg);
    }
}
