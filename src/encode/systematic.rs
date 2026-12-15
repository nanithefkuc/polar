use super::workspace::EncodeWorkspace;
use crate::code::{CodeRepr, PolarCode, PolarPresentation, bits_to_word_into, validate_bits_slice};
use crate::error::Error;
use core::fmt;
use fgf::Elem;
use linear_code::code::{Encoder as EncoderTrait, Gf1, Symbol};

/// Universal `O(N log N)` recursive Plotkin systematic encoder for static polar codes.
///
/// Restricted to static presentations (`code.is_static() == true`); accepts both
/// homogeneous [`PolarCode`] and static [`AffineCode`](crate::code::AffineCode)
/// (including nonzero `FrozenOne` constraints).
pub struct SystematicEncoder<'c, C: PolarPresentation = PolarCode> {
    code: &'c C,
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
        Ok(Self { code })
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

        populate_frozen_u(repr, &mut ws.buf_u);
        for (&coord, &bit) in repr.free_indices.iter().zip(message) {
            out_x[coord as usize] = bit;
        }
        solve_systematic(out_x, &repr.is_frozen, &ws.buf_u);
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

        populate_frozen_u(repr, &mut ws.buf_u);
        for (&coord, &sym) in repr.free_indices.iter().zip(message) {
            ws.buf_v[coord as usize] = u8::from(!sym.is_zero());
        }
        solve_systematic(&mut ws.buf_v, &repr.is_frozen, &ws.buf_u);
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

#[inline]
fn populate_frozen_u(repr: &CodeRepr, frozen_u: &mut [u8]) {
    frozen_u.fill(0);
    if repr.has_nonzero_constant {
        for (k, &coord) in repr.check_indices.iter().enumerate() {
            frozen_u[coord as usize] = repr.check_constants[k];
        }
    }
}

/// Universal `O(N log N)` recursive Plotkin systematic polar solver.
///
/// Precondition: `slice_x` holds desired `x[i] = m_i` at all `!is_frozen[i]` indices,
/// and `frozen_u[i]` holds the static frozen value `f_i` at all `is_frozen[i]` indices.
/// Postcondition: `slice_x` holds the unique codeword `x = u * G_N` satisfying both
/// `x[i] == m_i` on free indices and `u[i] == f_i` on frozen indices.
fn solve_systematic(slice_x: &mut [u8], is_frozen: &[bool], frozen_u: &[u8]) {
    let len = slice_x.len();
    debug_assert_eq!(is_frozen.len(), len);
    debug_assert_eq!(frozen_u.len(), len);
    if len == 1 {
        if is_frozen[0] {
            slice_x[0] = frozen_u[0];
        }
        return;
    }

    let half = len / 2;
    let (left, right) = slice_x.split_at_mut(half);
    let (frozen_left, frozen_right) = is_frozen.split_at(half);
    let (u_left, u_right) = frozen_u.split_at(half);

    // 1. Solve right half directly: x_R = u_R * G_{N/2}
    solve_systematic(right, frozen_right, u_right);

    // 2. Shift left free systematic targets by x_R: (x_L ^ x_R)_A_L = m_L ^ (x_R)_A_L
    for ((dst, &rhs), &is_f) in left.iter_mut().zip(right.iter()).zip(frozen_left.iter()) {
        if !is_f {
            *dst ^= rhs;
        }
    }

    // 3. Solve left half for u_L * G_{N/2} = x_L ^ x_R
    solve_systematic(left, frozen_left, u_left);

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
}
