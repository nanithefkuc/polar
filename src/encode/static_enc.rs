use super::extract::extract_info_bits_into;
use super::workspace::EncodeWorkspace;
use crate::code::{CodeRepr, PolarCode, PolarPresentation, bits_to_word_into, validate_bits_slice};
use crate::error::Error;
use core::fmt;
use fgf::Elem;
use linear_code::code::{Encoder as EncoderTrait, Gf1, Symbol};
use sc_engine::tree::polar_transform_in_place;

/// Non-systematic encoder plan for natural-order static, PC-Polar, PAC, and affine polar codes.
///
/// Defaults to [`PolarCode`] (`Encoder<'c>`) and also supports [`AffineCode`](crate::code::AffineCode)
/// via `Encoder::new(&affine_code)`.
pub struct Encoder<'c, C: PolarPresentation = PolarCode> {
    code: &'c C,
}

impl<C: PolarPresentation> Clone for Encoder<'_, C> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<C: PolarPresentation> Copy for Encoder<'_, C> {}

impl<C: PolarPresentation> fmt::Debug for Encoder<'_, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let repr = self.code.repr();
        f.debug_struct("Encoder")
            .field("length", &repr.len)
            .field("dimension", &repr.dimension())
            .field("is_static", &repr.is_static)
            .finish_non_exhaustive()
    }
}

impl<C: PolarPresentation + PartialEq> PartialEq for Encoder<'_, C> {
    fn eq(&self, other: &Self) -> bool {
        self.code == other.code
    }
}

impl<C: PolarPresentation + Eq> Eq for Encoder<'_, C> {}

impl<'c, C: PolarPresentation> Encoder<'c, C> {
    /// Creates a non-systematic encoder bound to `code`.
    #[inline]
    #[must_use]
    pub const fn new(code: &'c C) -> Self {
        Self { code }
    }

    /// Borrows the underlying code presentation.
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

    /// Writes the transform-input vector `u` (after frozen/causal/PAC expansion) into `out_u`.
    ///
    /// Validates `message` before mutating `out_u`, performing zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBit`] if any byte in `message` is greater than `1`.
    ///
    /// # Panics
    ///
    /// Panics if `message.len() != dimension` or `out_u.len() != length`.
    #[track_caller]
    pub fn encode_u_into(&self, message: &[u8], out_u: &mut [u8]) -> Result<(), Error> {
        let repr = self.code.repr();
        let n = repr.len;
        let k = repr.free_indices.len();
        assert_eq!(
            message.len(),
            k,
            "Encoder::encode_u_into: message length {} does not match dimension {k}",
            message.len()
        );
        assert_eq!(
            out_u.len(),
            n,
            "Encoder::encode_u_into: out_u length {} does not match code length {n}",
            out_u.len()
        );
        validate_bits_slice(message)?;

        if let Some(pac) = &repr.pac {
            out_u.fill(0);
            for (&coord, &bit) in repr.free_indices.iter().zip(message) {
                out_u[coord as usize] = bit;
            }
            let taps = pac.taps();
            let max_tap = taps.len().saturating_sub(1);
            // Reverse order preserves unshifted v[i - k] entries for causal convolution in place.
            for i in (0..n).rev() {
                let limit = i.min(max_tap);
                let mut acc = out_u[i];
                for (k_idx, &tap) in taps.iter().enumerate().take(limit + 1).skip(1) {
                    if tap != 0 {
                        acc ^= out_u[i - k_idx];
                    }
                }
                out_u[i] = acc;
            }
        } else {
            for (&coord, &bit) in repr.free_indices.iter().zip(message) {
                out_u[coord as usize] = bit;
            }
            populate_non_pac_checks(repr, out_u);
        }
        Ok(())
    }

    /// Non-systematically encodes canonical unpacked bytes `message` (`0 | 1`) into `out_x`.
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
            "Encoder::encode_bits_into: message length {} does not match dimension {k}",
            message.len()
        );
        assert_eq!(
            out_x.len(),
            n,
            "Encoder::encode_bits_into: out_x length {} does not match code length {n}",
            out_x.len()
        );
        ws.assert_compatible(n, "Encoder::encode_bits_into");
        validate_bits_slice(message)?;

        if let Some(pac) = &repr.pac {
            ws.buf_v.fill(0);
            for (&coord, &bit) in repr.free_indices.iter().zip(message) {
                ws.buf_v[coord as usize] = bit;
            }
            pac.convolve_into(&ws.buf_v, out_x);
        } else {
            for (&coord, &bit) in repr.free_indices.iter().zip(message) {
                out_x[coord as usize] = bit;
            }
            populate_non_pac_checks(repr, out_x);
        }
        polar_transform_in_place(out_x);
        Ok(())
    }

    /// Encodes typed `Elem<Gf1>` message symbols into codeword symbols written to `out`.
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
            "Encoder::encode_into: message length {} does not match dimension {k}",
            message.len()
        );
        assert_eq!(
            out.len(),
            n,
            "Encoder::encode_into: output length {} does not match code length {n}",
            out.len()
        );
        ws.assert_compatible(n, "Encoder::encode_into");

        if let Some(pac) = &repr.pac {
            ws.buf_v.fill(0);
            for (&coord, &sym) in repr.free_indices.iter().zip(message) {
                ws.buf_v[coord as usize] = u8::from(!sym.is_zero());
            }
            pac.convolve_into(&ws.buf_v, &mut ws.buf_u);
        } else {
            for (&coord, &sym) in repr.free_indices.iter().zip(message) {
                ws.buf_u[coord as usize] = u8::from(!sym.is_zero());
            }
            populate_non_pac_checks(repr, &mut ws.buf_u);
        }
        polar_transform_in_place(&mut ws.buf_u);
        bits_to_word_into(&ws.buf_u, out)
    }

    /// Extracts the `K` information bits from a transform-input estimate `u_hat`.
    ///
    /// Delegates to [`extract_info_bits_into`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBit`] if any byte in `u_hat` is greater than `1`.
    ///
    /// # Panics
    ///
    /// Panics if `u_hat.len() != length`, `out_message.len() != dimension`, or
    /// `ws` was prepared for a different block length.
    #[track_caller]
    pub fn extract_info_bits_into(
        &self,
        u_hat: &[u8],
        out_message: &mut [u8],
        ws: &mut EncodeWorkspace,
    ) -> Result<(), Error> {
        extract_info_bits_into(self.code, u_hat, out_message, ws)
    }
}

impl EncoderTrait for Encoder<'_, PolarCode> {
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
        Encoder::encode_into(self, message, out, workspace)
    }
}

#[inline]
fn populate_non_pac_checks(repr: &CodeRepr, out_u: &mut [u8]) {
    if repr.is_static {
        if repr.has_nonzero_constant {
            for (k, &coord) in repr.check_indices.iter().enumerate() {
                out_u[coord as usize] = repr.check_constants[k];
            }
        } else {
            for &coord in &repr.check_indices {
                out_u[coord as usize] = 0;
            }
        }
    } else {
        for (k, &coord) in repr.check_indices.iter().enumerate() {
            let mut val = repr.check_constants[k];
            let start = repr.dep_offsets[k];
            let end = repr.dep_offsets[k + 1];
            for &dep in &repr.deps[start..end] {
                val ^= out_u[dep as usize];
            }
            out_u[coord as usize] = val;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::{AffineCode, Constraint, word_to_bits_into};
    use alloc::format;
    use alloc::vec;
    use linear_code::code::{Code, Dimension, Membership};

    #[test]
    fn nonsystematic_linear_and_causal_round_trip() {
        let code = PolarCode::from_constraints(
            8,
            &[
                Constraint::FrozenZero,
                Constraint::FrozenZero,
                Constraint::Free,
                Constraint::Free,
                Constraint::Causal {
                    constant: false,
                    dependencies: vec![2, 3],
                },
                Constraint::Free,
                Constraint::Causal {
                    constant: false,
                    dependencies: vec![3, 4, 5],
                },
                Constraint::Free,
            ],
        )
        .unwrap();
        let enc = Encoder::new(&code);
        assert!(!format!("{enc:?}").is_empty());
        assert_eq!(enc.code(), &code);
        let enc_copy = enc;
        assert_eq!(enc, enc_copy);

        let mut enc_ws = EncoderTrait::encoder_workspace(&enc).unwrap();
        let mut chk_ws = code.check_workspace().unwrap();
        let msg = [1u8, 0, 1, 1];
        let mut x = [0u8; 8];
        enc.encode_bits_into(&msg, &mut x, &mut enc_ws).unwrap();
        assert!(code.contains_bits_into(&x, &mut chk_ws).unwrap());

        let mut u_expected = [0u8; 8];
        enc.encode_u_into(&msg, &mut u_expected).unwrap();
        assert_eq!(u_expected, [0, 0, 1, 0, 1, 1, 0, 1]);
        let mut u_from_x = x;
        polar_transform_in_place(&mut u_from_x);
        assert_eq!(u_from_x, u_expected);

        let mut recovered = [0u8; 4];
        enc.extract_info_bits_into(&u_from_x, &mut recovered, &mut enc_ws)
            .unwrap();
        assert_eq!(recovered, msg);

        // Linear-code Encoder trait path
        let mut msg_word = [Elem::<Gf1>::ZERO; 4];
        bits_to_word_into(&msg, &mut msg_word).unwrap();
        let mut cw_word = [Elem::<Gf1>::ZERO; 8];
        EncoderTrait::encode_into(&enc, &msg_word, &mut cw_word, &mut enc_ws).unwrap();
        assert!(code.contains(&cw_word, &mut chk_ws).unwrap());
        let mut cw_bits = [0u8; 8];
        word_to_bits_into(&cw_word, &mut cw_bits);
        assert_eq!(cw_bits, x);

        // InvalidBit leaves out_x untouched
        let mut sentinel = [5u8; 8];
        assert_eq!(
            enc.encode_bits_into(&[0, 2, 1, 0], &mut sentinel, &mut enc_ws),
            Err(Error::InvalidBit { index: 1, value: 2 })
        );
        assert_eq!(sentinel, [5u8; 8]);
    }

    #[test]
    fn nonsystematic_affine_and_endpoints() {
        let affine = AffineCode::from_constraints(
            4,
            &[
                Constraint::FrozenOne,
                Constraint::Free,
                Constraint::Causal {
                    constant: true,
                    dependencies: vec![0, 1],
                },
                Constraint::Free,
            ],
        )
        .unwrap();
        let enc = Encoder::new(&affine);
        let mut ws = enc.workspace().unwrap();
        let mut chk_ws = affine.check_workspace().unwrap();
        let mut x = [0u8; 4];
        enc.encode_bits_into(&[1, 0], &mut x, &mut ws).unwrap();
        assert!(affine.contains_bits_into(&x, &mut chk_ws).unwrap());

        let mut u = x;
        polar_transform_in_place(&mut u);
        // u0=1, u1=1, u2=1 ^ u0 ^ u1 = 1, u3=0
        assert_eq!(u, [1, 1, 1, 0]);
        let mut msg_out = [0u8; 2];
        enc.extract_info_bits_into(&u, &mut msg_out, &mut ws)
            .unwrap();
        assert_eq!(msg_out, [1, 0]);

        // K = 0 endpoint
        let zero = PolarCode::from_constraints(1, &[Constraint::FrozenZero]).unwrap();
        let enc0 = Encoder::new(&zero);
        let mut ws0 = enc0.workspace().unwrap();
        let mut x0 = [9u8; 1];
        enc0.encode_bits_into(&[], &mut x0, &mut ws0).unwrap();
        assert_eq!(x0, [0]);
        assert_eq!(zero.length(), 1);
        assert_eq!(zero.dimension(), 0);
    }

    #[test]
    #[should_panic(
        expected = "Encoder::encode_bits_into: workspace buffer length 2 does not match code length 4"
    )]
    fn encode_panics_on_workspace_mismatch() {
        let c4 = PolarCode::from_constraints(4, &[const { Constraint::Free }; 4]).unwrap();
        let c2 = PolarCode::from_constraints(2, &[const { Constraint::Free }; 2]).unwrap();
        let enc4 = Encoder::new(&c4);
        let mut ws2 = Encoder::new(&c2).workspace().unwrap();
        let mut out = [0u8; 4];
        let _ = enc4.encode_bits_into(&[0, 1, 0, 1], &mut out, &mut ws2);
    }
}
