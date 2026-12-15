use super::workspace::EncodeWorkspace;
use crate::code::{PolarPresentation, validate_bits_slice};
use crate::error::Error;

/// Extracts the `K` information bits from a transform-input estimate `u_hat`
/// according to `code`'s presentation plan.
///
/// - For static and PC-Polar codes, copies `u_hat` at the unconstrained
///   information coordinates (`free_indices`), automatically excluding frozen
///   and generated parity-check positions.
/// - For PAC codes, recovers the precoder input `v = T^{-1} u_hat` into `ws`
///   and copies `v` at `free_indices`.
///
/// Validates `u_hat` before mutating `out_message` and performs zero heap
/// allocations.
///
/// # Errors
///
/// Returns [`Error::InvalidBit`] if any byte in `u_hat` is greater than `1`.
///
/// # Panics
///
/// Panics if `u_hat.len() != code.length()`, `out_message.len() != code.dimension()`,
/// or `ws` was prepared for a different block length.
#[track_caller]
pub fn extract_info_bits_into<C: PolarPresentation>(
    code: &C,
    u_hat: &[u8],
    out_message: &mut [u8],
    ws: &mut EncodeWorkspace,
) -> Result<(), Error> {
    let repr = code.repr();
    let n = repr.len;
    let k = repr.free_indices.len();
    assert_eq!(
        u_hat.len(),
        n,
        "extract_info_bits_into: u_hat length {} does not match code length {n}",
        u_hat.len()
    );
    assert_eq!(
        out_message.len(),
        k,
        "extract_info_bits_into: out_message length {} does not match dimension {k}",
        out_message.len()
    );
    ws.assert_compatible(n, "extract_info_bits_into");
    validate_bits_slice(u_hat)?;

    if let Some(pac) = &repr.pac {
        pac.recover_v_into(u_hat, &mut ws.buf_v);
        for (dst, &coord) in out_message.iter_mut().zip(repr.free_indices.iter()) {
            *dst = ws.buf_v[coord as usize];
        }
    } else {
        for (dst, &coord) in out_message.iter_mut().zip(repr.free_indices.iter()) {
            *dst = u_hat[coord as usize];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::{AffineCode, Constraint, PolarCode};
    use crate::encode::Encoder;
    use alloc::vec;

    #[test]
    fn extract_static_causal_and_affine_from_u_hat() {
        let pc_like = PolarCode::from_constraints(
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
        let enc = Encoder::new(&pc_like);
        let mut ws = enc.workspace().unwrap();
        let msg = [1u8, 0];
        let mut u = [0u8; 4];
        enc.encode_u_into(&msg, &mut u).unwrap();
        assert_eq!(u, [0, 1, 0, 1]);
        let mut recovered = [9u8; 2];
        extract_info_bits_into(&pc_like, &u, &mut recovered, &mut ws).unwrap();
        assert_eq!(recovered, msg);

        // InvalidBit leaves out_message untouched.
        let mut sentinel = [7u8; 2];
        assert_eq!(
            extract_info_bits_into(&pc_like, &[0, 1, 2, 0], &mut sentinel, &mut ws),
            Err(Error::InvalidBit { index: 2, value: 2 })
        );
        assert_eq!(sentinel, [7u8; 2]);

        let affine = AffineCode::from_constraints(
            4,
            &[
                Constraint::FrozenOne,
                Constraint::Free,
                Constraint::Causal {
                    constant: true,
                    dependencies: vec![1],
                },
                Constraint::Free,
            ],
        )
        .unwrap();
        let enc_aff = Encoder::new(&affine);
        let mut ws_aff = enc_aff.workspace().unwrap();
        let mut u_aff = [0u8; 4];
        enc_aff.encode_u_into(&[1, 1], &mut u_aff).unwrap();
        assert_eq!(u_aff, [1, 1, 0, 1]);
        extract_info_bits_into(&affine, &u_aff, &mut recovered, &mut ws_aff).unwrap();
        assert_eq!(recovered, [1, 1]);
    }

    #[test]
    #[should_panic(
        expected = "extract_info_bits_into: out_message length 1 does not match dimension 2"
    )]
    fn extract_panics_on_output_length_mismatch() {
        let code = PolarCode::from_constraints(
            4,
            &[
                Constraint::FrozenZero,
                Constraint::Free,
                Constraint::FrozenZero,
                Constraint::Free,
            ],
        )
        .unwrap();
        let enc = Encoder::new(&code);
        let mut ws = enc.workspace().unwrap();
        let mut out = [0u8; 1];
        let _ = extract_info_bits_into(&code, &[0, 1, 0, 1], &mut out, &mut ws);
    }
}
