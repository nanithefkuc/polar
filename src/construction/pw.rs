use crate::alloc_util::try_reserve_vec;
use crate::construction::order::{ReliabilityOrder, validate_power_of_two_len};
use crate::error::Error;

/// Default polarization weight base `beta = 2^(1/4)`.
const DEFAULT_PW_BETA: f64 = 1.189_207_115_002_721_f64;

/// Computes the polarization-weight (PW) reliability order of length `length`
/// using the standard base `beta = 2^(1/4)`.
///
/// Larger weight `W(i)` indicates higher reliability; the returned
/// [`ReliabilityOrder`] is ordered from least reliable to most reliable.
///
/// # Errors
///
/// Returns [`Error::InvalidDimension`] if `length` is zero or not a power of
/// two, or [`Error::GeometryOverflow`] if `length` exceeds `u32` capacity.
pub fn polarization_weight(length: usize) -> Result<ReliabilityOrder, Error> {
    polarization_weight_with_beta(length, DEFAULT_PW_BETA)
}

/// Computes the polarization-weight (PW) reliability order of length `length`
/// with a caller-supplied base `beta > 1.0`.
///
/// Coordinate `i` receives score `W(i) = sum_{j=0..n} bit_j(i) * beta^j` in
/// ascending bit index `0..n`, ordered from least reliable (smallest `W(i)`) to
/// most reliable.
///
/// # Errors
///
/// Returns [`Error::InvalidDimension`] if `length` is zero or not a power of
/// two, [`Error::GeometryOverflow`] if `length` exceeds `u32` capacity, or
/// [`Error::InvalidReliability`] if `beta` is non-finite or `<= 1.0`.
pub fn polarization_weight_with_beta(length: usize, beta: f64) -> Result<ReliabilityOrder, Error> {
    validate_power_of_two_len(length, length)?;
    if !beta.is_finite() || beta <= 1.0 {
        return Err(Error::InvalidReliability { index: 0 });
    }

    let n = length.trailing_zeros() as usize;
    let mut powers = [0.0_f64; 32];
    let mut power = 1.0;
    for slot in &mut powers[..n] {
        *slot = power;
        power *= beta;
    }

    let mut scores = try_reserve_vec::<f64>(length)?;
    for i in 0..length {
        let mut w = 0.0;
        for (j, &power) in powers[..n].iter().enumerate() {
            if ((i >> j) & 1) != 0 {
                w += power;
            }
        }
        scores.push(w);
    }

    ReliabilityOrder::from_scores_ascending(&scores)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pw_orientation_and_orders() {
        assert_eq!(polarization_weight(1).unwrap().as_slice(), &[0]);
        assert_eq!(polarization_weight(4).unwrap().as_slice(), &[0, 1, 2, 3]);
        assert_eq!(
            polarization_weight(8).unwrap().as_slice(),
            &[0, 1, 2, 4, 3, 5, 6, 7]
        );

        // beta = 2.0 makes W(i) == i, preserving natural order across all N.
        let base2 = polarization_weight_with_beta(16, 2.0).unwrap();
        let expected: alloc::vec::Vec<u32> = (0..16).collect();
        assert_eq!(base2.as_slice(), expected.as_slice());

        // Extreme finite beta overflowing high powers avoids 0.0 * inf = NaN.
        let large_beta = polarization_weight_with_beta(8, 1.0e200).unwrap();
        assert_eq!(large_beta.len(), 8);
    }

    #[test]
    fn pw_rejects_invalid_inputs() {
        assert_eq!(
            polarization_weight(0),
            Err(Error::InvalidDimension {
                length: 0,
                dimension: 0,
            })
        );
        assert_eq!(
            polarization_weight(6),
            Err(Error::InvalidDimension {
                length: 6,
                dimension: 6,
            })
        );
        for &bad_beta in &[1.0, 0.5, 0.0, -2.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                polarization_weight_with_beta(8, bad_beta),
                Err(Error::InvalidReliability { index: 0 })
            );
        }
    }
}
