use crate::alloc_util::alloc_vec_filled;
use crate::construction::math::{ln_f64, lse_f64};
use crate::construction::order::{ReliabilityOrder, validate_power_of_two_len};
use crate::error::Error;
use alloc::vec::Vec;
use core::f64::consts::LN_2;

#[inline]
fn bec_minus(lambda: f64) -> f64 {
    lambda + lse_f64(LN_2, lambda)
}

#[inline]
fn bec_plus(lambda: f64) -> f64 {
    2.0 * lambda - lse_f64(0.0, LN_2 + lambda)
}

fn bec_log_odds_table(length: usize, erasure_probability: f64) -> Result<Vec<f64>, Error> {
    let lambda0 = ln_f64(erasure_probability / (1.0 - erasure_probability));
    let mut lambdas = alloc_vec_filled(length, lambda0)?;
    let mut cur_len = 1usize;
    while cur_len < length {
        for i in (0..cur_len).rev() {
            let l = lambdas[i];
            lambdas[2 * i] = bec_minus(l);
            lambdas[2 * i + 1] = bec_plus(l);
        }
        cur_len *= 2;
    }
    Ok(lambdas)
}

/// Computes the natural-order binary erasure channel (BEC) Bhattacharyya
/// reliability order in log-odds coordinates `ln(Z / (1 - Z))`.
///
/// Smaller Bhattacharyya parameter `Z` (more negative log-odds) corresponds to
/// higher reliability; the returned [`ReliabilityOrder`] is ordered from least
/// reliable to most reliable with ascending natural-index tie-breaking.
///
/// # Errors
///
/// Returns [`Error::InvalidDimension`] if `length` is zero or not a power of
/// two, [`Error::GeometryOverflow`] if `length` exceeds `u32` capacity, or
/// [`Error::InvalidReliability`] if `erasure_probability` is non-finite or
/// outside `0.0..=1.0`.
pub fn bec_log_odds(length: usize, erasure_probability: f64) -> Result<ReliabilityOrder, Error> {
    validate_power_of_two_len(length, length)?;
    if !erasure_probability.is_finite() || !(0.0..=1.0).contains(&erasure_probability) {
        return Err(Error::InvalidReliability { index: 0 });
    }

    if erasure_probability == 0.0 || erasure_probability == 1.0 {
        let scores = alloc_vec_filled(length, erasure_probability)?;
        return ReliabilityOrder::from_scores_descending(&scores);
    }

    let lambdas = bec_log_odds_table(length, erasure_probability)?;
    ReliabilityOrder::from_scores_descending(&lambdas)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::construction::math::{abs_f64, exp_f64};

    #[test]
    fn bec_n4_p_half_exact_bhattacharyya_fixture() {
        let lambdas = bec_log_odds_table(4, 0.5).unwrap();
        let expected_z = [15.0 / 16.0, 9.0 / 16.0, 7.0 / 16.0, 1.0 / 16.0];
        for (i, (&lam, &want_z)) in lambdas.iter().zip(&expected_z).enumerate() {
            let z = 1.0 / (1.0 + exp_f64(-lam));
            assert!(
                abs_f64(z - want_z) < 1.0e-15,
                "coord {i}: got Z={z}, expected {want_z}"
            );
        }

        let order = bec_log_odds(4, 0.5).unwrap();
        assert_eq!(order.as_slice(), &[0, 1, 2, 3]);
    }

    #[test]
    fn bec_n8_and_endpoints() {
        let ord8 = bec_log_odds(8, 0.5).unwrap();
        assert_eq!(ord8.as_slice(), &[0, 1, 2, 4, 3, 5, 6, 7]);

        let ord1 = bec_log_odds(1, 0.3).unwrap();
        assert_eq!(ord1.as_slice(), &[0]);

        assert_eq!(bec_log_odds(4, 0.0).unwrap().as_slice(), &[0, 1, 2, 3]);
        assert_eq!(bec_log_odds(4, -0.0).unwrap().as_slice(), &[0, 1, 2, 3]);
        assert_eq!(bec_log_odds(4, 1.0).unwrap().as_slice(), &[0, 1, 2, 3]);

        // Extreme non-degenerate probabilities stay finite and strictly ordered.
        let low_p = bec_log_odds(64, 1.0e-12).unwrap();
        assert_eq!(low_p.len(), 64);
        let high_p = bec_log_odds(64, 1.0 - 1.0e-12).unwrap();
        assert_eq!(high_p.len(), 64);
    }

    #[test]
    fn bec_rejects_invalid_inputs() {
        assert_eq!(
            bec_log_odds(0, 0.5),
            Err(Error::InvalidDimension {
                length: 0,
                dimension: 0,
            })
        );
        assert_eq!(
            bec_log_odds(6, 0.5),
            Err(Error::InvalidDimension {
                length: 6,
                dimension: 6,
            })
        );
        for &bad_p in &[f64::NAN, -0.1, 1.1, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                bec_log_odds(8, bad_p),
                Err(Error::InvalidReliability { index: 0 })
            );
        }
    }
}
