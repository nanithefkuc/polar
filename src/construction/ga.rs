use crate::alloc_util::alloc_vec_filled;
use crate::construction::math::{NeumaierSum, abs_f64, exp_f64, expm1_f64, ln_f64, log1p_f64};
use crate::construction::order::{ReliabilityOrder, iota_u32, validate_power_of_two_len};
use crate::error::Error;
use core::cmp::Ordering;
use core::f64::consts::{LN_2, PI};

const H: f64 = 1.0 / 16.0;
const NUM_NODES: usize = 225;
const LOG_MEAN_THRESHOLD: f64 = 1.0e-12;

fn build_quadrature() -> ([f64; NUM_NODES], f64) {
    let mut weights = [0.0_f64; NUM_NODES];
    let mut c_sum = NeumaierSum::new();
    weights[0] = H;
    c_sum.add(H);
    for (j, w) in weights.iter_mut().enumerate().skip(1) {
        let t = f64::from(j as u16) * H;
        let e1 = exp_f64(-PI * t);
        let e2 = exp_f64(-2.0 * PI * t);
        let weight = (4.0 * H * e1) / (1.0 + e2);
        *w = weight;
        c_sum.add(weight);
    }
    (weights, c_sum.finish())
}

fn eval_quad(weights: &[f64; NUM_NODES], c_norm: f64, z: f64, need_m: bool) -> (f64, f64) {
    let mut num_sum = NeumaierSum::new();
    let mut den_sum = NeumaierSum::new();

    if z < 0.1 {
        let mut diff_sum = NeumaierSum::new();
        for (j, &w) in weights.iter().enumerate() {
            let t = f64::from(j as u16) * H;
            let t2 = t * t;
            let arg = -z * t2;
            let em1 = expm1_f64(arg);
            diff_sum.add(w * (-em1));
            if need_m {
                let e = if -arg < 1.0e-4 {
                    1.0 + em1
                } else {
                    exp_f64(arg)
                };
                let we = w * e;
                den_sum.add(we);
                num_sum.add(we * t2);
            }
        }
        let diff = diff_sum.finish() / c_norm;
        let b = if diff <= 0.0 { 0.0 } else { -log1p_f64(-diff) };
        let m = if need_m {
            num_sum.finish() / den_sum.finish()
        } else {
            0.0
        };
        (b, m)
    } else {
        for (j, &w) in weights.iter().enumerate() {
            let t = f64::from(j as u16) * H;
            let t2 = t * t;
            let we = w * exp_f64(-z * t2);
            den_sum.add(we);
            if need_m {
                num_sum.add(we * t2);
            }
        }
        let sum_e = den_sum.finish();
        let a_q = sum_e / c_norm;
        let b = if a_q >= 1.0 { 0.0 } else { -ln_f64(a_q) };
        let m = if need_m {
            num_sum.finish() / sum_e
        } else {
            0.0
        };
        (b, m)
    }
}

fn eval_b(weights: &[f64; NUM_NODES], c_norm: f64, z: f64) -> f64 {
    eval_quad(weights, c_norm, z, false).0
}

fn eval_b_and_m(weights: &[f64; NUM_NODES], c_norm: f64, z: f64) -> (f64, f64) {
    eval_quad(weights, c_norm, z, true)
}

fn s_q(weights: &[f64; NUM_NODES], c_norm: f64, mu: f64) -> f64 {
    if mu <= 0.0 {
        return 0.0;
    }
    if mu <= PI {
        0.25 * mu + eval_b(weights, c_norm, mu)
    } else {
        0.25 * mu + 0.5 * ln_f64(mu / PI) + eval_b(weights, c_norm, (PI * PI) / mu)
    }
}

fn s_q_and_deriv(weights: &[f64; NUM_NODES], c_norm: f64, mu: f64) -> (f64, f64) {
    if mu <= PI {
        let (b, m) = eval_b_and_m(weights, c_norm, mu);
        (0.25 * mu + b, 0.25 + m)
    } else {
        let z = (PI * PI) / mu;
        let (b, m) = eval_b_and_m(weights, c_norm, z);
        let val = 0.25 * mu + 0.5 * ln_f64(mu / PI) + b;
        let deriv = 0.25 + (0.5 - z * m) / mu;
        (val, deriv)
    }
}

fn s_q_inv(weights: &[f64; NUM_NODES], c_norm: f64, y: f64) -> f64 {
    if y <= 0.0 {
        return 0.0;
    }

    let mut lo = y;
    let mut hi = (4.0 * y).min(f64::MAX);
    let mut mu = if 2.0 * y <= hi {
        2.0 * y
    } else {
        lo.midpoint(hi)
    };

    for _ in 0..16 {
        let (val, deriv) = s_q_and_deriv(weights, c_norm, mu);
        let f = val - y;
        if f == 0.0 {
            return mu;
        }
        if f < 0.0 {
            lo = lo.max(mu);
        } else {
            hi = hi.min(mu);
        }
        if hi.to_bits() <= lo.to_bits() + 1 {
            break;
        }
        let step = f / deriv;
        let next = mu - step;
        let converged = abs_f64(step) <= 1.0e-14 * mu;
        mu = if next.is_finite() && next > lo && next < hi {
            next
        } else {
            lo.midpoint(hi)
        };
        if converged {
            break;
        }
    }

    // Tighten both sides around Newton's iterate while preserving the bracket.
    for &probe in &[
        (mu * (1.0 - 1.0e-12)).max(lo),
        (mu * (1.0 + 1.0e-12)).min(hi),
    ] {
        let val = s_q(weights, c_norm, probe);
        if val < y {
            lo = lo.max(probe);
        } else if val > y {
            hi = hi.min(probe);
        } else {
            return probe;
        }
    }

    let mut lo_bits = lo.to_bits();
    let mut hi_bits = hi.to_bits();
    while lo_bits + 1 < hi_bits {
        let mid_bits = lo_bits.midpoint(hi_bits);
        let mid = f64::from_bits(mid_bits);
        let val = s_q(weights, c_norm, mid);
        if val < y {
            lo_bits = mid_bits;
        } else if val > y {
            hi_bits = mid_bits;
        } else {
            return mid;
        }
    }

    let lo_val = f64::from_bits(lo_bits);
    let hi_val = f64::from_bits(hi_bits);
    let err_lo = abs_f64(s_q(weights, c_norm, lo_val) - y);
    let err_hi = abs_f64(s_q(weights, c_norm, hi_val) - y);
    if err_lo <= err_hi { lo_val } else { hi_val }
}

#[derive(Clone, Copy)]
enum ChannelMean {
    Mean(f64),
    LogMean(f64),
}

impl ChannelMean {
    #[inline]
    fn from_mean(mu: f64) -> Self {
        if mu < LOG_MEAN_THRESHOLD {
            Self::LogMean(ln_f64(mu))
        } else {
            Self::Mean(mu)
        }
    }

    #[inline]
    fn cmp_order(self, other: Self) -> Ordering {
        match (self, other) {
            (Self::LogMean(a), Self::LogMean(b)) => a.total_cmp(&b),
            (Self::LogMean(_), Self::Mean(_)) => Ordering::Less,
            (Self::Mean(_), Self::LogMean(_)) => Ordering::Greater,
            (Self::Mean(a), Self::Mean(b)) => a.total_cmp(&b),
        }
    }
}

fn step_ga(
    weights: &[f64; NUM_NODES],
    c_norm: f64,
    ln_threshold: f64,
    node: ChannelMean,
) -> (ChannelMean, ChannelMean) {
    match node {
        ChannelMean::Mean(mu) => {
            if !mu.is_finite() {
                return (
                    ChannelMean::Mean(f64::INFINITY),
                    ChannelMean::Mean(f64::INFINITY),
                );
            }
            let plus = ChannelMean::Mean(2.0 * mu);
            let s = s_q(weights, c_norm, mu);
            let s_minus = if s < 1.0 {
                let d = -expm1_f64(-s);
                -log1p_f64(-(d * d))
            } else {
                s - ln_f64(2.0 - exp_f64(-s))
            };
            let mu_minus = s_q_inv(weights, c_norm, s_minus);
            let minus = ChannelMean::from_mean(mu_minus);
            (minus, plus)
        }
        ChannelMean::LogMean(l) => {
            let minus = ChannelMean::LogMean(2.0 * l - LN_2);
            let l_plus = l + LN_2;
            let plus = if l_plus >= ln_threshold {
                let mu = exp_f64(l_plus);
                if mu >= LOG_MEAN_THRESHOLD {
                    ChannelMean::Mean(mu)
                } else {
                    ChannelMean::LogMean(l_plus)
                }
            } else {
                ChannelMean::LogMean(l_plus)
            };
            (minus, plus)
        }
    }
}

/// Computes the Gaussian approximation (GA) reliability order of length
/// `length` for an initial BI-AWGN LLR mean `initial_mean` (`2 / sigma^2`).
///
/// Uses Astra 6.3's self-dual normalized `sech`-quadrature with safeguarded
/// Newton + IEEE-754 bit-pattern bisection and asymptotic log-mean tracking so
/// deeply attenuated minus-channels preserve strict ordering without subnormal
/// underflow. Larger mean indicates higher reliability; the returned
/// [`ReliabilityOrder`] is ordered from least reliable to most reliable.
///
/// # Errors
///
/// Returns [`Error::InvalidDimension`] if `length` is zero or not a power of
/// two, [`Error::GeometryOverflow`] if `length` exceeds `u32` capacity, or
/// [`Error::InvalidReliability`] if `initial_mean` is non-finite or `<= 0.0`.
pub fn gaussian_approximation(length: usize, initial_mean: f64) -> Result<ReliabilityOrder, Error> {
    validate_power_of_two_len(length, length)?;
    if !initial_mean.is_finite() || initial_mean <= 0.0 {
        return Err(Error::InvalidReliability { index: 0 });
    }

    let (weights, c_norm) = build_quadrature();
    let ln_threshold = ln_f64(LOG_MEAN_THRESHOLD);

    let mut nodes = alloc_vec_filled(length, ChannelMean::from_mean(initial_mean))?;
    let mut cur_len = 1usize;
    while cur_len < length {
        for i in (0..cur_len).rev() {
            let (minus, plus) = step_ga(&weights, c_norm, ln_threshold, nodes[i]);
            nodes[2 * i] = minus;
            nodes[2 * i + 1] = plus;
        }
        cur_len *= 2;
    }

    let mut indices = iota_u32(length)?;
    indices.sort_unstable_by(|&a, &b| {
        nodes[a as usize]
            .cmp_order(nodes[b as usize])
            .then_with(|| a.cmp(&b))
    });

    ReliabilityOrder::from_permutation_vec(indices)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tanh_f64(x: f64) -> f64 {
        if x >= 0.0 {
            let e = exp_f64(-2.0 * x);
            (1.0 - e) / (1.0 + e)
        } else {
            let e = exp_f64(2.0 * x);
            (e - 1.0) / (e + 1.0)
        }
    }

    fn sqrt_f64(x: f64) -> f64 {
        exp_f64(0.5 * ln_f64(x))
    }

    /// Independent Gauss-Gaussian integral oracle:
    /// phi(mu) = 1 - (1 / sqrt(pi)) * int_{-inf}^{inf} tanh(mu/2 + sqrt(mu)*x) * exp(-x^2) dx
    fn phi_direct_integral(mu: f64) -> f64 {
        let rt_mu = sqrt_f64(mu);
        let half_mu = 0.5 * mu;
        let h = 1.0 / 64.0;
        let mut sum = NeumaierSum::new();
        for k in -512..=512 {
            let x = f64::from(k) * h;
            sum.add(tanh_f64(half_mu + rt_mu * x) * exp_f64(-(x * x)));
        }
        let inv_sqrt_pi = 1.0 / sqrt_f64(PI);
        1.0 - inv_sqrt_pi * (h * sum.finish())
    }

    #[test]
    fn quadrature_matches_self_duality_and_integral_oracle() {
        let (weights, c_norm) = build_quadrature();
        assert!(abs_f64(c_norm - 1.0) < 1.0e-12);

        // Self-duality identity across B(mu) and B(pi^2 / mu) in the h = 1/16 regime
        // where both z = mu and z = pi^2 / mu are well resolved (s_q itself only evaluates z <= pi).
        for &mu in &[1.0, 1.5, 2.0, PI, 5.0, 9.0] {
            let lhs = eval_b(&weights, c_norm, mu);
            let rhs = 0.5 * ln_f64(mu / PI) + eval_b(&weights, c_norm, (PI * PI) / mu);
            assert!(
                abs_f64(lhs - rhs) < 1.0e-13,
                "self-duality mismatch at mu={mu}: lhs={lhs}, rhs={rhs}"
            );
        }

        // Direct tanh-Gaussian integral oracle for phi(mu) = exp(-s_Q(mu)).
        for &mu in &[0.25, 1.0, 4.0, 9.0, 16.0] {
            let phi_q = exp_f64(-s_q(&weights, c_norm, mu));
            let phi_ref = phi_direct_integral(mu);
            assert!(
                abs_f64(phi_q - phi_ref) < 1.0e-11,
                "integral oracle mismatch at mu={mu}: phi_q={phi_q}, phi_ref={phi_ref}"
            );
        }
    }

    #[test]
    fn s_q_monotonicity_and_inversion_round_trip() {
        let (weights, c_norm) = build_quadrature();
        assert_eq!(s_q(&weights, c_norm, 0.0), 0.0);
        assert_eq!(s_q_inv(&weights, c_norm, 0.0), 0.0);

        let mut prev_s = 0.0;
        for &mu in &[
            1.0e-12, 1.0e-8, 1.0e-4, 0.05, 0.5, 1.0, PI, 5.0, 20.0, 100.0, 1.0e6,
        ] {
            let y = s_q(&weights, c_norm, mu);
            assert!(y > prev_s, "s_q not strictly increasing at mu={mu}");
            prev_s = y;

            let mu_back = s_q_inv(&weights, c_norm, y);
            let rel = abs_f64(mu_back - mu) / mu;
            assert!(
                rel < 1.0e-13,
                "s_q_inv round-trip at mu={mu}: got={mu_back}, rel={rel}"
            );
        }
    }

    #[test]
    fn ga_strict_ordering_and_large_n_underflow_tracking() {
        assert_eq!(gaussian_approximation(1, 2.0).unwrap().as_slice(), &[0]);
        assert_eq!(
            gaussian_approximation(4, 2.0).unwrap().as_slice(),
            &[0, 1, 2, 3]
        );
        assert_eq!(
            gaussian_approximation(8, 2.0).unwrap().as_slice(),
            &[0, 1, 2, 4, 3, 5, 6, 7]
        );

        // N = 65536 drives minus-channels well below f64 subnormals; LogMean
        // tracking keeps them strictly ordered without collapsing to ties.
        let ord_64k = gaussian_approximation(65_536, 2.0).unwrap();
        assert_eq!(ord_64k.len(), 65_536);
        assert_eq!(ord_64k.as_slice()[0], 0);
        assert_eq!(ord_64k.as_slice()[65_535], 65_535);

        // Starting just below LOG_MEAN_THRESHOLD exercises LogMean -> Mean promotion.
        let promoted = gaussian_approximation(64, 1.0e-13).unwrap();
        assert_eq!(promoted.len(), 64);
        assert_eq!(promoted.as_slice()[0], 0);
        assert_eq!(promoted.as_slice()[63], 63);

        // Huge mean saturation keeps ordering valid without NaN.
        let huge = gaussian_approximation(8, 1.0e308).unwrap();
        assert_eq!(huge.len(), 8);
    }

    #[test]
    fn ga_rejects_invalid_inputs() {
        assert_eq!(
            gaussian_approximation(0, 2.0),
            Err(Error::InvalidDimension {
                length: 0,
                dimension: 0,
            })
        );
        assert_eq!(
            gaussian_approximation(6, 2.0),
            Err(Error::InvalidDimension {
                length: 6,
                dimension: 6,
            })
        );
        for &bad_mu in &[0.0, -0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                gaussian_approximation(8, bad_mu),
                Err(Error::InvalidReliability { index: 0 })
            );
        }
    }
}
