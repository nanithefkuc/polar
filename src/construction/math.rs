//! Deterministic pure-Rust `#![no_std]` `f64` math primitives.
//!
//! Avoids `libm` and FMA (`RULES.md` `K4`) so `std` and `no_std` builds evaluate
//! identically bit-for-bit across all target architectures.

use core::f64::consts::{LOG2_E, SQRT_2};

/// High part of `ln(2)` with 20 trailing zero significand bits so `k * LN2_HI`
/// is exact in IEEE-754 `f64` for `|k| < 2^20`.
pub(crate) const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);

/// Low part of `ln(2)` (`ln(2) - LN2_HI`).
pub(crate) const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);

const TWO_POW_54: f64 = f64::from_bits((1023_u64 + 54) << 52);
const TWO_POW_NEG_54: f64 = f64::from_bits((1023_u64 - 54) << 52);
const TWO_POW_512: f64 = f64::from_bits((1023_u64 + 512) << 52);

/// Returns `|x|` without `std` (`f64::abs` is not in `core`).
#[inline]
pub(crate) fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7FFF_FFFF_FFFF_FFFF)
}

/// Deterministic `exp(x)` valid over the entire `f64` domain.
#[inline]
pub(crate) fn exp_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= -745.2 {
        return 0.0;
    }
    if x >= 709.78 {
        return f64::INFINITY;
    }

    let scaled = x * LOG2_E;
    let k_i32 = if scaled >= 0.0 {
        (scaled + 0.5) as i32
    } else {
        (scaled - 0.5) as i32
    };
    let k = f64::from(k_i32);
    let r = (x - k * LN2_HI) - k * LN2_LO;

    // Degree-15 Taylor polynomial over |r| <= ln(2)/2 in fixed Horner order (no FMA).
    let mut poly = 1.0 / 1_307_674_368_000.0;
    poly = poly * r + 1.0 / 87_178_291_200.0;
    poly = poly * r + 1.0 / 6_227_020_800.0;
    poly = poly * r + 1.0 / 479_001_600.0;
    poly = poly * r + 1.0 / 39_916_800.0;
    poly = poly * r + 1.0 / 3_628_800.0;
    poly = poly * r + 1.0 / 362_880.0;
    poly = poly * r + 1.0 / 40_320.0;
    poly = poly * r + 1.0 / 5_040.0;
    poly = poly * r + 1.0 / 720.0;
    poly = poly * r + 1.0 / 120.0;
    poly = poly * r + 1.0 / 24.0;
    poly = poly * r + 1.0 / 6.0;
    poly = poly * r + 0.5;
    poly = poly * r + 1.0;
    poly = poly * r + 1.0;

    if k_i32 < -1022 {
        // Subnormal output range (-1075 <= k <= -1023): shift by 2^(k + 54) then * 2^-54.
        let shifted_exp = u64::from((1023 + k_i32 + 54) as u32) << 52;
        (poly * f64::from_bits(shifted_exp)) * TWO_POW_NEG_54
    } else if k_i32 >= 1024 {
        // Avoid exponent 0x7ff overflow at k == 1024 before multiplying by poly < 1.
        let half_exp = u64::from((1023 + k_i32 - 512) as u32) << 52;
        (poly * f64::from_bits(half_exp)) * TWO_POW_512
    } else {
        let pow2_bits = u64::from((1023 + k_i32) as u32) << 52;
        poly * f64::from_bits(pow2_bits)
    }
}

/// Deterministic `exp(x) - 1` avoiding cancellation near `x = 0`.
#[inline]
pub(crate) fn expm1_f64(x: f64) -> f64 {
    if abs_f64(x) < 1.0e-2 {
        // 10-term Horner form: x * (1 + x/2 * (1 + x/3 * ... * (1 + x/10))).
        let p = 1.0 + x * (1.0 / 10.0);
        let p = 1.0 + x * (1.0 / 9.0) * p;
        let p = 1.0 + x * (1.0 / 8.0) * p;
        let p = 1.0 + x * (1.0 / 7.0) * p;
        let p = 1.0 + x * (1.0 / 6.0) * p;
        let p = 1.0 + x * (1.0 / 5.0) * p;
        let p = 1.0 + x * (1.0 / 4.0) * p;
        let p = 1.0 + x * (1.0 / 3.0) * p;
        let p = 1.0 + x * 0.5 * p;
        x * p
    } else {
        exp_f64(x) - 1.0
    }
}

/// Deterministic `ln(x)` over positive `f64` (including subnormals and special endpoints).
#[inline]
pub(crate) fn ln_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }

    let (norm_x, exp_bias) = if x < f64::MIN_POSITIVE {
        (x * TWO_POW_54, -54)
    } else {
        (x, 0)
    };

    let bits = norm_x.to_bits();
    let mut exponent = ((bits >> 52) & 0x7FF) as i32 - 1023 + exp_bias;
    let mut mantissa = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    if mantissa >= SQRT_2 {
        mantissa *= 0.5;
        exponent += 1;
    }

    // Reduce mantissa in [sqrt(2)/2, sqrt(2)] via 9-term atanh series.
    let u = (mantissa - 1.0) / (mantissa + 1.0);
    let u2 = u * u;
    let mut s = 1.0 / 17.0;
    s = s * u2 + 1.0 / 15.0;
    s = s * u2 + 1.0 / 13.0;
    s = s * u2 + 1.0 / 11.0;
    s = s * u2 + 1.0 / 9.0;
    s = s * u2 + 1.0 / 7.0;
    s = s * u2 + 1.0 / 5.0;
    s = s * u2 + 1.0 / 3.0;
    s = s * u2 + 1.0;

    let exp_f = f64::from(exponent);
    (2.0 * (u * s) + exp_f * LN2_LO) + exp_f * LN2_HI
}

/// Deterministic `ln(1 + x)` avoiding cancellation near `x = 0`.
#[inline]
pub(crate) fn log1p_f64(x: f64) -> f64 {
    if abs_f64(x) < 1.0e-2 {
        let u = x / (2.0 + x);
        let u2 = u * u;
        let mut s = 1.0 / 13.0;
        s = s * u2 + 1.0 / 11.0;
        s = s * u2 + 1.0 / 9.0;
        s = s * u2 + 1.0 / 7.0;
        s = s * u2 + 1.0 / 5.0;
        s = s * u2 + 1.0 / 3.0;
        s = s * u2 + 1.0;
        2.0 * (u * s)
    } else {
        ln_f64(1.0 + x)
    }
}

/// Stable `ln(exp(a) + exp(b))` handling `±infinity` and `NaN` endpoints cleanly.
#[inline]
pub(crate) fn lse_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a == f64::INFINITY || b == f64::INFINITY {
        return f64::INFINITY;
    }
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    hi + log1p_f64(exp_f64(-(hi - lo)))
}

/// Neumaier compensated floating-point accumulator for quadrature sums.
#[derive(Clone, Copy)]
pub(crate) struct NeumaierSum {
    sum: f64,
    comp: f64,
}

impl NeumaierSum {
    /// Creates a zeroed Neumaier accumulator.
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            sum: 0.0,
            comp: 0.0,
        }
    }

    /// Accumulates `term` with first-order compensation.
    #[inline]
    pub(crate) fn add(&mut self, term: f64) {
        let t = self.sum + term;
        if abs_f64(self.sum) >= abs_f64(term) {
            self.comp += (self.sum - t) + term;
        } else {
            self.comp += (term - t) + self.sum;
        }
        self.sum = t;
    }

    /// Returns the compensated total sum.
    #[inline]
    pub(crate) fn finish(self) -> f64 {
        self.sum + self.comp
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f64::consts::LN_2;

    #[test]
    fn exp_edges_and_subnormals() {
        assert!(exp_f64(f64::NAN).is_nan());
        assert_eq!(exp_f64(f64::NEG_INFINITY), 0.0);
        assert_eq!(exp_f64(-745.2), 0.0);
        assert_eq!(exp_f64(-800.0), 0.0);
        assert_eq!(exp_f64(709.78), f64::INFINITY);
        assert_eq!(exp_f64(f64::INFINITY), f64::INFINITY);
        assert_eq!(exp_f64(0.0), 1.0);
        assert_eq!(exp_f64(-0.0), 1.0);

        // Subnormal result at -744.44 (near ln(2^-1074)) and boundary near k = 1024.
        let sub = exp_f64(-744.0);
        assert!(sub > 0.0 && sub < f64::MIN_POSITIVE);
        let huge = exp_f64(709.77);
        assert!(huge.is_finite() && huge > 1.0e308);
    }

    #[test]
    fn expm1_ln_log1p_lse_edges() {
        assert!(expm1_f64(f64::NAN).is_nan());
        assert_eq!(expm1_f64(f64::INFINITY), f64::INFINITY);
        assert_eq!(expm1_f64(f64::NEG_INFINITY), -1.0);
        assert!(expm1_f64(-0.0).is_sign_negative());
        assert_eq!(expm1_f64(-0.0), 0.0);
        assert!(abs_f64(expm1_f64(1.0e-15) - 1.0e-15) < 1.0e-29);

        assert!(ln_f64(f64::NAN).is_nan());
        assert!(ln_f64(-1.0).is_nan());
        assert_eq!(ln_f64(0.0), f64::NEG_INFINITY);
        assert_eq!(ln_f64(-0.0), f64::NEG_INFINITY);
        assert_eq!(ln_f64(f64::INFINITY), f64::INFINITY);
        assert_eq!(ln_f64(1.0), 0.0);
        assert_eq!(ln_f64(2.0), LN_2);

        // Subnormal ln accuracy: ln(2^-1074) = -1074 * ln(2).
        let min_sub = f64::from_bits(1);
        assert!(abs_f64(ln_f64(min_sub) - (-1074.0 * LN_2)) < 1.0e-11);

        assert!(log1p_f64(f64::NAN).is_nan());
        assert!(log1p_f64(-2.0).is_nan());
        assert_eq!(log1p_f64(-1.0), f64::NEG_INFINITY);
        assert_eq!(log1p_f64(f64::INFINITY), f64::INFINITY);
        assert!(abs_f64(log1p_f64(1.0e-15) - 1.0e-15) < 1.0e-29);

        assert!(lse_f64(f64::NAN, 1.0).is_nan());
        assert!(lse_f64(1.0, f64::NAN).is_nan());
        assert_eq!(lse_f64(f64::INFINITY, f64::NEG_INFINITY), f64::INFINITY);
        assert_eq!(lse_f64(f64::NEG_INFINITY, f64::INFINITY), f64::INFINITY);
        assert_eq!(
            lse_f64(f64::NEG_INFINITY, f64::NEG_INFINITY),
            f64::NEG_INFINITY
        );
        assert_eq!(lse_f64(f64::NEG_INFINITY, 3.25), 3.25);
        assert_eq!(lse_f64(3.25, f64::NEG_INFINITY), 3.25);
        assert_eq!(lse_f64(0.0, 0.0), LN_2);
        assert_eq!(lse_f64(1000.0, -1000.0), 1000.0);
    }

    #[test]
    fn neumaier_avoids_cancellation() {
        let mut acc = NeumaierSum::new();
        for &x in &[1.0, 1.0e16, 1.0, -1.0e16] {
            acc.add(x);
        }
        assert_eq!(acc.finish(), 2.0);
    }

    #[cfg(feature = "std")]
    #[test]
    fn matches_std_libm_across_domain() {
        for &x in &[
            -745.0, -740.0, -708.4, -700.0, -50.0, -1.0, -1.0e-5, -1.0e-12, 0.0, 1.0e-12, 1.0e-5,
            0.5, 1.0, 50.0, 709.0, 709.77,
        ] {
            let got = exp_f64(x);
            let want = x.exp();
            let rel = (got - want).abs() / want;
            assert!(rel < 1.0e-14, "exp({x}): got={got} want={want} rel={rel}");
        }

        for &x in &[
            -1.0e-15, -1.0e-8, -1.0e-4, -0.5, 0.0, 1.0e-15, 1.0e-8, 9.9e-5, 1.1e-4, 0.5, 10.0,
        ] {
            let got_em1 = expm1_f64(x);
            let want_em1 = x.exp_m1();
            let err_em1 = (got_em1 - want_em1).abs() / want_em1.abs().max(1.0e-30);
            assert!(
                err_em1 < 1.0e-14,
                "expm1({x}): got={got_em1} want={want_em1}"
            );

            if x > -1.0 {
                let got_lp = log1p_f64(x);
                let want_lp = x.ln_1p();
                let err_lp = (got_lp - want_lp).abs() / want_lp.abs().max(1.0e-30);
                assert!(err_lp < 1.0e-14, "log1p({x}): got={got_lp} want={want_lp}");
            }
        }

        for &x in &[
            f64::from_bits(1),
            f64::from_bits(1 << 30),
            f64::MIN_POSITIVE,
            1.0e-200,
            1.0e-10,
            0.5,
            1.0,
            core::f64::consts::E,
            1.2345e100,
            f64::MAX,
        ] {
            let got = ln_f64(x);
            let want = x.ln();
            let err = (got - want).abs() / want.abs().max(1.0);
            assert!(err < 1.0e-14, "ln({x}): got={got} want={want}");
        }

        for &(a, b) in &[(-100.0, -100.0), (-5.0, -4.9), (0.0, 1.0), (10.0, -20.0)] {
            let got = lse_f64(a, b);
            let hi = a.max(b);
            let want = hi + (-(a - b).abs()).exp().ln_1p();
            assert!((got - want).abs() < 1.0e-14, "lse({a}, {b})");
        }
    }
}
