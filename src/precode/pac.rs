//! Polarization-Adjusted Convolutional (PAC) precoders and bounded causal constraint expansion.

use crate::alloc_util::{alloc_vec_filled, try_reserve_vec};
use crate::code::Constraint;
use crate::construction::FrozenSet;
use crate::error::Error;
use alloc::boxed::Box;
use alloc::vec::Vec;

/// Default maximum total expanded causal affine dependencies permitted by
/// [`Pac::expand_constraints`].
pub const DEFAULT_DEPENDENCY_LIMIT: usize = 1 << 20;

/// Polarization-Adjusted Convolutional (PAC) precoder over `GF(2)`.
///
/// Represents a causal rate-1 convolutional filter
/// `g(D) = 1 + g_1 D + ... + g_d D^d` with `g_0 = 1`, mapping an unprecoded
/// transform-input vector `v` (`0` on frozen coordinates) to `u = v * T` via
/// `u_i = v_i ^ xor_{l=1..=min(i, d)} (g_l & v_{i - l})`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pac {
    taps: Box<[u8]>,
}

impl Pac {
    /// Constructs a [`Pac`] precoder from impulse-response taps `g_0, ..., g_d`.
    ///
    /// Trailing zero taps are preserved in [`Pac::taps`] and [`Pac::degree`].
    ///
    /// # Errors
    ///
    /// - Returns [`Error::InvalidPrecoder`] with `index: 0` if `taps` is empty
    ///   or `taps[0] != 1`.
    /// - Returns [`Error::InvalidPrecoder`] with `index` if any tap exceeds `1`.
    /// - Returns [`Error::ReserveFailed`] if heap allocation fails.
    pub fn new(taps: &[u8]) -> Result<Self, Error> {
        if taps.is_empty() || taps[0] != 1 {
            return Err(Error::InvalidPrecoder { index: 0 });
        }
        for (index, &tap) in taps.iter().enumerate().skip(1) {
            if tap > 1 {
                return Err(Error::InvalidPrecoder { index });
            }
        }
        let mut owned = try_reserve_vec::<u8>(taps.len())?;
        owned.extend_from_slice(taps);
        Ok(Self {
            taps: owned.into_boxed_slice(),
        })
    }

    /// Returns the binary impulse-response tap coefficients `[1, g_1, ..., g_d]`.
    #[inline]
    #[must_use]
    pub fn taps(&self) -> &[u8] {
        &self.taps
    }

    /// Returns the tap polynomial degree `taps().len() - 1` (including any
    /// trailing zero taps).
    #[inline]
    #[must_use]
    pub fn degree(&self) -> usize {
        self.taps.len() - 1
    }

    #[inline]
    fn effective_degree(&self) -> usize {
        self.taps.iter().rposition(|&b| b == 1).unwrap_or(0)
    }

    /// Convolves unprecoded bits `v` into precoded transform-input bits `out_u`.
    ///
    /// Computes `out_u[i] = v[i] ^ xor_{l=1..=min(i, d)} (g[l] & v[i - l])`.
    ///
    /// # Panics
    ///
    /// Panics if `v.len() != out_u.len()` or if any byte in `v` exceeds `1`,
    /// before mutating `out_u`.
    #[track_caller]
    pub fn convolve_into(&self, v: &[u8], out_u: &mut [u8]) {
        assert_eq!(
            v.len(),
            out_u.len(),
            "Pac::convolve_into: input length {} does not match output length {}",
            v.len(),
            out_u.len()
        );
        for (index, &bit) in v.iter().enumerate() {
            assert!(
                bit <= 1,
                "Pac::convolve_into: non-binary byte {bit} at coordinate {index}"
            );
        }

        let eff_deg = self.effective_degree();
        for (i, (&vi, dst)) in v.iter().zip(out_u.iter_mut()).enumerate() {
            let mut acc = vi;
            let max_l = i.min(eff_deg);
            for (&tap, &prev) in self.taps[1..=max_l]
                .iter()
                .zip(v[i - max_l..i].iter().rev())
            {
                acc ^= tap & prev;
            }
            *dst = acc;
        }
    }

    /// Recovers unprecoded bits `out_v` from precoded bits `u` using the
    /// exact causal feedback inverse `v_i = u_i ^ xor_{l=1..=min(i, d)} (g_l & v_{i - l})`.
    ///
    /// # Panics
    ///
    /// Panics if `u.len() != out_v.len()` or if any byte in `u` exceeds `1`,
    /// before mutating `out_v`.
    #[track_caller]
    pub fn recover_v_into(&self, u: &[u8], out_v: &mut [u8]) {
        assert_eq!(
            u.len(),
            out_v.len(),
            "Pac::recover_v_into: input length {} does not match output length {}",
            u.len(),
            out_v.len()
        );
        for (index, &bit) in u.iter().enumerate() {
            assert!(
                bit <= 1,
                "Pac::recover_v_into: non-binary byte {bit} at coordinate {index}"
            );
        }

        let eff_deg = self.effective_degree();
        for (i, &ui) in u.iter().enumerate() {
            let mut acc = ui;
            let max_l = i.min(eff_deg);
            for (&tap, &prev) in self.taps[1..=max_l]
                .iter()
                .zip(out_v[i - max_l..i].iter().rev())
            {
                acc ^= tap & prev;
            }
            out_v[i] = acc;
        }
    }

    /// Computes the power-series inverse `h(D) = g(D)^{-1} mod D^{length}` in `GF(2)[[D]]`.
    ///
    /// Satisfies `h[0] == 1` (for `length > 0`) and
    /// `h[t] = xor_{l=1..=min(t, d)} (g[l] & h[t - l])`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] if the `length`-byte output allocation fails.
    pub fn inverse_taps(&self, length: usize) -> Result<Vec<u8>, Error> {
        if length == 0 {
            return Ok(Vec::new());
        }
        let mut h = alloc_vec_filled::<u8>(length, 0)?;
        h[0] = 1;
        let eff_deg = self.effective_degree();
        for t in 1..length {
            let max_l = t.min(eff_deg);
            let mut acc = 0u8;
            for (&tap, &prev) in self.taps[1..=max_l]
                .iter()
                .zip(h[t - max_l..t].iter().rev())
            {
                acc ^= tap & prev;
            }
            h[t] = acc;
        }
        Ok(h)
    }

    fn count_with_inverse_taps(h: &[u8], frozen: &FrozenSet) -> Result<usize, Error> {
        let mut total = 0usize;
        let mut prefix_ones = 0usize;
        for (i, &hi) in h.iter().enumerate() {
            if i > 0 {
                prefix_ones += usize::from(hi);
            }
            if frozen.is_frozen(i) {
                total = total
                    .checked_add(prefix_ones)
                    .ok_or(Error::GeometryOverflow {
                        count: total,
                        factor: 1,
                    })?;
            }
        }
        Ok(total)
    }

    /// Counts the total number of expanded causal affine dependency edges
    /// `sum_{i in F} |D_i|` implied by `frozen` and `self.inverse_taps(frozen.length())`.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::ReserveFailed`] if inverse-tap allocation fails.
    /// - Returns [`Error::GeometryOverflow`] if the total dependency count
    ///   exceeds `usize::MAX`.
    pub fn count_affine_dependencies(&self, frozen: &FrozenSet) -> Result<usize, Error> {
        let h = self.inverse_taps(frozen.length())?;
        Self::count_with_inverse_taps(&h, frozen)
    }

    /// Expands a frozen-coordinate set `frozen` under this PAC precoder into a
    /// length-`frozen.length()` slice of transform-input [`Constraint`] entries.
    ///
    /// Unfrozen coordinates receive [`Constraint::Free`]. Frozen coordinates
    /// `i` with no nonzero `j < i` satisfying `h[i - j] == 1` receive
    /// [`Constraint::FrozenZero`]; otherwise they receive
    /// [`Constraint::Causal`] with `constant: false` and strictly ascending
    /// dependencies `j`.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::DependencyLimit`] if the total expanded dependency
    ///   count exceeds `dependency_limit`.
    /// - Returns [`Error::GeometryOverflow`] if the dependency sum overflows `usize`.
    /// - Returns [`Error::ReserveFailed`] if heap allocation fails.
    pub fn expand_constraints(
        &self,
        frozen: &FrozenSet,
        dependency_limit: usize,
    ) -> Result<Vec<Constraint>, Error> {
        let n = frozen.length();
        let h = self.inverse_taps(n)?;
        let required = Self::count_with_inverse_taps(&h, frozen)?;
        if required > dependency_limit {
            return Err(Error::DependencyLimit {
                required,
                limit: dependency_limit,
            });
        }

        let mut constraints = try_reserve_vec::<Constraint>(n)?;
        let mut prefix_ones = 0usize;
        for (i, &hi) in h.iter().enumerate() {
            if i > 0 {
                prefix_ones += usize::from(hi);
            }
            if !frozen.is_frozen(i) {
                constraints.push(Constraint::Free);
            } else if prefix_ones == 0 {
                constraints.push(Constraint::FrozenZero);
            } else {
                let mut deps = try_reserve_vec::<usize>(prefix_ones)?;
                for j in 0..i {
                    if h[i - j] == 1 {
                        deps.push(j);
                    }
                }
                constraints.push(Constraint::Causal {
                    constant: false,
                    dependencies: deps,
                });
            }
        }
        Ok(constraints)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::construction::from_frozen_mask;
    use alloc::vec;

    fn assert_constraints_satisfied(constraints: &[Constraint], u: &[u8]) {
        assert_eq!(constraints.len(), u.len());
        for (idx, (constraint, &ui)) in constraints.iter().zip(u.iter()).enumerate() {
            match constraint {
                Constraint::Free => {}
                Constraint::FrozenZero => assert_eq!(ui, 0, "expected u[{idx}] == 0"),
                Constraint::FrozenOne => assert_eq!(ui, 1, "expected u[{idx}] == 1"),
                Constraint::Causal {
                    constant,
                    dependencies,
                } => {
                    let mut rhs = u8::from(*constant);
                    for &dep in dependencies {
                        assert!(dep < idx, "non-causal dep {dep} >= {idx}");
                        rhs ^= u[dep];
                    }
                    assert_eq!(ui, rhs, "affine constraint mismatch at {idx}");
                }
            }
        }
    }

    #[test]
    fn pac_constructor_validation() {
        assert_eq!(Pac::new(&[]), Err(Error::InvalidPrecoder { index: 0 }));
        assert_eq!(Pac::new(&[0, 1]), Err(Error::InvalidPrecoder { index: 0 }));
        assert_eq!(Pac::new(&[2, 1]), Err(Error::InvalidPrecoder { index: 0 }));
        assert_eq!(
            Pac::new(&[1, 0, 2]),
            Err(Error::InvalidPrecoder { index: 2 })
        );

        let id = Pac::new(&[1]).unwrap();
        assert_eq!(id.taps(), &[1]);
        assert_eq!(id.degree(), 0);

        let padded = Pac::new(&[1, 1, 0, 0]).unwrap();
        assert_eq!(padded.taps(), &[1, 1, 0, 0]);
        assert_eq!(padded.degree(), 3);
    }

    #[test]
    fn inverse_taps_and_convolution_round_trip() {
        // g(D) = 1 + D => h(D) = 1 + D + D^2 + ...
        let pac_1d = Pac::new(&[1, 1]).unwrap();
        assert_eq!(pac_1d.inverse_taps(0).unwrap(), Vec::<u8>::new());
        assert_eq!(pac_1d.inverse_taps(1).unwrap(), vec![1]);
        assert_eq!(pac_1d.inverse_taps(8).unwrap(), vec![1; 8]);

        // g(D) = 1 + D + D^3 => periodic inverse of period 7
        let pac_lfsr = Pac::new(&[1, 1, 0, 1]).unwrap();
        let h_lfsr = pac_lfsr.inverse_taps(16).unwrap();
        assert_eq!(h_lfsr, vec![1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1]);

        // Arıkan (133)_8 PAC polynomial: [1, 0, 1, 1, 0, 1, 1]
        let pac_133 = Pac::new(&[1, 0, 1, 1, 0, 1, 1]).unwrap();
        let h_133 = pac_133.inverse_taps(32).unwrap();
        // Verify g(D) * h(D) == 1 mod D^32 via convolution of h_133
        let mut unit = [0u8; 32];
        pac_133.convolve_into(&h_133, &mut unit);
        assert_eq!(unit[0], 1);
        assert!(unit[1..].iter().all(|&b| b == 0));

        // Round-trip convolve_into <-> recover_v_into across all lengths and trailing zeros
        for pac in [
            Pac::new(&[1]).unwrap(),
            Pac::new(&[1, 1, 0]).unwrap(),
            pac_1d,
            pac_lfsr,
            pac_133,
        ] {
            let mut seed = 0x1234_5678_9abc_def0_u64;
            for n in [0usize, 1, 2, 7, 16, 64] {
                let mut v = vec![0u8; n];
                for slot in &mut v {
                    seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    *slot = ((seed >> 63) & 1) as u8;
                }
                let mut u = vec![0u8; n];
                let mut recovered = vec![0u8; n];
                pac.convolve_into(&v, &mut u);
                pac.recover_v_into(&u, &mut recovered);
                assert_eq!(recovered, v);
            }
        }
    }

    #[test]
    #[should_panic(expected = "Pac::convolve_into: input length 2 does not match output length 3")]
    fn convolve_panics_on_length_mismatch() {
        let pac = Pac::new(&[1, 1]).unwrap();
        let mut out = [0u8; 3];
        pac.convolve_into(&[0, 1], &mut out);
    }

    #[test]
    #[should_panic(expected = "Pac::recover_v_into: non-binary byte 2 at coordinate 1")]
    fn recover_panics_on_non_binary_input() {
        let pac = Pac::new(&[1, 1]).unwrap();
        let mut out = [0u8; 2];
        pac.recover_v_into(&[0, 2], &mut out);
    }

    #[test]
    fn expand_constraints_and_dependency_limits() {
        // Frozen {0, 1, 2, 4}, free {3, 5, 6, 7}
        let mask = [true, true, true, false, true, false, false, false];
        let frozen = from_frozen_mask(&mask).unwrap();

        // Identity PAC [1]: zero dependencies even with limit 0.
        let id = Pac::new(&[1]).unwrap();
        assert_eq!(id.count_affine_dependencies(&frozen).unwrap(), 0);
        let id_constraints = id.expand_constraints(&frozen, 0).unwrap();
        assert_eq!(
            id_constraints,
            vec![
                Constraint::FrozenZero,
                Constraint::FrozenZero,
                Constraint::FrozenZero,
                Constraint::Free,
                Constraint::FrozenZero,
                Constraint::Free,
                Constraint::Free,
                Constraint::Free,
            ]
        );

        // g(D) = 1 + D => h(D) = 1 + D + D^2 + ... => |D_0|=0, |D_1|=1, |D_2|=2, |D_4|=4 -> sum = 7.
        let pac_1d = Pac::new(&[1, 1]).unwrap();
        assert_eq!(pac_1d.count_affine_dependencies(&frozen).unwrap(), 7);
        assert_eq!(
            pac_1d.expand_constraints(&frozen, 6),
            Err(Error::DependencyLimit {
                required: 7,
                limit: 6,
            })
        );
        let c_1d = pac_1d.expand_constraints(&frozen, 7).unwrap();
        assert_eq!(
            c_1d,
            vec![
                Constraint::FrozenZero,
                Constraint::Causal {
                    constant: false,
                    dependencies: vec![0],
                },
                Constraint::Causal {
                    constant: false,
                    dependencies: vec![0, 1],
                },
                Constraint::Free,
                Constraint::Causal {
                    constant: false,
                    dependencies: vec![0, 1, 2, 3],
                },
                Constraint::Free,
                Constraint::Free,
                Constraint::Free,
            ]
        );

        let v = [0u8, 0, 0, 1, 0, 0, 1, 1];
        let mut u = [0u8; 8];
        pac_1d.convolve_into(&v, &mut u);
        assert_constraints_satisfied(&c_1d, &u);

        // Verify Arıkan (133)_8 polynomial on N = 16 across all info patterns of a 4-bit message.
        let mut mask_16 = [true; 16];
        for idx in [7usize, 11, 13, 14] {
            mask_16[idx] = false;
        }
        let frozen_16 = from_frozen_mask(&mask_16).unwrap();
        let pac_133 = Pac::new(&[1, 0, 1, 1, 0, 1, 1]).unwrap();
        let count_133 = pac_133.count_affine_dependencies(&frozen_16).unwrap();
        let c_133 = pac_133
            .expand_constraints(&frozen_16, DEFAULT_DEPENDENCY_LIMIT)
            .unwrap();
        let actual_sum: usize = c_133
            .iter()
            .map(|c| match c {
                Constraint::Causal { dependencies, .. } => dependencies.len(),
                _ => 0,
            })
            .sum();
        assert_eq!(actual_sum, count_133);

        for msg in 0u8..16 {
            let mut v16 = [0u8; 16];
            for (bit_idx, &coord) in frozen_16.info_indices().iter().enumerate() {
                v16[coord as usize] = (msg >> bit_idx) & 1;
            }
            let mut u16 = [0u8; 16];
            pac_133.convolve_into(&v16, &mut u16);
            assert_constraints_satisfied(&c_133, &u16);
        }
    }
}
