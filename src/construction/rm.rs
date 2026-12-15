use crate::alloc_util::alloc_boxed_filled;
use crate::construction::order::{FrozenSet, ReliabilityOrder, iota_u32};
use crate::error::Error;
use core::mem::size_of;

/// Constructs the frozen set for a classical binary Reed–Muller code
/// `RM(r, m)` of length `N = 2^m` over natural-order `G_N = F^{otimes m}`.
///
/// Freezes every transform coordinate `i` whose binary Hamming weight
/// `i.count_ones()` is strictly less than `m - r`.
///
/// # Errors
///
/// Returns [`Error::GeometryOverflow`] if `2^m` overflows `usize` or `u32`
/// coordinate limits, or [`Error::InvalidDimension`] if `r > m`.
pub fn reed_muller(r: usize, m: usize) -> Result<FrozenSet, Error> {
    let length = u32::try_from(m)
        .ok()
        .and_then(|shift| 1usize.checked_shl(shift))
        .ok_or(Error::GeometryOverflow {
            count: 1,
            factor: m,
        })?;
    if u32::try_from(length).is_err() {
        return Err(Error::GeometryOverflow {
            count: length,
            factor: size_of::<u32>(),
        });
    }
    if r > m {
        return Err(Error::InvalidDimension {
            length,
            dimension: r,
        });
    }

    let min_weight = (m - r) as u32;
    let mut frozen = alloc_boxed_filled(length, false)?;
    for (i, slot) in frozen.iter_mut().enumerate() {
        *slot = i.count_ones() < min_weight;
    }

    FrozenSet::from_frozen_mask(&frozen)
}

/// Constructs an RM-polar [`FrozenSet`] of length `length` and dimension `k`.
///
/// Coordinates `0..length` are ordered from least reliable to most reliable by
/// ascending Hamming weight `i.count_ones()`, breaking ties using `tie_breaker`
/// (`tie_breaker.rank_of(i)` ascending) and then natural index `i`; the `k`
/// highest-ranked coordinates form the information set.
///
/// # Errors
///
/// Returns [`Error::InvalidDimension`] if `length != tie_breaker.len()` or
/// `k > length`.
pub fn rm_polar(
    length: usize,
    k: usize,
    tie_breaker: &ReliabilityOrder,
) -> Result<FrozenSet, Error> {
    if length != tie_breaker.len() || k > length {
        return Err(Error::InvalidDimension {
            length,
            dimension: k,
        });
    }

    let mut indices = iota_u32(length)?;
    indices.sort_unstable_by(|&a, &b| {
        a.count_ones()
            .cmp(&b.count_ones())
            .then_with(|| {
                tie_breaker
                    .rank_of(a as usize)
                    .cmp(&tie_breaker.rank_of(b as usize))
            })
            .then_with(|| a.cmp(&b))
    });

    let rm_order = ReliabilityOrder::from_permutation_vec(indices)?;
    FrozenSet::from_order(&rm_order, k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reed_muller_dimensions_and_sets() {
        let rm00 = reed_muller(0, 0).unwrap();
        assert_eq!(rm00.length(), 1);
        assert_eq!(rm00.dimension(), 1);
        assert_eq!(rm00.info_indices(), &[0]);

        let rm03 = reed_muller(0, 3).unwrap();
        assert_eq!(rm03.length(), 8);
        assert_eq!(rm03.dimension(), 1);
        assert_eq!(rm03.info_indices(), &[7]);

        let rm13 = reed_muller(1, 3).unwrap();
        assert_eq!(rm13.length(), 8);
        assert_eq!(rm13.dimension(), 4);
        assert_eq!(rm13.info_indices(), &[3, 5, 6, 7]);

        let rm23 = reed_muller(2, 3).unwrap();
        assert_eq!(rm23.dimension(), 7);
        assert_eq!(rm23.info_indices(), &[1, 2, 3, 4, 5, 6, 7]);

        let rm33 = reed_muller(3, 3).unwrap();
        assert_eq!(rm33.dimension(), 8);

        let rm14 = reed_muller(1, 4).unwrap();
        assert_eq!(rm14.length(), 16);
        assert_eq!(rm14.dimension(), 5);

        let rm25 = reed_muller(2, 5).unwrap();
        assert_eq!(rm25.length(), 32);
        assert_eq!(rm25.dimension(), 16);
    }

    #[test]
    fn reed_muller_rejects_invalid_params() {
        assert_eq!(
            reed_muller(4, 3),
            Err(Error::InvalidDimension {
                length: 8,
                dimension: 4,
            })
        );
        assert!(matches!(
            reed_muller(1, 32),
            Err(Error::GeometryOverflow { .. })
        ));
        assert_eq!(
            reed_muller(1, 100),
            Err(Error::GeometryOverflow {
                count: 1,
                factor: 100,
            })
        );
    }

    #[test]
    fn rm_polar_tie_breaking_and_validation() {
        // Weight classes for N=8: wt3={7}, wt2={3,5,6}, wt1={1,2,4}, wt0={0}.
        // Choosing k=3 selects 7 plus the two highest-ranked coordinates in {3,5,6}.
        let natural = ReliabilityOrder::from_ranking(&[0, 1, 2, 3, 4, 5, 6, 7]).unwrap();
        let fs_nat = rm_polar(8, 3, &natural).unwrap();
        assert_eq!(fs_nat.info_indices(), &[5, 6, 7]);

        // Reversed tie-breaker prefers lower natural indices within weight 2.
        let reversed = ReliabilityOrder::from_ranking(&[7, 6, 5, 4, 3, 2, 1, 0]).unwrap();
        let fs_rev = rm_polar(8, 3, &reversed).unwrap();
        assert_eq!(fs_rev.info_indices(), &[3, 5, 7]);

        assert_eq!(rm_polar(8, 0, &natural).unwrap().dimension(), 0);
        assert_eq!(rm_polar(8, 8, &natural).unwrap().dimension(), 8);

        assert_eq!(
            rm_polar(4, 2, &natural),
            Err(Error::InvalidDimension {
                length: 4,
                dimension: 2,
            })
        );
        assert_eq!(
            rm_polar(8, 9, &natural),
            Err(Error::InvalidDimension {
                length: 8,
                dimension: 9,
            })
        );
    }
}
