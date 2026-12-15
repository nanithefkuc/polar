use crate::alloc_util::{alloc_boxed_filled, alloc_vec_filled, try_reserve_vec};
use crate::error::Error;
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::mem::size_of;

/// Validates that `length` is a nonzero power of two whose length fits in `u32`.
#[inline]
pub(crate) fn validate_power_of_two_len(length: usize, dimension: usize) -> Result<(), Error> {
    if length == 0 || !length.is_power_of_two() {
        return Err(Error::InvalidDimension { length, dimension });
    }
    if u32::try_from(length).is_err() {
        return Err(Error::GeometryOverflow {
            count: length,
            factor: size_of::<u32>(),
        });
    }
    Ok(())
}

/// Fallibly allocates `[0, 1, ..., len - 1]` as `Vec<u32>`.
pub(crate) fn iota_u32(len: usize) -> Result<Vec<u32>, Error> {
    let mut indices = try_reserve_vec::<u32>(len)?;
    for i in 0..len as u32 {
        indices.push(i);
    }
    Ok(indices)
}

/// Permutation of transform coordinates `0..N` ordered from least reliable to
/// most reliable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReliabilityOrder {
    order: Box<[u32]>,
    rank: Box<[u32]>,
}

impl ReliabilityOrder {
    /// Builds a [`ReliabilityOrder`] from an explicit least-reliable-first
    /// permutation of `0..order.len()`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidDimension`] if `order.len()` is zero or not a
    /// power of two, [`Error::InvalidRanking`] if any entry is `>= order.len()`,
    /// or [`Error::DuplicateIndex`] if any coordinate repeats.
    pub fn from_ranking(order: &[usize]) -> Result<Self, Error> {
        let len = order.len();
        validate_power_of_two_len(len, len)?;

        let mut seen = alloc_vec_filled(len, false)?;
        let mut out_order = try_reserve_vec::<u32>(len)?;
        let mut rank = alloc_boxed_filled(len, 0u32)?;

        for (pos, &coord) in order.iter().enumerate() {
            if coord >= len {
                return Err(Error::InvalidRanking {
                    position: pos,
                    index: coord,
                });
            }
            if seen[coord] {
                return Err(Error::DuplicateIndex { index: coord });
            }
            seen[coord] = true;
            out_order.push(coord as u32);
            rank[coord] = pos as u32;
        }

        Ok(Self {
            order: out_order.into_boxed_slice(),
            rank,
        })
    }

    /// Builds a [`ReliabilityOrder`] by sorting `scores` ascending (smallest
    /// score first = least reliable first), breaking ties by ascending natural
    /// coordinate index.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidDimension`] if `scores.len()` is zero or not a
    /// power of two, or [`Error::InvalidReliability`] if any entry is `NaN`.
    pub fn from_scores_ascending(scores: &[f64]) -> Result<Self, Error> {
        Self::from_scores(scores, false)
    }

    /// Builds a [`ReliabilityOrder`] by sorting `scores` descending (largest
    /// score first = least reliable first), breaking ties by ascending natural
    /// coordinate index.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidDimension`] if `scores.len()` is zero or not a
    /// power of two, or [`Error::InvalidReliability`] if any entry is `NaN`.
    pub fn from_scores_descending(scores: &[f64]) -> Result<Self, Error> {
        Self::from_scores(scores, true)
    }

    fn from_scores(scores: &[f64], descending: bool) -> Result<Self, Error> {
        let len = scores.len();
        validate_power_of_two_len(len, len)?;

        for (index, &score) in scores.iter().enumerate() {
            if score.is_nan() {
                return Err(Error::InvalidReliability { index });
            }
        }

        let mut indices = iota_u32(len)?;
        indices.sort_unstable_by(|&a, &b| {
            let sa = scores[a as usize];
            let sb = scores[b as usize];
            let cmp = if descending {
                sb.total_cmp(&sa)
            } else {
                sa.total_cmp(&sb)
            };
            cmp.then_with(|| a.cmp(&b))
        });

        Self::from_permutation_vec(indices)
    }

    /// Builds a [`ReliabilityOrder`] from an already validated permutation of
    /// `0..order.len()`.
    pub(crate) fn from_permutation_vec(order: Vec<u32>) -> Result<Self, Error> {
        let len = order.len();
        let mut rank = alloc_boxed_filled(len, 0u32)?;
        for (pos, &coord) in order.iter().enumerate() {
            rank[coord as usize] = pos as u32;
        }
        Ok(Self {
            order: order.into_boxed_slice(),
            rank,
        })
    }

    /// Mother block length `N`.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.order.len()
    }

    /// Returns `true` if the block length is zero (always `false` for valid orders).
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    /// Returns the coordinate permutation ordered from least reliable to most
    /// reliable.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u32] {
        &self.order
    }

    /// Returns the zero-based reliability rank (`0..N`, higher = more reliable)
    /// of coordinate `coord`, or `None` if `coord >= self.len()`.
    #[inline]
    #[must_use]
    pub fn rank_of(&self, coord: usize) -> Option<usize> {
        self.rank.get(coord).map(|&r| r as usize)
    }
}

/// Partition of a length-`N` transform input into frozen coordinates and
/// ascending information coordinates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrozenSet {
    length: usize,
    info_indices: Box<[u32]>,
    is_frozen: Box<[bool]>,
}

impl FrozenSet {
    fn from_selected_info(length: usize, selected: &[u32]) -> Result<Self, Error> {
        let mut is_frozen = alloc_boxed_filled(length, true)?;
        let mut info_indices = try_reserve_vec::<u32>(selected.len())?;
        for &coord in selected {
            is_frozen[coord as usize] = false;
            info_indices.push(coord);
        }
        info_indices.sort_unstable();

        Ok(Self {
            length,
            info_indices: info_indices.into_boxed_slice(),
            is_frozen,
        })
    }

    /// Selects the `k` most reliable coordinates from `order` (the last `k`
    /// entries) and freezes all remaining positions.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidDimension`] if `k > order.len()`.
    pub fn from_order(order: &ReliabilityOrder, k: usize) -> Result<Self, Error> {
        let length = order.len();
        if k > length {
            return Err(Error::InvalidDimension {
                length,
                dimension: k,
            });
        }
        Self::from_selected_info(length, &order.as_slice()[length - k..])
    }

    /// Selects the `k` most reliable eligible coordinates from `order` among
    /// those with `!pre_frozen[coord]`, freezing all other coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidDimension`] if `pre_frozen.len() != order.len()`,
    /// or [`Error::InsufficientPositions`] if fewer than `k` eligible positions
    /// remain.
    pub fn from_order_excluding(
        order: &ReliabilityOrder,
        k: usize,
        pre_frozen: &[bool],
    ) -> Result<Self, Error> {
        let length = order.len();
        if pre_frozen.len() != length {
            return Err(Error::InvalidDimension {
                length,
                dimension: pre_frozen.len(),
            });
        }

        let mut eligible = try_reserve_vec::<u32>(length)?;
        for &coord in order.as_slice() {
            if !pre_frozen[coord as usize] {
                eligible.push(coord);
            }
        }
        let available = eligible.len();
        if available < k {
            return Err(Error::InsufficientPositions {
                required: k,
                available,
            });
        }

        Self::from_selected_info(length, &eligible[available - k..])
    }

    /// Builds a [`FrozenSet`] from an explicit mother block length `length` and
    /// information coordinate list `info_set`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidDimension`] if `length` is zero or not a power of
    /// two, [`Error::InvalidRanking`] if any coordinate is `>= length`, or
    /// [`Error::DuplicateIndex`] if any coordinate appears more than once.
    pub fn from_information_set(length: usize, info_set: &[usize]) -> Result<Self, Error> {
        validate_power_of_two_len(length, info_set.len())?;

        let mut is_frozen = alloc_boxed_filled(length, true)?;
        let mut info_indices = try_reserve_vec::<u32>(info_set.len().min(length))?;

        for (position, &index) in info_set.iter().enumerate() {
            if index >= length {
                return Err(Error::InvalidRanking { position, index });
            }
            if !is_frozen[index] {
                return Err(Error::DuplicateIndex { index });
            }
            is_frozen[index] = false;
            info_indices.push(index as u32);
        }
        info_indices.sort_unstable();

        Ok(Self {
            length,
            info_indices: info_indices.into_boxed_slice(),
            is_frozen,
        })
    }

    /// Builds a [`FrozenSet`] from an explicit boolean mask where `true` denotes
    /// a frozen coordinate.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidDimension`] if `frozen.len()` is zero or not a
    /// power of two.
    pub fn from_frozen_mask(frozen: &[bool]) -> Result<Self, Error> {
        let length = frozen.len();
        validate_power_of_two_len(length, length)?;

        let k = frozen.iter().filter(|&&f| !f).count();
        let mut is_frozen = alloc_boxed_filled(length, false)?;
        is_frozen.copy_from_slice(frozen);

        let mut info_indices = try_reserve_vec::<u32>(k)?;
        for (idx, &f) in frozen.iter().enumerate() {
            if !f {
                info_indices.push(idx as u32);
            }
        }

        Ok(Self {
            length,
            info_indices: info_indices.into_boxed_slice(),
            is_frozen,
        })
    }

    /// Mother block length `N`.
    #[inline]
    #[must_use]
    pub fn length(&self) -> usize {
        self.length
    }

    /// Information dimension `K` (number of unfrozen coordinates).
    #[inline]
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.info_indices.len()
    }

    /// Frozen coordinate count `N - K`.
    #[inline]
    #[must_use]
    pub fn frozen_count(&self) -> usize {
        self.length - self.info_indices.len()
    }

    /// Ascending slice of unfrozen information coordinate indices.
    #[inline]
    #[must_use]
    pub fn info_indices(&self) -> &[u32] {
        &self.info_indices
    }

    /// Returns `true` if coordinate `index` is frozen.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.length()`.
    #[inline]
    #[must_use]
    #[track_caller]
    pub fn is_frozen(&self, index: usize) -> bool {
        assert!(
            index < self.length,
            "FrozenSet::is_frozen: index {index} out of bounds for length {}",
            self.length
        );
        self.is_frozen[index]
    }

    /// Boolean slice of length `N` where `true` indicates a frozen coordinate.
    #[inline]
    #[must_use]
    pub fn frozen_mask(&self) -> &[bool] {
        &self.is_frozen
    }
}

/// Builds a [`FrozenSet`] from an explicit mother block length `length` and
/// information coordinate list `info_set`.
///
/// # Errors
///
/// Returns [`Error::InvalidDimension`], [`Error::InvalidRanking`], or
/// [`Error::DuplicateIndex`] on invalid inputs.
#[inline]
pub fn from_information_set(length: usize, info_set: &[usize]) -> Result<FrozenSet, Error> {
    FrozenSet::from_information_set(length, info_set)
}

/// Builds a [`FrozenSet`] from an explicit boolean frozen mask (`true` = frozen).
///
/// # Errors
///
/// Returns [`Error::InvalidDimension`] if `frozen.len()` is zero or not a power
/// of two.
#[inline]
pub fn from_frozen_mask(frozen: &[bool]) -> Result<FrozenSet, Error> {
    FrozenSet::from_frozen_mask(frozen)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reliability_order_ranking_and_errors() {
        assert_eq!(
            ReliabilityOrder::from_ranking(&[]),
            Err(Error::InvalidDimension {
                length: 0,
                dimension: 0,
            })
        );
        assert_eq!(
            ReliabilityOrder::from_ranking(&[0, 1, 2]),
            Err(Error::InvalidDimension {
                length: 3,
                dimension: 3,
            })
        );
        assert_eq!(
            ReliabilityOrder::from_ranking(&[0, 4, 1, 2]),
            Err(Error::InvalidRanking {
                position: 1,
                index: 4,
            })
        );
        assert_eq!(
            ReliabilityOrder::from_ranking(&[0, 2, 1, 2]),
            Err(Error::DuplicateIndex { index: 2 })
        );

        let ord = ReliabilityOrder::from_ranking(&[2, 0, 3, 1]).unwrap();
        assert_eq!(ord.len(), 4);
        assert!(!ord.is_empty());
        assert_eq!(ord.as_slice(), &[2, 0, 3, 1]);
        assert_eq!(ord.rank_of(2), Some(0));
        assert_eq!(ord.rank_of(0), Some(1));
        assert_eq!(ord.rank_of(3), Some(2));
        assert_eq!(ord.rank_of(1), Some(3));
        assert_eq!(ord.rank_of(4), None);

        let one = ReliabilityOrder::from_ranking(&[0]).unwrap();
        assert_eq!(one.len(), 1);
        assert_eq!(one.as_slice(), &[0]);
    }

    #[test]
    fn reliability_order_scores_and_ties() {
        assert_eq!(
            ReliabilityOrder::from_scores_ascending(&[1.0, f64::NAN, 2.0, 3.0]),
            Err(Error::InvalidReliability { index: 1 })
        );
        assert_eq!(
            ReliabilityOrder::from_scores_descending(&[1.0, 2.0, 3.0]),
            Err(Error::InvalidDimension {
                length: 3,
                dimension: 3,
            })
        );

        let asc = ReliabilityOrder::from_scores_ascending(&[1.0, 0.0, 1.0, f64::INFINITY]).unwrap();
        assert_eq!(asc.as_slice(), &[1, 0, 2, 3]);

        let desc = ReliabilityOrder::from_scores_descending(&[1.0, 2.0, 1.0, 0.0]).unwrap();
        assert_eq!(desc.as_slice(), &[1, 0, 2, 3]);
    }

    #[test]
    fn frozen_set_constructors_and_queries() {
        let ord = ReliabilityOrder::from_ranking(&[0, 2, 1, 3]).unwrap();

        let empty = FrozenSet::from_order(&ord, 0).unwrap();
        assert_eq!(empty.length(), 4);
        assert_eq!(empty.dimension(), 0);
        assert_eq!(empty.frozen_count(), 4);
        assert!(empty.info_indices().is_empty());
        assert_eq!(empty.frozen_mask(), &[true, true, true, true]);

        let fs = FrozenSet::from_order(&ord, 2).unwrap();
        assert_eq!(fs.dimension(), 2);
        assert_eq!(fs.frozen_count(), 2);
        assert_eq!(fs.info_indices(), &[1, 3]);
        assert!(fs.is_frozen(0));
        assert!(!fs.is_frozen(1));
        assert!(fs.is_frozen(2));
        assert!(!fs.is_frozen(3));

        assert_eq!(
            FrozenSet::from_order(&ord, 5),
            Err(Error::InvalidDimension {
                length: 4,
                dimension: 5,
            })
        );

        let excl = FrozenSet::from_order_excluding(&ord, 2, &[false, true, false, false]).unwrap();
        assert_eq!(excl.info_indices(), &[2, 3]);

        assert_eq!(
            FrozenSet::from_order_excluding(&ord, 2, &[false, true]),
            Err(Error::InvalidDimension {
                length: 4,
                dimension: 2,
            })
        );
        assert_eq!(
            FrozenSet::from_order_excluding(&ord, 3, &[false, true, true, false]),
            Err(Error::InsufficientPositions {
                required: 3,
                available: 2,
            })
        );

        let via_info = from_information_set(4, &[3, 1]).unwrap();
        assert_eq!(via_info, fs);
        assert_eq!(
            from_information_set(4, &[4]),
            Err(Error::InvalidRanking {
                position: 0,
                index: 4,
            })
        );
        assert_eq!(
            from_information_set(4, &[1, 1]),
            Err(Error::DuplicateIndex { index: 1 })
        );

        let via_mask = from_frozen_mask(&[true, false, true, false]).unwrap();
        assert_eq!(via_mask, fs);
        assert_eq!(
            from_frozen_mask(&[true, false, true]),
            Err(Error::InvalidDimension {
                length: 3,
                dimension: 3,
            })
        );
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn frozen_set_is_frozen_oob_panics() {
        let ord = ReliabilityOrder::from_ranking(&[0, 1]).unwrap();
        let fs = FrozenSet::from_order(&ord, 1).unwrap();
        let _ = fs.is_frozen(2);
    }
}
