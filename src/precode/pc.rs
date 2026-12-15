//! Cyclic 5-bit parity-check (PC-Polar) and arbitrary causal parity-check constraint sets.

use crate::alloc_util::{alloc_vec_filled, try_reserve_vec};
use crate::code::Constraint;
use crate::error::Error;
use alloc::boxed::Box;
use alloc::vec::Vec;

/// Polar parity-check precoder represented as transform-input [`Constraint`] entries.
///
/// Covers 5G NR 5-bit cyclic PC-Polar codes ([`ParityChecks::new_cyclic_5`]) as
/// well as arbitrary validated causal parity-check subcodes
/// ([`ParityChecks::from_constraints`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParityChecks {
    length: usize,
    check_coords: Box<[u32]>,
    constraints: Box<[Constraint]>,
}

impl ParityChecks {
    /// Builds a 5G NR 5-bit cyclic parity-check constraint schedule of mother
    /// length `length` (TS 38.212 §5.3.1.2).
    ///
    /// Rotates a 5-bit shift register before every transform coordinate `0..length`,
    /// XORing information bits into the register without feeding parity-check bits
    /// back. Equivalently, each parity-check coordinate `i` in `pc_coords` takes
    /// the XOR of all `j` in `info_coords` satisfying `j < i` and `j % 5 == i % 5`.
    /// Coordinates in neither `info_coords` nor `pc_coords`, as well as parity-check
    /// coordinates with no matching preceding information bit, become
    /// [`Constraint::FrozenZero`].
    ///
    /// # Errors
    ///
    /// - Returns [`Error::InvalidDimension`] if `length == 0` or `!length.is_power_of_two()`.
    /// - Returns [`Error::GeometryOverflow`] if `length` exceeds `u32::MAX`.
    /// - Returns [`Error::InvalidRanking`] if any entry in `info_coords` or
    ///   `pc_coords` is `>= length`.
    /// - Returns [`Error::DuplicateIndex`] if any coordinate repeats within or
    ///   between `info_coords` and `pc_coords`.
    /// - Returns [`Error::ReserveFailed`] if heap allocation fails.
    pub fn new_cyclic_5(
        length: usize,
        info_coords: &[usize],
        pc_coords: &[usize],
    ) -> Result<Self, Error> {
        if length == 0 || !length.is_power_of_two() {
            return Err(Error::InvalidDimension {
                length,
                dimension: info_coords.len(),
            });
        }
        u32::try_from(length).map_err(|_| Error::GeometryOverflow {
            count: length,
            factor: 1,
        })?;

        let mut roles = alloc_vec_filled::<u8>(length, 0)?;
        let mut bucket_counts = [0usize; 5];

        for (position, &index) in info_coords.iter().enumerate() {
            if index >= length {
                return Err(Error::InvalidRanking { position, index });
            }
            if roles[index] != 0 {
                return Err(Error::DuplicateIndex { index });
            }
            roles[index] = 1;
            bucket_counts[index % 5] += 1;
        }

        for (position, &index) in pc_coords.iter().enumerate() {
            if index >= length {
                return Err(Error::InvalidRanking { position, index });
            }
            if roles[index] != 0 {
                return Err(Error::DuplicateIndex { index });
            }
            roles[index] = 2;
        }

        let mut buckets = [
            try_reserve_vec::<usize>(bucket_counts[0])?,
            try_reserve_vec::<usize>(bucket_counts[1])?,
            try_reserve_vec::<usize>(bucket_counts[2])?,
            try_reserve_vec::<usize>(bucket_counts[3])?,
            try_reserve_vec::<usize>(bucket_counts[4])?,
        ];

        let mut constraints = try_reserve_vec::<Constraint>(length)?;
        let mut check_coords = try_reserve_vec::<u32>(pc_coords.len())?;

        for (idx, &role) in roles.iter().enumerate() {
            let lane = idx % 5;
            match role {
                0 => constraints.push(Constraint::FrozenZero),
                1 => {
                    buckets[lane].push(idx);
                    constraints.push(Constraint::Free);
                }
                2 => {
                    let prior = &buckets[lane];
                    if prior.is_empty() {
                        constraints.push(Constraint::FrozenZero);
                    } else {
                        let mut deps = try_reserve_vec::<usize>(prior.len())?;
                        deps.extend_from_slice(prior);
                        constraints.push(Constraint::Causal {
                            constant: false,
                            dependencies: deps,
                        });
                        #[allow(clippy::cast_possible_truncation)]
                        check_coords.push(idx as u32);
                    }
                }
                _ => unreachable!("role tag is strictly 0, 1, or 2"),
            }
        }

        Ok(Self {
            length,
            check_coords: check_coords.into_boxed_slice(),
            constraints: constraints.into_boxed_slice(),
        })
    }

    /// Validates an explicit length-`length` slice of causal constraints and
    /// collects its dynamic parity-check coordinates.
    ///
    /// Dependencies inside each [`Constraint::Causal`] entry are sorted in
    /// strictly ascending order; [`Constraint::Causal`] entries with an empty
    /// dependency list canonicalize to [`Constraint::FrozenZero`] or
    /// [`Constraint::FrozenOne`] and are omitted from [`ParityChecks::check_coords`].
    ///
    /// # Errors
    ///
    /// - Returns [`Error::InvalidDimension`] if `length == 0`, `!length.is_power_of_two()`,
    ///   or `constraints.len() != length`.
    /// - Returns [`Error::GeometryOverflow`] if `length` exceeds `u32::MAX`.
    /// - Returns [`Error::Engine`] with [`sc_engine::Error::NonCausalDependency`] if
    ///   any dependency coordinate is `>= target`.
    /// - Returns [`Error::Engine`] with [`sc_engine::Error::DuplicateDependency`] if
    ///   any causal constraint repeats a dependency coordinate.
    /// - Returns [`Error::ReserveFailed`] if heap allocation fails.
    pub fn from_constraints(length: usize, constraints: &[Constraint]) -> Result<Self, Error> {
        if length == 0 || !length.is_power_of_two() || constraints.len() != length {
            return Err(Error::InvalidDimension {
                length,
                dimension: constraints.len(),
            });
        }
        u32::try_from(length).map_err(|_| Error::GeometryOverflow {
            count: length,
            factor: 1,
        })?;

        let mut canonical = try_reserve_vec::<Constraint>(length)?;
        let mut check_coords = Vec::<u32>::new();
        let mut sorted_scratch = Vec::<usize>::new();

        for (target, entry) in constraints.iter().enumerate() {
            match entry {
                Constraint::Free => canonical.push(Constraint::Free),
                Constraint::FrozenZero => canonical.push(Constraint::FrozenZero),
                Constraint::FrozenOne => canonical.push(Constraint::FrozenOne),
                Constraint::Causal {
                    constant,
                    dependencies,
                } => {
                    for &dependency in dependencies {
                        if dependency >= target {
                            return Err(Error::Engine(sc_engine::Error::NonCausalDependency {
                                target,
                                dependency,
                            }));
                        }
                    }
                    if dependencies.is_empty() {
                        canonical.push(if *constant {
                            Constraint::FrozenOne
                        } else {
                            Constraint::FrozenZero
                        });
                        continue;
                    }
                    sorted_scratch.clear();
                    sorted_scratch
                        .try_reserve(dependencies.len())
                        .map_err(|_| Error::ReserveFailed {
                            bytes: core::mem::size_of_val(dependencies),
                        })?;
                    sorted_scratch.extend_from_slice(dependencies);
                    sorted_scratch.sort_unstable();
                    for pair in sorted_scratch.windows(2) {
                        if pair[0] == pair[1] {
                            return Err(Error::Engine(sc_engine::Error::DuplicateDependency {
                                target,
                                dependency: pair[0],
                            }));
                        }
                    }

                    let mut deps = try_reserve_vec::<usize>(sorted_scratch.len())?;
                    deps.extend_from_slice(&sorted_scratch);
                    canonical.push(Constraint::Causal {
                        constant: *constant,
                        dependencies: deps,
                    });
                    check_coords
                        .try_reserve(1)
                        .map_err(|_| Error::ReserveFailed {
                            bytes: core::mem::size_of::<u32>(),
                        })?;
                    #[allow(clippy::cast_possible_truncation)]
                    check_coords.push(target as u32);
                }
            }
        }

        Ok(Self {
            length,
            check_coords: check_coords.into_boxed_slice(),
            constraints: canonical.into_boxed_slice(),
        })
    }

    /// Returns the mother polar block length `N`.
    #[inline]
    #[must_use]
    pub fn length(&self) -> usize {
        self.length
    }

    /// Returns the strictly ascending transform coordinates carrying active
    /// dynamic [`Constraint::Causal`] parity checks.
    #[inline]
    #[must_use]
    pub fn check_coords(&self) -> &[u32] {
        &self.check_coords
    }

    /// Returns the full length-`length()` slice of transform-input constraints.
    #[inline]
    #[must_use]
    pub fn constraints(&self) -> &[Constraint] {
        &self.constraints
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn cyclic_5_no_feedback_trace_at_1_6_11() {
        // Information bit at 1, parity checks at 6 and 11 (all congruent mod 5).
        // Because PC coordinates do NOT feed back into the 5-bit register,
        // coordinate 11 sees only [1] (not [1, 6] and not cancelled to 0).
        let pc = ParityChecks::new_cyclic_5(16, &[1], &[6, 11]).unwrap();
        assert_eq!(pc.length(), 16);
        assert_eq!(pc.check_coords(), &[6, 11]);
        assert_eq!(pc.constraints()[1], Constraint::Free);
        assert_eq!(
            pc.constraints()[6],
            Constraint::Causal {
                constant: false,
                dependencies: vec![1],
            }
        );
        assert_eq!(
            pc.constraints()[11],
            Constraint::Causal {
                constant: false,
                dependencies: vec![1],
            }
        );
        assert_eq!(pc.constraints()[0], Constraint::FrozenZero);
        assert_eq!(pc.constraints()[15], Constraint::FrozenZero);

        // Two info bits at 1 and 6, PC bit at 11 -> u_11 = u_1 ^ u_6.
        // Also test unsorted input coordinates and PC coordinate with empty deps.
        let pc2 = ParityChecks::new_cyclic_5(16, &[6, 1, 7], &[11, 2]).unwrap();
        assert_eq!(pc2.check_coords(), &[11]);
        assert_eq!(pc2.constraints()[2], Constraint::FrozenZero);
        assert_eq!(
            pc2.constraints()[11],
            Constraint::Causal {
                constant: false,
                dependencies: vec![1, 6],
            }
        );

        // Round-trip through from_constraints yields the exact same ParityChecks.
        let rebuilt = ParityChecks::from_constraints(16, pc2.constraints()).unwrap();
        assert_eq!(rebuilt, pc2);
    }

    #[test]
    fn cyclic_5_matches_explicit_5bit_register_simulation() {
        let length = 32usize;
        let info = [3usize, 7, 8, 12, 13, 18, 22, 27];
        let pcs = [2usize, 17, 23, 28, 31];
        let pc = ParityChecks::new_cyclic_5(length, &info, &pcs).unwrap();

        // Simulate TS 38.212 §5.3.1.2 shift register directly on an arbitrary info vector.
        let info_vals = [1u8, 0, 1, 1, 0, 1, 1, 1];
        let mut u = vec![0u8; length];
        for (&coord, &val) in info.iter().zip(&info_vals) {
            u[coord] = val;
        }
        let mut y = [0u8; 5];
        for (n, slot) in u.iter_mut().enumerate() {
            let yt = y[0];
            y[0] = y[1];
            y[1] = y[2];
            y[2] = y[3];
            y[3] = y[4];
            y[4] = yt;
            if info.contains(&n) {
                y[0] ^= *slot;
            } else if pcs.contains(&n) {
                *slot = y[0];
            } else {
                *slot = 0;
            }
        }

        for (i, c) in pc.constraints().iter().enumerate() {
            match c {
                Constraint::Free => assert!(info.contains(&i)),
                Constraint::FrozenZero => assert_eq!(u[i], 0),
                Constraint::FrozenOne => panic!("unexpected FrozenOne in cyclic_5"),
                Constraint::Causal {
                    constant,
                    dependencies,
                } => {
                    let mut rhs = u8::from(*constant);
                    for &d in dependencies {
                        rhs ^= u[d];
                    }
                    assert_eq!(u[i], rhs, "PC mismatch at coordinate {i}");
                }
            }
        }
    }

    #[test]
    fn cyclic_5_and_from_constraints_errors() {
        assert_eq!(
            ParityChecks::new_cyclic_5(0, &[], &[]),
            Err(Error::InvalidDimension {
                length: 0,
                dimension: 0
            })
        );
        assert_eq!(
            ParityChecks::new_cyclic_5(6, &[1], &[]),
            Err(Error::InvalidDimension {
                length: 6,
                dimension: 1
            })
        );
        assert_eq!(
            ParityChecks::new_cyclic_5(8, &[8], &[]),
            Err(Error::InvalidRanking {
                position: 0,
                index: 8
            })
        );
        assert_eq!(
            ParityChecks::new_cyclic_5(8, &[1], &[10]),
            Err(Error::InvalidRanking {
                position: 0,
                index: 10
            })
        );
        assert_eq!(
            ParityChecks::new_cyclic_5(8, &[2, 2], &[]),
            Err(Error::DuplicateIndex { index: 2 })
        );
        assert_eq!(
            ParityChecks::new_cyclic_5(8, &[2], &[2]),
            Err(Error::DuplicateIndex { index: 2 })
        );
        assert_eq!(
            ParityChecks::new_cyclic_5(8, &[2], &[5, 5]),
            Err(Error::DuplicateIndex { index: 5 })
        );

        assert_eq!(
            ParityChecks::from_constraints(4, &[const { Constraint::Free }; 3]),
            Err(Error::InvalidDimension {
                length: 4,
                dimension: 3
            })
        );
        assert_eq!(
            ParityChecks::from_constraints(
                4,
                &[
                    Constraint::Free,
                    Constraint::Causal {
                        constant: false,
                        dependencies: vec![2],
                    },
                    Constraint::Free,
                    Constraint::Free,
                ]
            ),
            Err(Error::Engine(sc_engine::Error::NonCausalDependency {
                target: 1,
                dependency: 2,
            }))
        );
        assert_eq!(
            ParityChecks::from_constraints(
                4,
                &[
                    Constraint::Free,
                    Constraint::Free,
                    Constraint::Causal {
                        constant: false,
                        dependencies: vec![1, 0, 1],
                    },
                    Constraint::Free,
                ]
            ),
            Err(Error::Engine(sc_engine::Error::DuplicateDependency {
                target: 2,
                dependency: 1,
            }))
        );

        // Unsorted valid dependencies sort canonically and empty Causal canonicalizes.
        let pc = ParityChecks::from_constraints(
            4,
            &[
                Constraint::Free,
                Constraint::Causal {
                    constant: true,
                    dependencies: vec![],
                },
                Constraint::Free,
                Constraint::Causal {
                    constant: false,
                    dependencies: vec![2, 0],
                },
            ],
        )
        .unwrap();
        assert_eq!(pc.check_coords(), &[3]);
        assert_eq!(pc.constraints()[1], Constraint::FrozenOne);
        assert_eq!(
            pc.constraints()[3],
            Constraint::Causal {
                constant: false,
                dependencies: vec![0, 2],
            }
        );
    }
}
