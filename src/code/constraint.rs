use super::bits::{validate_bits_slice, word_to_bits_into};
use crate::alloc_util::{alloc_boxed_filled, alloc_vec_filled, try_reserve_vec};
use crate::construction::FrozenSet;
use crate::error::Error;
use crate::precode::{Pac, ParityChecks};
use alloc::boxed::Box;
use alloc::vec::Vec;
use fgf::Elem;
use linear_code::code::Gf1;
use sc_engine::tree::{FrozenSpec, PolarTree, polar_transform_in_place};

pub(crate) mod private {
    pub trait Sealed {}

    #[allow(private_interfaces)]
    pub trait PolarReprAccess: Sealed {
        fn repr(&self) -> &super::CodeRepr;
    }
}

/// Sealed capability shared by [`PolarCode`](super::PolarCode) and
/// [`AffineCode`](super::AffineCode) code presentations.
///
/// Allows [`Encoder`](crate::encode::Encoder),
/// [`SystematicEncoder`](crate::encode::SystematicEncoder), and
/// [`extract_info_bits_into`](crate::encode::extract_info_bits_into) to operate
/// uniformly across linear and affine polar codes without exposing internal
/// code representation details.
#[allow(private_bounds)]
pub trait PolarPresentation: private::Sealed + private::PolarReprAccess {}

/// Transform-input frozen or causal affine parity constraint at one coordinate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Constraint {
    /// Unconstrained information coordinate.
    Free,
    /// Statically frozen to bit `0`.
    FrozenZero,
    /// Statically frozen to bit `1`.
    FrozenOne,
    /// Causal affine parity constraint `u_i = constant ^ xor_{j in dependencies} u_j`.
    ///
    /// Every coordinate in `dependencies` must be strictly less than `i` and
    /// pairwise distinct. An empty `dependencies` vector canonicalizes to a
    /// static constant constraint (`FrozenZero` or `FrozenOne`).
    Causal {
        /// Affine constant (`false` for `0`, `true` for `1`).
        constant: bool,
        /// Strictly causal (`< i`) dependency coordinates in any order.
        dependencies: Vec<usize>,
    },
}

/// Reusable scratch workspace for codeword membership and syndrome evaluation.
///
/// Prepared by [`PolarCode::check_workspace`](super::PolarCode::check_workspace)
/// or [`AffineCode::check_workspace`](super::AffineCode::check_workspace) and
/// reusable across any polar code with matching block length `N` without heap
/// allocations during checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckWorkspace {
    pub(crate) scratch: Vec<u8>,
    pub(crate) aux: Vec<u8>,
}

impl CheckWorkspace {
    pub(crate) fn new_for_len(len: usize) -> Result<Self, Error> {
        let scratch = alloc_vec_filled(len, 0u8)?;
        let aux = alloc_vec_filled(len, 0u8)?;
        Ok(Self { scratch, aux })
    }

    /// Block length `N` for which this workspace is prepared.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.scratch.len()
    }

    /// Returns `true` if this workspace has zero length.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.scratch.is_empty()
    }

    /// Zeros all internal scratch buffers while preserving allocated capacity.
    #[inline]
    pub fn reset(&mut self) {
        self.scratch.fill(0);
        self.aux.fill(0);
    }

    #[inline]
    #[track_caller]
    pub(crate) fn assert_compatible(&self, expected_len: usize, op: &str) {
        assert_eq!(
            self.scratch.len(),
            expected_len,
            "{op}: workspace length {} does not match code length {expected_len}",
            self.scratch.len()
        );
        assert_eq!(
            self.aux.len(),
            expected_len,
            "{op}: workspace auxiliary length {} does not match code length {expected_len}",
            self.aux.len()
        );
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CodeRepr {
    pub(crate) len: usize,
    pub(crate) free_indices: Box<[u32]>,
    pub(crate) check_indices: Box<[u32]>,
    pub(crate) is_frozen: Box<[bool]>,
    pub(crate) is_static: bool,
    pub(crate) has_nonzero_constant: bool,
    pub(crate) first_nonzero_index: Option<usize>,
    pub(crate) check_constants: Box<[u8]>,
    pub(crate) dep_offsets: Box<[usize]>,
    pub(crate) deps: Box<[u32]>,
    pub(crate) pac: Option<Pac>,
    pub(crate) pc_coords: Box<[u32]>,
    pub(crate) tree: PolarTree,
}

impl CodeRepr {
    pub(crate) fn from_frozen_set(frozen: &FrozenSet) -> Result<Self, Error> {
        let len = frozen.length();
        let dim = frozen.dimension();
        if len == 0 || !len.is_power_of_two() {
            return Err(Error::InvalidDimension {
                length: len,
                dimension: dim,
            });
        }
        let _ = u32::try_from(len).map_err(|_| Error::GeometryOverflow {
            count: len,
            factor: 1,
        })?;
        let mask = frozen.frozen_mask();
        if mask.len() != len {
            return Err(Error::InvalidDimension {
                length: len,
                dimension: dim,
            });
        }

        let mut specs = try_reserve_vec::<FrozenSpec<'static>>(len)?;
        let mut free_indices = try_reserve_vec::<u32>(dim)?;
        let mut check_indices = try_reserve_vec::<u32>(len.saturating_sub(dim))?;
        let mut is_frozen = alloc_boxed_filled(len, false)?;

        for (idx, &frozen_bit) in mask.iter().enumerate() {
            let coord = idx as u32;
            if frozen_bit {
                is_frozen[idx] = true;
                check_indices.push(coord);
                specs.push(FrozenSpec::FrozenZero);
            } else {
                free_indices.push(coord);
                specs.push(FrozenSpec::Free);
            }
        }
        if free_indices.len() != dim {
            return Err(Error::InvalidDimension {
                length: len,
                dimension: dim,
            });
        }

        let tree = PolarTree::new(&specs)?;
        Ok(Self {
            len,
            free_indices: free_indices.into_boxed_slice(),
            check_indices: check_indices.into_boxed_slice(),
            is_frozen,
            is_static: true,
            has_nonzero_constant: false,
            first_nonzero_index: None,
            check_constants: Box::from([]),
            dep_offsets: Box::from([]),
            deps: Box::from([]),
            pac: None,
            pc_coords: Box::from([]),
            tree,
        })
    }

    pub(crate) fn from_constraints(len: usize, constraints: &[Constraint]) -> Result<Self, Error> {
        if len == 0 || !len.is_power_of_two() {
            return Err(Error::InvalidDimension {
                length: len,
                dimension: 0,
            });
        }
        if constraints.len() != len {
            return Err(Error::InvalidDimension {
                length: len,
                dimension: constraints.len(),
            });
        }
        let _ = u32::try_from(len).map_err(|_| Error::GeometryOverflow {
            count: len,
            factor: 1,
        })?;

        let (specs, summary) = collect_specs(len, constraints)?;
        let tree = PolarTree::new(&specs)?;

        let mut free_indices = try_reserve_vec::<u32>(summary.free_count)?;
        let mut check_indices = try_reserve_vec::<u32>(summary.check_count)?;
        let mut is_frozen = alloc_boxed_filled(len, false)?;

        let need_constants = summary.has_dynamic_deps || summary.first_nonzero_index.is_some();
        let mut check_constants = if need_constants {
            try_reserve_vec::<u8>(summary.check_count)?
        } else {
            Vec::new()
        };
        let mut dep_offsets = if summary.has_dynamic_deps {
            let mut offsets = try_reserve_vec::<usize>(summary.check_count + 1)?;
            offsets.push(0);
            offsets
        } else {
            Vec::new()
        };
        let mut deps = if summary.has_dynamic_deps {
            try_reserve_vec::<u32>(summary.total_deps)?
        } else {
            Vec::new()
        };

        for (idx, constraint) in constraints.iter().enumerate() {
            let coord = idx as u32;
            match constraint {
                Constraint::Free => {
                    free_indices.push(coord);
                }
                Constraint::FrozenZero => {
                    is_frozen[idx] = true;
                    check_indices.push(coord);
                    if need_constants {
                        check_constants.push(0);
                    }
                    if summary.has_dynamic_deps {
                        dep_offsets.push(deps.len());
                    }
                }
                Constraint::FrozenOne => {
                    is_frozen[idx] = true;
                    check_indices.push(coord);
                    check_constants.push(1);
                    if summary.has_dynamic_deps {
                        dep_offsets.push(deps.len());
                    }
                }
                Constraint::Causal {
                    constant,
                    dependencies,
                } => {
                    is_frozen[idx] = true;
                    check_indices.push(coord);
                    if need_constants {
                        check_constants.push(u8::from(*constant));
                    }
                    if summary.has_dynamic_deps {
                        let start = deps.len();
                        for &dep in dependencies {
                            deps.push(dep as u32);
                        }
                        deps[start..].sort_unstable();
                        dep_offsets.push(deps.len());
                    }
                }
            }
        }

        Ok(Self {
            len,
            free_indices: free_indices.into_boxed_slice(),
            check_indices: check_indices.into_boxed_slice(),
            is_frozen,
            is_static: !tree.has_dynamic(),
            has_nonzero_constant: summary.first_nonzero_index.is_some(),
            first_nonzero_index: summary.first_nonzero_index,
            check_constants: check_constants.into_boxed_slice(),
            dep_offsets: dep_offsets.into_boxed_slice(),
            deps: deps.into_boxed_slice(),
            pac: None,
            pc_coords: Box::from([]),
            tree,
        })
    }

    pub(crate) fn from_pac(
        frozen: &FrozenSet,
        pac: &Pac,
        dependency_limit: usize,
    ) -> Result<Self, Error> {
        let len = frozen.length();
        let dim = frozen.dimension();
        if len == 0 || !len.is_power_of_two() {
            return Err(Error::InvalidDimension {
                length: len,
                dimension: dim,
            });
        }
        let _ = u32::try_from(len).map_err(|_| Error::GeometryOverflow {
            count: len,
            factor: 1,
        })?;
        let mask = frozen.frozen_mask();
        if mask.len() != len {
            return Err(Error::InvalidDimension {
                length: len,
                dimension: dim,
            });
        }

        let constraints = pac.expand_constraints(frozen, dependency_limit)?;
        if constraints.len() != len {
            return Err(Error::InvalidDimension {
                length: len,
                dimension: constraints.len(),
            });
        }

        let (specs, summary) = collect_specs(len, &constraints)?;
        if let Some(index) = summary.first_nonzero_index {
            return Err(Error::NonLinearConstraint { index });
        }

        let tree = PolarTree::new(&specs)?;
        let mut free_indices = try_reserve_vec::<u32>(summary.free_count)?;
        let mut check_indices = try_reserve_vec::<u32>(summary.check_count)?;
        let mut is_frozen = alloc_boxed_filled(len, false)?;

        for (idx, constraint) in constraints.iter().enumerate() {
            let coord = idx as u32;
            match constraint {
                Constraint::Free => {
                    free_indices.push(coord);
                }
                Constraint::FrozenZero | Constraint::Causal { .. } => {
                    is_frozen[idx] = true;
                    check_indices.push(coord);
                }
                Constraint::FrozenOne => unreachable!("rejected nonzero constant above"),
            }
        }
        if is_frozen.as_ref() != mask {
            return Err(Error::InvalidDimension {
                length: len,
                dimension: dim,
            });
        }

        let is_static = !tree.has_dynamic() && pac.degree() == 0;
        Ok(Self {
            len,
            free_indices: free_indices.into_boxed_slice(),
            check_indices: check_indices.into_boxed_slice(),
            is_frozen,
            is_static,
            has_nonzero_constant: false,
            first_nonzero_index: None,
            check_constants: Box::from([]),
            dep_offsets: Box::from([]),
            deps: Box::from([]),
            pac: Some(pac.clone()),
            pc_coords: Box::from([]),
            tree,
        })
    }

    pub(crate) fn from_parity_checks(checks: &ParityChecks) -> Result<Self, Error> {
        let len = checks.length();
        let mut repr = Self::from_constraints(len, checks.constraints())?;
        if let Some(index) = repr.first_nonzero_index {
            return Err(Error::NonLinearConstraint { index });
        }

        let pc = checks.check_coords();
        let mut seen = alloc_vec_filled(len, false)?;
        let mut pc_coords = try_reserve_vec::<u32>(pc.len())?;
        for (position, &coord) in pc.iter().enumerate() {
            let idx = coord as usize;
            if idx >= len {
                return Err(Error::InvalidRanking {
                    position,
                    index: idx,
                });
            }
            if seen[idx] {
                return Err(Error::DuplicateIndex { index: idx });
            }
            if !repr.is_frozen[idx] {
                return Err(Error::InvalidDimension {
                    length: len,
                    dimension: repr.free_indices.len(),
                });
            }
            seen[idx] = true;
            pc_coords.push(coord);
        }
        repr.pc_coords = pc_coords.into_boxed_slice();
        Ok(repr)
    }

    #[inline]
    pub(crate) fn dimension(&self) -> usize {
        self.free_indices.len()
    }

    #[inline]
    pub(crate) fn check_count(&self) -> usize {
        self.check_indices.len()
    }

    #[inline]
    #[track_caller]
    pub(crate) fn is_frozen(&self, index: usize, caller: &str) -> bool {
        assert!(
            index < self.len,
            "{caller}: coordinate {index} out of bounds for length {}",
            self.len
        );
        self.is_frozen[index]
    }

    pub(crate) fn fingerprint(&self) -> u64 {
        const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
        const PRIME: u64 = 0x0100_0000_01b3;

        #[inline]
        fn feed_byte(hash: &mut u64, byte: u8) {
            *hash ^= u64::from(byte);
            *hash = hash.wrapping_mul(PRIME);
        }

        #[inline]
        fn feed_bytes(hash: &mut u64, bytes: &[u8]) {
            for &b in bytes {
                feed_byte(hash, b);
            }
        }

        let mut hash = OFFSET;
        feed_byte(&mut hash, 0x50);
        feed_bytes(&mut hash, &(self.len as u64).to_le_bytes());

        let mut check_idx = 0usize;
        for (i, &is_f) in self.is_frozen.iter().enumerate() {
            if !is_f {
                feed_byte(&mut hash, 0);
                continue;
            }
            debug_assert_eq!(self.check_indices[check_idx] as usize, i);
            if self.pac.is_some() {
                feed_byte(&mut hash, 3);
            } else {
                let constant = if self.check_constants.is_empty() {
                    0
                } else {
                    self.check_constants[check_idx]
                };
                if self.dep_offsets.is_empty() {
                    feed_byte(&mut hash, 1);
                    feed_byte(&mut hash, constant);
                } else {
                    let start = self.dep_offsets[check_idx];
                    let end = self.dep_offsets[check_idx + 1];
                    if start == end {
                        feed_byte(&mut hash, 1);
                        feed_byte(&mut hash, constant);
                    } else {
                        feed_byte(&mut hash, 2);
                        feed_byte(&mut hash, constant);
                        feed_bytes(&mut hash, &((end - start) as u64).to_le_bytes());
                        for &dep in &self.deps[start..end] {
                            feed_bytes(&mut hash, &u64::from(dep).to_le_bytes());
                        }
                    }
                }
            }
            check_idx += 1;
        }

        if let Some(pac) = &self.pac {
            feed_byte(&mut hash, 0x51);
            let taps = pac.taps();
            feed_bytes(&mut hash, &(taps.len() as u64).to_le_bytes());
            feed_bytes(&mut hash, taps);
        }

        hash
    }
}

struct ConstraintSummary {
    free_count: usize,
    check_count: usize,
    total_deps: usize,
    has_dynamic_deps: bool,
    first_nonzero_index: Option<usize>,
}

fn collect_specs<'a>(
    len: usize,
    constraints: &'a [Constraint],
) -> Result<(Vec<FrozenSpec<'a>>, ConstraintSummary), Error> {
    let mut specs = try_reserve_vec::<FrozenSpec<'a>>(len)?;
    let mut summary = ConstraintSummary {
        free_count: 0,
        check_count: 0,
        total_deps: 0,
        has_dynamic_deps: false,
        first_nonzero_index: None,
    };

    for (idx, constraint) in constraints.iter().enumerate() {
        match constraint {
            Constraint::Free => {
                summary.free_count += 1;
                specs.push(FrozenSpec::Free);
            }
            Constraint::FrozenZero => {
                summary.check_count += 1;
                specs.push(FrozenSpec::FrozenZero);
            }
            Constraint::FrozenOne => {
                summary.check_count += 1;
                summary.first_nonzero_index.get_or_insert(idx);
                specs.push(FrozenSpec::FrozenOne);
            }
            Constraint::Causal {
                constant,
                dependencies,
            } => {
                summary.check_count += 1;
                if *constant {
                    summary.first_nonzero_index.get_or_insert(idx);
                }
                if !dependencies.is_empty() {
                    summary.has_dynamic_deps = true;
                    summary.total_deps = summary.total_deps.checked_add(dependencies.len()).ok_or(
                        Error::GeometryOverflow {
                            count: summary.total_deps,
                            factor: dependencies.len(),
                        },
                    )?;
                }
                specs.push(FrozenSpec::Affine {
                    constant: *constant,
                    dependencies: dependencies.as_slice(),
                });
            }
        }
    }

    Ok((specs, summary))
}

#[inline]
fn prepare_transformed_u(repr: &CodeRepr, scratch: &mut [u8], aux: &mut [u8]) -> bool {
    polar_transform_in_place(scratch);
    if let Some(pac) = &repr.pac {
        pac.recover_v_into(scratch, aux);
        true
    } else {
        false
    }
}

#[inline]
fn eval_non_pac_check(repr: &CodeRepr, check_idx: usize, coord: u32, u: &[u8]) -> u8 {
    let constant = if repr.check_constants.is_empty() {
        0
    } else {
        repr.check_constants[check_idx]
    };
    let mut acc = constant ^ u[coord as usize];
    if !repr.dep_offsets.is_empty() {
        let start = repr.dep_offsets[check_idx];
        let end = repr.dep_offsets[check_idx + 1];
        for &dep in &repr.deps[start..end] {
            acc ^= u[dep as usize];
        }
    }
    acc
}

fn check_prepared_scratch(repr: &CodeRepr, ws: &mut CheckWorkspace) -> bool {
    if prepare_transformed_u(repr, &mut ws.scratch, &mut ws.aux) {
        repr.check_indices
            .iter()
            .all(|&coord| ws.aux[coord as usize] == 0)
    } else {
        repr.check_indices
            .iter()
            .enumerate()
            .all(|(k, &coord)| eval_non_pac_check(repr, k, coord, &ws.scratch) == 0)
    }
}

#[track_caller]
pub(crate) fn contains_bits_into(
    repr: &CodeRepr,
    bits: &[u8],
    ws: &mut CheckWorkspace,
    op: &str,
) -> Result<bool, Error> {
    assert_eq!(
        bits.len(),
        repr.len,
        "{op}: bits length {} does not match code length {}",
        bits.len(),
        repr.len
    );
    ws.assert_compatible(repr.len, op);
    validate_bits_slice(bits)?;
    ws.scratch.copy_from_slice(bits);
    Ok(check_prepared_scratch(repr, ws))
}

#[track_caller]
pub(crate) fn contains_word(
    repr: &CodeRepr,
    word: &[Elem<Gf1>],
    ws: &mut CheckWorkspace,
    op: &str,
) -> bool {
    assert_eq!(
        word.len(),
        repr.len,
        "{op}: word length {} does not match code length {}",
        word.len(),
        repr.len
    );
    ws.assert_compatible(repr.len, op);
    word_to_bits_into(word, &mut ws.scratch);
    check_prepared_scratch(repr, ws)
}

#[track_caller]
pub(crate) fn eval_constraints_into(
    repr: &CodeRepr,
    bits: &[u8],
    out_syndrome: &mut [u8],
    ws: &mut CheckWorkspace,
    op: &str,
) -> Result<(), Error> {
    assert_eq!(
        bits.len(),
        repr.len,
        "{op}: bits length {} does not match code length {}",
        bits.len(),
        repr.len
    );
    assert_eq!(
        out_syndrome.len(),
        repr.check_indices.len(),
        "{op}: out_syndrome length {} does not match check count {}",
        out_syndrome.len(),
        repr.check_indices.len()
    );
    ws.assert_compatible(repr.len, op);
    validate_bits_slice(bits)?;
    ws.scratch.copy_from_slice(bits);
    if prepare_transformed_u(repr, &mut ws.scratch, &mut ws.aux) {
        for (dst, &coord) in out_syndrome.iter_mut().zip(repr.check_indices.iter()) {
            *dst = ws.aux[coord as usize];
        }
    } else {
        for (k, (dst, &coord)) in out_syndrome
            .iter_mut()
            .zip(repr.check_indices.iter())
            .enumerate()
        {
            *dst = eval_non_pac_check(repr, k, coord, &ws.scratch);
        }
    }
    Ok(())
}

#[track_caller]
pub(crate) fn eval_word_syndrome_into(
    repr: &CodeRepr,
    word: &[Elem<Gf1>],
    out: &mut [Elem<Gf1>],
    ws: &mut CheckWorkspace,
    op: &str,
) {
    assert_eq!(
        word.len(),
        repr.len,
        "{op}: word length {} does not match code length {}",
        word.len(),
        repr.len
    );
    assert_eq!(
        out.len(),
        repr.check_indices.len(),
        "{op}: output length {} does not match check count {}",
        out.len(),
        repr.check_indices.len()
    );
    ws.assert_compatible(repr.len, op);
    word_to_bits_into(word, &mut ws.scratch);
    if prepare_transformed_u(repr, &mut ws.scratch, &mut ws.aux) {
        for (dst, &coord) in out.iter_mut().zip(repr.check_indices.iter()) {
            *dst = if ws.aux[coord as usize] == 0 {
                Elem::<Gf1>::ZERO
            } else {
                Elem::<Gf1>::ONE
            };
        }
    } else {
        for (k, (dst, &coord)) in out.iter_mut().zip(repr.check_indices.iter()).enumerate() {
            let bit = eval_non_pac_check(repr, k, coord, &ws.scratch);
            *dst = if bit == 0 {
                Elem::<Gf1>::ZERO
            } else {
                Elem::<Gf1>::ONE
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn repr_validation_and_empty_causal_canonicalization() {
        assert_eq!(
            CodeRepr::from_constraints(0, &[]).unwrap_err(),
            Error::InvalidDimension {
                length: 0,
                dimension: 0
            }
        );
        assert_eq!(
            CodeRepr::from_constraints(3, &[const { Constraint::Free }; 3]).unwrap_err(),
            Error::InvalidDimension {
                length: 3,
                dimension: 0
            }
        );
        assert_eq!(
            CodeRepr::from_constraints(4, &[const { Constraint::Free }; 2]).unwrap_err(),
            Error::InvalidDimension {
                length: 4,
                dimension: 2
            }
        );
        assert_eq!(
            CodeRepr::from_constraints(
                2,
                &[
                    Constraint::Free,
                    Constraint::Causal {
                        constant: false,
                        dependencies: vec![1],
                    },
                ],
            )
            .unwrap_err(),
            Error::Engine(sc_engine::Error::NonCausalDependency {
                target: 1,
                dependency: 1
            })
        );
        assert_eq!(
            CodeRepr::from_constraints(
                2,
                &[
                    Constraint::Free,
                    Constraint::Causal {
                        constant: false,
                        dependencies: vec![0, 0],
                    },
                ],
            )
            .unwrap_err(),
            Error::Engine(sc_engine::Error::DuplicateDependency {
                target: 1,
                dependency: 0
            })
        );

        let repr_causal_empty = CodeRepr::from_constraints(
            2,
            &[
                Constraint::Causal {
                    constant: false,
                    dependencies: Vec::new(),
                },
                Constraint::Free,
            ],
        )
        .unwrap();
        let repr_static =
            CodeRepr::from_constraints(2, &[Constraint::FrozenZero, Constraint::Free]).unwrap();
        assert!(repr_causal_empty.is_static);
        assert_eq!(repr_causal_empty, repr_static);
        assert_eq!(repr_causal_empty.fingerprint(), repr_static.fingerprint());
    }

    #[test]
    fn check_workspace_lifecycle_and_fingerprint_sensitivity() {
        let mut ws = CheckWorkspace::new_for_len(4).unwrap();
        assert_eq!(ws.len(), 4);
        assert!(!ws.is_empty());
        ws.scratch.fill(1);
        ws.aux.fill(1);
        ws.reset();
        assert_eq!(ws.scratch, [0, 0, 0, 0]);
        assert_eq!(ws.aux, [0, 0, 0, 0]);

        let a = CodeRepr::from_constraints(
            4,
            &[
                Constraint::FrozenZero,
                Constraint::Free,
                Constraint::Free,
                Constraint::Causal {
                    constant: false,
                    dependencies: vec![2, 1],
                },
            ],
        )
        .unwrap();
        let b = CodeRepr::from_constraints(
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
        assert_eq!(a, b);
        assert_eq!(a.fingerprint(), b.fingerprint());

        let c = CodeRepr::from_constraints(
            4,
            &[
                Constraint::FrozenOne,
                Constraint::Free,
                Constraint::Free,
                Constraint::Causal {
                    constant: false,
                    dependencies: vec![1, 2],
                },
            ],
        )
        .unwrap();
        assert_ne!(a.fingerprint(), c.fingerprint());
    }
}
