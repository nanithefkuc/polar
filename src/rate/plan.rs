use crate::alloc_util::alloc_vec_filled;
use crate::code::{AffineCode, PolarCode};
use crate::encode::Encoder;
use crate::error::Error;
use linear_code::code::{Code, Dimension};
use ratematch::RateMatchError;
use ratematch::schedule::{BoundSchedule, Schedule, Shortening};

/// Maximum total observations accumulated per mother coordinate across HARQ rounds.
pub const MAX_EVIDENCE_OBS: u32 = 1 << 20;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
const fn fnv1a_byte(h: u64, b: u8) -> u64 {
    (h ^ (b as u64)).wrapping_mul(FNV_PRIME)
}

fn fnv1a_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h = fnv1a_byte(h, b);
    }
    h
}

fn static_mask_fingerprint(is_frozen: &[bool]) -> u64 {
    let mut h = fnv1a_byte(FNV_OFFSET_BASIS, 0x50);
    h = fnv1a_bytes(h, &(is_frozen.len() as u64).to_le_bytes());
    for &frozen in is_frozen {
        h = fnv1a_byte(h, u8::from(frozen));
        if frozen {
            h = fnv1a_byte(h, 0);
        }
    }
    h
}

fn unshortened_fingerprint(len: usize) -> u64 {
    let mut h = fnv1a_byte(FNV_OFFSET_BASIS, 0x50);
    h = fnv1a_bytes(h, &(len as u64).to_le_bytes());
    for _ in 0..len {
        h = fnv1a_byte(h, 0);
    }
    h
}

/// Verified pairing of a transmitted [`Schedule`], a compatible mother-domain
/// [`Shortening`] annotation, and shortening-validity certification against a
/// polar code presentation.
///
/// Constructing a [`RatePlan`] proves both `S ∩ im(π) = ∅` (via
/// [`Shortening::bind`]) and that every codeword produced by the bound polar
/// or affine code satisfies `x[s] == 0` at every shortened mother coordinate
/// `s ∈ S`.
#[derive(Debug, PartialEq, Eq)]
pub struct RatePlan {
    schedule: Schedule,
    shortening: Shortening,
    code_fingerprint: u64,
    is_injective: bool,
}

fn schedule_is_injective(schedule: &Schedule) -> bool {
    let n = schedule.code_len();
    schedule.tx_len() <= n && (0..n).all(|i| schedule.multiplicity(i) <= 1)
}

impl RatePlan {
    /// Binds `schedule` and `shortening` and certifies that `code` guarantees
    /// zero symbols at every shortened coordinate for all messages.
    ///
    /// For static homogeneous [`PolarCode`] instances, certification verifies
    /// the Boolean-lattice upward closure `↑S ⊆ F` in `O(N log N)` time. For
    /// dynamic causal presentations, certification verifies every message basis
    /// codeword over `S` without materializing a generator matrix.
    ///
    /// # Errors
    ///
    /// - [`Error::RateMatch`] if `shortening.code_len() != schedule.code_len()`,
    ///   `schedule.code_len() != code.length()`, or a shortened coordinate is
    ///   transmitted.
    /// - [`Error::IncompatibleShortening`] if any shortened coordinate can be
    ///   nonzero for some message.
    /// - [`Error::ReserveFailed`] if temporary certification buffer reservation
    ///   fails.
    pub fn new(
        code: &PolarCode,
        schedule: Schedule,
        shortening: Shortening,
    ) -> Result<Self, Error> {
        let n = Code::length(code);
        validate_schedule_and_shortening(n, &schedule, &shortening)?;
        if !shortening.is_empty() {
            if code.is_static() {
                certify_static_upward_closure(n, &shortening, code.frozen_mask())?;
            } else {
                let encoder = Encoder::new(code);
                let mut ws = encoder.workspace()?;
                certify_shortening_via_encoder(
                    n,
                    Dimension::dimension(code),
                    false,
                    false,
                    code.frozen_mask(),
                    code.free_indices(),
                    &shortening,
                    |msg, cw| encoder.encode_bits_into(msg, cw, &mut ws),
                )?;
            }
        }
        let is_injective = schedule_is_injective(&schedule);
        Ok(Self {
            schedule,
            shortening,
            code_fingerprint: code.fingerprint(),
            is_injective,
        })
    }

    /// Binds `schedule` and `shortening` and certifies that the affine coset
    /// code `code` guarantees zero symbols at every shortened coordinate for
    /// all messages (including its all-zero-message constant offset).
    ///
    /// # Errors
    ///
    /// - [`Error::RateMatch`] if `shortening.code_len() != schedule.code_len()`,
    ///   `schedule.code_len() != code.length()`, or a shortened coordinate is
    ///   transmitted.
    /// - [`Error::IncompatibleShortening`] if the affine offset or any message
    ///   basis coordinate witnesses a nonzero symbol on `S`.
    /// - [`Error::ReserveFailed`] if temporary certification buffer reservation
    ///   fails.
    pub fn new_affine(
        code: &AffineCode,
        schedule: Schedule,
        shortening: Shortening,
    ) -> Result<Self, Error> {
        let n = code.length();
        validate_schedule_and_shortening(n, &schedule, &shortening)?;
        if !shortening.is_empty() {
            let encoder = Encoder::new(code);
            let mut ws = encoder.workspace()?;
            certify_shortening_via_encoder(
                n,
                code.dimension(),
                code.is_static(),
                true,
                code.frozen_mask(),
                code.free_indices(),
                &shortening,
                |msg, cw| encoder.encode_bits_into(msg, cw, &mut ws),
            )?;
        }
        let is_injective = schedule_is_injective(&schedule);
        Ok(Self {
            schedule,
            shortening,
            code_fingerprint: code.fingerprint(),
            is_injective,
        })
    }

    /// Constructs a [`RatePlan`] with an empty shortening set for `schedule`.
    ///
    /// An empty shortening set imposes no zero-filler requirement and is always
    /// valid for any power-of-two mother length `N >= 1`.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidDimension`] if `schedule.code_len()` is zero or not a
    ///   power of two.
    /// - [`Error::RateMatch`] if constructing the empty [`Shortening`] fails.
    pub fn unshortened(schedule: Schedule) -> Result<Self, Error> {
        let n = schedule.code_len();
        if n == 0 || !n.is_power_of_two() {
            return Err(Error::InvalidDimension {
                length: n,
                dimension: 0,
            });
        }
        let shortening = Shortening::new(n, &[])?;
        let is_injective = schedule_is_injective(&schedule);
        Ok(Self {
            schedule,
            shortening,
            code_fingerprint: unshortened_fingerprint(n),
            is_injective,
        })
    }

    /// Constructs a [`RatePlan`] from a static zero-frozen mask `is_frozen`,
    /// certifying Boolean-lattice upward closure `↑S ⊆ F` in `O(N log N)` time.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidDimension`] if `is_frozen.len()` is zero or not a
    ///   power of two.
    /// - [`Error::RateMatch`] if `shortening.code_len() != schedule.code_len()`,
    ///   `schedule.code_len() != is_frozen.len()`, or a shortened coordinate is
    ///   transmitted.
    /// - [`Error::IncompatibleShortening`] naming the smallest free coordinate
    ///   `i ∈ ↑S \ F` witnessing nonzero shortening.
    /// - [`Error::ReserveFailed`] if temporary certification buffer reservation
    ///   fails.
    pub fn from_static_mask(
        is_frozen: &[bool],
        schedule: Schedule,
        shortening: Shortening,
    ) -> Result<Self, Error> {
        let n = is_frozen.len();
        if n == 0 || !n.is_power_of_two() {
            return Err(Error::InvalidDimension {
                length: n,
                dimension: 0,
            });
        }
        validate_schedule_and_shortening(n, &schedule, &shortening)?;
        certify_static_upward_closure(n, &shortening, is_frozen)?;
        let is_injective = schedule_is_injective(&schedule);
        Ok(Self {
            schedule,
            shortening,
            code_fingerprint: static_mask_fingerprint(is_frozen),
            is_injective,
        })
    }

    /// Borrows the transmitted coordinate [`Schedule`].
    #[inline]
    #[must_use]
    pub const fn schedule(&self) -> &Schedule {
        &self.schedule
    }

    /// Borrows the mother-domain [`Shortening`] annotation.
    #[inline]
    #[must_use]
    pub const fn shortening(&self) -> &Shortening {
        &self.shortening
    }

    /// Returns a [`BoundSchedule`] pairing [`Self::schedule`] and [`Self::shortening`].
    #[inline]
    #[must_use]
    pub fn bound(&self) -> BoundSchedule<'_> {
        self.shortening
            .bind(&self.schedule)
            .expect("RatePlan invariant: schedule and shortening are compatible and disjoint")
    }

    /// Mother-codeword domain length `N`.
    #[inline]
    #[must_use]
    pub fn code_len(&self) -> usize {
        self.schedule.code_len()
    }

    /// Transmitted block length `E`.
    #[inline]
    #[must_use]
    pub fn tx_len(&self) -> usize {
        self.schedule.tx_len()
    }

    /// Number of punctured mother coordinates (omitted from transmission and not shortened).
    #[inline]
    #[must_use]
    pub fn punctured_count(&self) -> usize {
        self.schedule.omitted_count() - self.shortening.count()
    }

    /// Number of shortened mother coordinates.
    #[inline]
    #[must_use]
    pub fn shortened_count(&self) -> usize {
        self.shortening.count()
    }

    /// Deterministic 64-bit fingerprint of the certified mother code constraints.
    #[inline]
    #[must_use]
    pub const fn code_fingerprint(&self) -> u64 {
        self.code_fingerprint
    }

    /// Returns `true` when every mother coordinate has fibre length at most `1`.
    #[inline]
    pub(crate) const fn is_injective(&self) -> bool {
        self.is_injective
    }
}

fn validate_schedule_and_shortening(
    code_len: usize,
    schedule: &Schedule,
    shortening: &Shortening,
) -> Result<(), Error> {
    let _ = shortening.bind(schedule)?;
    if schedule.code_len() != code_len {
        return Err(Error::RateMatch(RateMatchError::LengthMismatch {
            expected: code_len,
            got: schedule.code_len(),
        }));
    }
    Ok(())
}

/// Certifies `↑S ⊆ F` for natural-order `x = u G_N` (`x_s = xor_{i >=_bit s} u_i`).
fn certify_static_upward_closure(
    n: usize,
    shortening: &Shortening,
    is_frozen: &[bool],
) -> Result<(), Error> {
    debug_assert!(n != 0 && n.is_power_of_two());
    debug_assert_eq!(is_frozen.len(), n);
    if shortening.is_empty() {
        return Ok(());
    }
    let mut reach = alloc_vec_filled(n, false)?;
    for &s in shortening.indices() {
        reach[s as usize] = true;
    }
    let stages = n.trailing_zeros();
    for b in 0..stages {
        let bit = 1usize << b;
        for block in reach.chunks_exact_mut(bit << 1) {
            let (lo, hi) = block.split_at_mut(bit);
            for (dst, &src) in hi.iter_mut().zip(lo.iter()) {
                *dst |= src;
            }
        }
    }
    for (i, (&frozen, &in_up_s)) in is_frozen.iter().zip(reach.iter()).enumerate() {
        if in_up_s && !frozen {
            return Err(Error::IncompatibleShortening { coordinate: i });
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn certify_shortening_via_encoder<F>(
    n: usize,
    k: usize,
    is_static: bool,
    check_zero_offset: bool,
    frozen_mask: &[bool],
    free_indices: &[u32],
    shortening: &Shortening,
    mut encode_msg: F,
) -> Result<(), Error>
where
    F: FnMut(&[u8], &mut [u8]) -> Result<(), Error>,
{
    if shortening.is_empty() {
        return Ok(());
    }
    if is_static && !check_zero_offset {
        return certify_static_upward_closure(n, shortening, frozen_mask);
    }

    let mut msg = alloc_vec_filled(k, 0u8)?;
    let mut cw = alloc_vec_filled(n, 0u8)?;

    if check_zero_offset {
        encode_msg(&msg, &mut cw)?;
        for &s in shortening.indices() {
            let coord = s as usize;
            if cw[coord] != 0 {
                return Err(Error::IncompatibleShortening { coordinate: coord });
            }
        }
        if is_static {
            return certify_static_upward_closure(n, shortening, frozen_mask);
        }
    }

    for j in 0..k {
        msg[j] = 1;
        encode_msg(&msg, &mut cw)?;
        msg[j] = 0;
        for &s in shortening.indices() {
            if cw[s as usize] != 0 {
                return Err(Error::IncompatibleShortening {
                    coordinate: free_indices[j] as usize,
                });
            }
        }
    }
    Ok(())
}

/// Propagates punctured mother-output coordinates through natural-order BEC
/// polarization (`p^- = p_L | p_R`, `p^+ = p_L & p_R`) to identify incapable
/// synthetic input channels under unconstrained-future SC decoding.
#[cfg(test)]
pub(crate) fn incapable_punctured_channels(
    len: usize,
    punctured: &[usize],
) -> Result<alloc::vec::Vec<bool>, Error> {
    if len == 0 || !len.is_power_of_two() {
        return Err(Error::InvalidDimension {
            length: len,
            dimension: 0,
        });
    }
    let mut erased = alloc_vec_filled(len, false)?;
    for (position, &coord) in punctured.iter().enumerate() {
        if coord >= len {
            return match u32::try_from(coord) {
                Ok(index) => Err(Error::RateMatch(RateMatchError::IndexOutOfRange {
                    position,
                    index,
                    bound: len,
                })),
                Err(_) => Err(Error::GeometryOverflow {
                    count: coord,
                    factor: 1,
                }),
            };
        }
        erased[coord] = true;
    }

    let mut half = len >> 1;
    while half > 0 {
        for block in erased.chunks_exact_mut(half << 1) {
            let (left, right) = block.split_at_mut(half);
            for (l, r) in left.iter_mut().zip(right.iter_mut()) {
                let a = *l;
                let b = *r;
                *l = a | b;
                *r = a & b;
            }
        }
        half >>= 1;
    }
    Ok(erased)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratematch::interleave;
    use ratematch::schedule::Coordinate;
    use sc_engine::tree::polar_transform_in_place;

    #[test]
    fn rate_plan_static_shortening_and_nr_upward_closure() {
        assert_eq!(MAX_EVIDENCE_OBS, 1 << 20);

        // N = 4: G_4 col 2 has 1s at rows {2, 3}. Shortening {2} requires {2, 3} frozen.
        let sched = Schedule::keep(4, &[0, 1, 3]).unwrap();
        let sh = Shortening::new(4, &[2]).unwrap();
        let valid_mask = [false, false, true, true];
        let plan = RatePlan::from_static_mask(&valid_mask, sched, sh).unwrap();
        assert_eq!(plan.code_len(), 4);
        assert_eq!(plan.tx_len(), 3);
        assert_eq!(plan.shortened_count(), 1);
        assert_eq!(plan.punctured_count(), 0);
        assert_eq!(plan.bound().classify(2), Coordinate::Shortened);
        assert_ne!(plan.code_fingerprint(), 0);

        // Leaving coordinate 3 free makes x_2 = u_2 ^ u_3 depend on free u_3.
        let sched_bad = Schedule::keep(4, &[0, 1, 3]).unwrap();
        let sh_bad = Shortening::new(4, &[2]).unwrap();
        let bad_mask = [false, false, true, false];
        assert_eq!(
            RatePlan::from_static_mask(&bad_mask, sched_bad, sh_bad),
            Err(Error::IncompatibleShortening { coordinate: 3 })
        );

        // Shortening coordinate 0 requires all of {0, 1, 2, 3} frozen; smallest free wins.
        let sched_zero = Schedule::keep(4, &[1, 2, 3]).unwrap();
        let sh_zero = Shortening::new(4, &[0]).unwrap();
        assert_eq!(
            RatePlan::from_static_mask(&[true, false, true, false], sched_zero, sh_zero),
            Err(Error::IncompatibleShortening { coordinate: 1 })
        );

        // NR N = 16, E = 9 subblock suffix shortening: [7, 10, 11, 12, 13, 14, 15] is upward closed.
        let blocks = interleave::subblocks(16, &[0, 1, 2, 4, 3, 5, 6, 7]).unwrap();
        let rm_short = Schedule::circular(16, 0, 9, &[]).unwrap();
        let pipe = blocks.then(&rm_short).unwrap();
        let omitted = &blocks.tx_to_code()[9..];
        assert_eq!(omitted, &[7, 10, 11, 12, 13, 14, 15]);
        let nr_sh = Shortening::new(16, omitted).unwrap();
        let mut nr_frozen = [false; 16];
        for &s in omitted {
            nr_frozen[s as usize] = true;
        }
        let nr_plan = RatePlan::from_static_mask(&nr_frozen, pipe, nr_sh).unwrap();
        assert_eq!(nr_plan.shortened_count(), 7);
        assert_eq!(nr_plan.punctured_count(), 0);

        // N = 1 endpoints: shortening {0} allowed iff coordinate 0 is frozen.
        let sched_n1 = Schedule::keep(1, &[]).unwrap();
        let sh_n1 = Shortening::new(1, &[0]).unwrap();
        assert!(RatePlan::from_static_mask(&[true], sched_n1, sh_n1).is_ok());
        assert_eq!(
            RatePlan::from_static_mask(
                &[false],
                Schedule::keep(1, &[]).unwrap(),
                Shortening::new(1, &[0]).unwrap(),
            ),
            Err(Error::IncompatibleShortening { coordinate: 0 })
        );
    }

    #[test]
    fn rate_plan_unshortened_and_validation_errors() {
        let sched = Schedule::drop(8, &[0, 3]).unwrap();
        let unsh = RatePlan::unshortened(sched).unwrap();
        assert_eq!(unsh.code_len(), 8);
        assert_eq!(unsh.tx_len(), 6);
        assert_eq!(unsh.shortened_count(), 0);
        assert_eq!(unsh.punctured_count(), 2);

        // Fingerprint matches an explicit all-false static mask at equal N.
        let explicit_all_free = RatePlan::from_static_mask(
            &[false; 8],
            Schedule::drop(8, &[0, 3]).unwrap(),
            Shortening::new(8, &[]).unwrap(),
        )
        .unwrap();
        assert_eq!(
            unsh.code_fingerprint(),
            explicit_all_free.code_fingerprint()
        );

        // Non-power-of-two or empty lengths fail cleanly.
        assert_eq!(
            RatePlan::unshortened(Schedule::identity(6).unwrap()),
            Err(Error::InvalidDimension {
                length: 6,
                dimension: 0,
            })
        );
        assert_eq!(
            RatePlan::unshortened(Schedule::identity(0).unwrap()),
            Err(Error::InvalidDimension {
                length: 0,
                dimension: 0,
            })
        );
        assert_eq!(
            RatePlan::from_static_mask(
                &[false; 6],
                Schedule::identity(6).unwrap(),
                Shortening::new(6, &[]).unwrap(),
            ),
            Err(Error::InvalidDimension {
                length: 6,
                dimension: 0,
            })
        );

        // Length mismatches and overlapping shortening fail with RateMatch errors.
        assert_eq!(
            RatePlan::from_static_mask(
                &[false; 8],
                Schedule::identity(4).unwrap(),
                Shortening::new(4, &[]).unwrap(),
            ),
            Err(Error::RateMatch(RateMatchError::LengthMismatch {
                expected: 8,
                got: 4,
            }))
        );
        assert_eq!(
            RatePlan::from_static_mask(
                &[true, false, false, false],
                Schedule::identity(4).unwrap(),
                Shortening::new(8, &[]).unwrap(),
            ),
            Err(Error::RateMatch(RateMatchError::LengthMismatch {
                expected: 8,
                got: 4,
            }))
        );
        assert_eq!(
            RatePlan::from_static_mask(
                &[false, false, false, true],
                Schedule::keep(4, &[3]).unwrap(),
                Shortening::new(4, &[3]).unwrap(),
            ),
            Err(Error::RateMatch(RateMatchError::ShortenedTransmitted {
                index: 3
            }))
        );
    }

    #[test]
    fn dynamic_and_affine_shortening_certification_handles_cancellation() {
        // Dynamic code: N = 2, u_0 free, u_1 = u_0 => x = (u_0 ^ u_1, u_1) = (0, u_0).
        // Shortening S = {0} is VALID even though 0 is free (naive upward closure fails!).
        let sh0 = Shortening::new(2, &[0]).unwrap();
        certify_shortening_via_encoder(
            2,
            1,
            false,
            false,
            &[false, true],
            &[0],
            &sh0,
            |msg, cw| {
                cw[0] = msg[0];
                cw[1] = msg[0];
                polar_transform_in_place(cw);
                Ok(())
            },
        )
        .unwrap();

        // Same dynamic code with S = {1} is INVALID even though 1 is marked frozen!
        let sh1 = Shortening::new(2, &[1]).unwrap();
        assert_eq!(
            certify_shortening_via_encoder(
                2,
                1,
                false,
                false,
                &[false, true],
                &[0],
                &sh1,
                |msg, cw| {
                    cw[0] = msg[0];
                    cw[1] = msg[0];
                    polar_transform_in_place(cw);
                    Ok(())
                },
            ),
            Err(Error::IncompatibleShortening { coordinate: 0 })
        );

        // Static affine code: N = 4, u = (0, 0, 1, 1) has x = (0, 1, 0, 1) -> x_2 == 0!
        let sh2 = Shortening::new(4, &[2]).unwrap();
        certify_shortening_via_encoder(
            4,
            0,
            true,
            true,
            &[true, true, true, true],
            &[],
            &sh2,
            |_msg, cw| {
                cw.copy_from_slice(&[0, 0, 1, 1]);
                polar_transform_in_place(cw);
                Ok(())
            },
        )
        .unwrap();

        // Static affine code with nonzero offset at shortened coord 2: u = (0, 0, 0, 1) -> x_2 == 1.
        assert_eq!(
            certify_shortening_via_encoder(
                4,
                0,
                true,
                true,
                &[true, true, true, true],
                &[],
                &sh2,
                |_msg, cw| {
                    cw.copy_from_slice(&[0, 0, 0, 1]);
                    polar_transform_in_place(cw);
                    Ok(())
                },
            ),
            Err(Error::IncompatibleShortening { coordinate: 2 })
        );

        // Static affine code with zero offset on S = {2} but free coordinate 3 in upward closure.
        assert_eq!(
            certify_shortening_via_encoder(
                4,
                1,
                true,
                true,
                &[true, true, true, false],
                &[3],
                &sh2,
                |msg, cw| {
                    cw.copy_from_slice(&[1, 0, 0, msg[0]]);
                    polar_transform_in_place(cw);
                    Ok(())
                },
            ),
            Err(Error::IncompatibleShortening { coordinate: 3 })
        );

        // Dynamic code where basis j = 0 passes S = {1}, but basis j = 1 leaks into S = {1}.
        let sh4_1 = Shortening::new(4, &[1]).unwrap();
        assert_eq!(
            certify_shortening_via_encoder(
                4,
                2,
                false,
                false,
                &[false, true, false, true],
                &[0, 2],
                &sh4_1,
                |msg, cw| {
                    // u = (msg[0], 0, msg[1], msg[1]) => x_1 = u_1 ^ u_3 = msg[1], leaking at j = 1.
                    cw.copy_from_slice(&[msg[0], 0, msg[1], msg[1]]);
                    polar_transform_in_place(cw);
                    Ok(())
                },
            ),
            Err(Error::IncompatibleShortening { coordinate: 2 })
        );

        // Empty shortening short-circuits cleanly.
        let empty = Shortening::new(4, &[]).unwrap();
        certify_shortening_via_encoder(4, 1, false, true, &[false; 4], &[0], &empty, |_, _| {
            unreachable!("empty shortening must not invoke encoder")
        })
        .unwrap();

        // Static without offset check delegates directly to upward closure.
        certify_shortening_via_encoder(
            4,
            1,
            true,
            false,
            &[false, true, true, true],
            &[0],
            &sh2,
            |_, _| unreachable!("static homogeneous code must not invoke encoder"),
        )
        .unwrap();
    }

    #[test]
    fn incapable_punctured_channels_matches_natural_order_bec() {
        assert_eq!(incapable_punctured_channels(1, &[]), Ok(alloc::vec![false]));
        assert_eq!(incapable_punctured_channels(1, &[0]), Ok(alloc::vec![true]));
        assert_eq!(
            incapable_punctured_channels(2, &[0]),
            Ok(alloc::vec![true, false])
        );
        assert_eq!(
            incapable_punctured_channels(2, &[1]),
            Ok(alloc::vec![true, false])
        );
        assert_eq!(
            incapable_punctured_channels(2, &[0, 1]),
            Ok(alloc::vec![true, true])
        );

        // N = 4 tests:
        // - Punctured {0}: only u_0 incapable.
        // - Punctured {0, 1}: u_0, u_1 incapable; u_2, u_3 capable.
        // - Punctured {0, 2}: u_0, u_2 incapable; u_1, u_3 capable.
        // - Punctured {3}: only u_0 incapable.
        assert_eq!(
            incapable_punctured_channels(4, &[0]),
            Ok(alloc::vec![true, false, false, false])
        );
        assert_eq!(
            incapable_punctured_channels(4, &[0, 1]),
            Ok(alloc::vec![true, true, false, false])
        );
        assert_eq!(
            incapable_punctured_channels(4, &[0, 2]),
            Ok(alloc::vec![true, false, true, false])
        );
        assert_eq!(
            incapable_punctured_channels(4, &[3]),
            Ok(alloc::vec![true, false, false, false])
        );

        // N = 64, E = 42 NR punctured set [0..20) U [32..34): u_0 incapable, u_63 capable.
        let mut nr_punc = alloc::vec![];
        nr_punc.extend(0..20usize);
        nr_punc.extend(32..34usize);
        let incapable_64 = incapable_punctured_channels(64, &nr_punc).unwrap();
        assert_eq!(incapable_64.len(), 64);
        assert!(incapable_64[0]);
        assert!(!incapable_64[63]);

        assert_eq!(
            incapable_punctured_channels(0, &[]),
            Err(Error::InvalidDimension {
                length: 0,
                dimension: 0,
            })
        );
        assert_eq!(
            incapable_punctured_channels(6, &[]),
            Err(Error::InvalidDimension {
                length: 6,
                dimension: 0,
            })
        );
        assert_eq!(
            incapable_punctured_channels(4, &[4]),
            Err(Error::RateMatch(RateMatchError::IndexOutOfRange {
                position: 0,
                index: 4,
                bound: 4,
            }))
        );
    }
}
