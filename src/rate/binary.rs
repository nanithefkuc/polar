use super::plan::{MAX_EVIDENCE_OBS, RatePlan};
use crate::alloc_util::alloc_boxed_filled;
use crate::code::validate_bits_slice;
use crate::error::Error;
use alloc::boxed::Box;
use fgf::{Elem, FieldElem};
use linear_code::code::Gf1;
use ratematch::schedule::{Schedule, Shortening};
use softmetric::llr::{Evidence, Llr};

/// Gathers transmitted unpacked binary bytes (`0 | 1`) from `codeword` into `out`
/// according to `plan`.
///
/// Validates canonical bit values (`0 | 1`) across all of `codeword` and checks
/// zero-shortening filler constraints (`codeword[s] == 0`) before modifying
/// `out`.
///
/// # Errors
///
/// Returns [`Error::InvalidBit`] if any byte in `codeword` is greater than `1`,
/// or [`Error::FillerMismatch`] naming the smallest shortened coordinate holding
/// `1`. On error, `out` is left untouched.
///
/// # Panics
///
/// Panics if `codeword.len() != plan.code_len()` or `out.len() != plan.tx_len()`.
#[track_caller]
pub fn transmit_bits_into(plan: &RatePlan, codeword: &[u8], out: &mut [u8]) -> Result<(), Error> {
    let n = plan.code_len();
    let m = plan.tx_len();
    assert_eq!(
        codeword.len(),
        n,
        "transmit_bits_into: codeword length {} does not match code_len {n}",
        codeword.len()
    );
    assert_eq!(
        out.len(),
        m,
        "transmit_bits_into: out length {} does not match tx_len {m}",
        out.len()
    );
    validate_bits_slice(codeword)?;
    for &s in plan.shortening().indices() {
        let coord = s as usize;
        if codeword[coord] != 0 {
            return Err(Error::FillerMismatch { coordinate: coord });
        }
    }
    plan.schedule().gather_into(codeword, out);
    Ok(())
}

/// Gathers transmitted binary [`Elem<Gf1>`] symbols from `codeword` into `out`
/// according to `plan`.
///
/// Verifies zero-shortening filler constraints (`codeword[s].is_zero()`) across
/// all shortened coordinates before modifying `out`.
///
/// # Errors
///
/// Returns [`Error::FillerMismatch`] naming the smallest shortened coordinate
/// holding a nonzero symbol; `out` is left untouched on error.
///
/// # Panics
///
/// Panics if `codeword.len() != plan.code_len()` or `out.len() != plan.tx_len()`.
#[track_caller]
pub fn transmit_word_into(
    plan: &RatePlan,
    codeword: &[Elem<Gf1>],
    out: &mut [Elem<Gf1>],
) -> Result<(), Error> {
    let n = plan.code_len();
    let m = plan.tx_len();
    assert_eq!(
        codeword.len(),
        n,
        "transmit_word_into: codeword length {} does not match code_len {n}",
        codeword.len()
    );
    assert_eq!(
        out.len(),
        m,
        "transmit_word_into: out length {} does not match tx_len {m}",
        out.len()
    );
    for &s in plan.shortening().indices() {
        let coord = s as usize;
        if !FieldElem::is_zero(codeword[coord]) {
            return Err(Error::FillerMismatch { coordinate: coord });
        }
    }
    plan.schedule().gather_into(codeword, out);
    Ok(())
}

/// Dematches and combines single-shot received binary LLRs into mother-domain `out`.
///
/// Performs a globally transactional preflight across all mother coordinates
/// before writing `out`, allocates zero heap memory, sets shortened coordinates
/// to `L::INFINITY` (known bit `0`), sets punctured coordinates to neutral
/// `L::default()`, and accumulates multi-occurrence fibres using stack-local
/// widened [`Evidence<L>`].
///
/// # Errors
///
/// Returns [`Error::ContradictoryEvidence`] naming the smallest mother
/// coordinate receiving both `+INFINITY` and `-INFINITY` certainties; on error,
/// `out` is left untouched.
///
/// # Panics
///
/// Panics if `received.len() != plan.tx_len()` or `out.len() != plan.code_len()`.
#[track_caller]
pub fn dematch_into<L: Llr>(plan: &RatePlan, received: &[L], out: &mut [L]) -> Result<(), Error> {
    let n = plan.code_len();
    let m = plan.tx_len();
    assert_eq!(
        received.len(),
        m,
        "dematch_into: received length {} does not match tx_len {m}",
        received.len()
    );
    assert_eq!(
        out.len(),
        n,
        "dematch_into: out length {} does not match code_len {n}",
        out.len()
    );

    let schedule = plan.schedule();
    let shortening = plan.shortening();
    let has_shortening = !shortening.is_empty();

    // Fast path for E <= N injective schedules (every fibre has length <= 1):
    // no multi-observation contradiction is possible, so check shortening vs
    // received explicitly before writing `out` in a single pass.
    if plan.is_injective() {
        if has_shortening {
            for &s in shortening.indices() {
                let coord = s as usize;
                let fibre = schedule.fibre(coord);
                if !fibre.is_empty() {
                    let v = received[fibre[0] as usize].canonicalize();
                    if v.is_infinite() && v.is_negative() {
                        return Err(Error::ContradictoryEvidence { coordinate: coord });
                    }
                }
            }
        }
        out.fill(L::default());
        for (j, &coord) in schedule.tx_to_code().iter().enumerate() {
            out[coord as usize] = received[j].canonicalize();
        }
        if has_shortening {
            for &s in shortening.indices() {
                out[s as usize] = L::INFINITY;
            }
        }
        return Ok(());
    }

    // General transactional path for repetition / E > N schedules.
    // Pass 1: contradiction preflight across every coordinate before touching `out`.
    for i in 0..n {
        let fibre = schedule.fibre(i);
        if fibre.is_empty() {
            continue;
        }
        let mut has_pos_inf = has_shortening && shortening.contains(i);
        let mut has_neg_inf = false;
        for &j in fibre {
            let v = received[j as usize].canonicalize();
            if v.is_infinite() {
                if v.is_negative() {
                    has_neg_inf = true;
                } else {
                    has_pos_inf = true;
                }
            }
            if has_pos_inf && has_neg_inf {
                return Err(Error::ContradictoryEvidence { coordinate: i });
            }
        }
    }

    // Pass 2: stack-local widened accumulation with zero heap allocation.
    for (i, slot) in out.iter_mut().enumerate() {
        if has_shortening && shortening.contains(i) {
            *slot = L::INFINITY;
            continue;
        }
        let fibre = schedule.fibre(i);
        if fibre.is_empty() {
            *slot = L::default();
        } else if fibre.len() == 1 {
            *slot = received[fibre[0] as usize].canonicalize();
        } else {
            let mut ev = Evidence::<L>::default();
            for &j in fibre {
                ev.add(received[j as usize]);
            }
            *slot = ev.posterior();
        }
    }
    Ok(())
}

fn validate_harq_capacity(
    rounds: u32,
    obs_count: &[u32],
    schedule: &Schedule,
) -> Result<(), Error> {
    if rounds == u32::MAX {
        return Err(Error::EvidenceCapacity);
    }
    for (i, &count) in obs_count.iter().enumerate() {
        let mult = schedule.multiplicity(i);
        let Ok(mult_u32) = u32::try_from(mult) else {
            return Err(Error::EvidenceCapacity);
        };
        if mult_u32 > MAX_EVIDENCE_OBS - count {
            return Err(Error::EvidenceCapacity);
        }
    }
    Ok(())
}

/// Stateful multi-round binary HARQ soft-evidence combiner.
///
/// Retains the validated mother-code fingerprint and shortening identity from the
/// initial [`RatePlan`] so rounds from incompatible mother codes or shortening
/// sets (even at equal mother length `N`) are rejected with
/// [`Error::IncompatibleRound`]. Accumulates widened per-coordinate
/// [`Evidence<L>`] across retransmission rounds without saturation-induced
/// cancellation loss, validates each round transactionally before mutating
/// state, and exposes the combined mother-domain LLR buffer via
/// [`Self::channel`].
#[derive(Debug, PartialEq)]
pub struct Harq<L: Llr> {
    shortening: Shortening,
    code_fingerprint: u64,
    evidence: Box<[Evidence<L>]>,
    pos_inf: Box<[u32]>,
    neg_inf: Box<[u32]>,
    obs_count: Box<[u32]>,
    channel: Box<[L]>,
    rounds: u32,
}

impl<L: Llr> Harq<L> {
    /// Allocates a binary HARQ combiner bound to `plan`, pre-seeding shortened
    /// coordinates with `L::INFINITY`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::RateMatch`] if copying the shortening mask fails, or
    /// [`Error::ReserveFailed`] if any backing buffer reservation fails.
    pub fn new(plan: &RatePlan) -> Result<Self, Error> {
        let n = plan.code_len();
        let shortening = Shortening::new(n, plan.shortening().indices())?;
        let evidence = alloc_boxed_filled(n, Evidence::default())?;
        let pos_inf = alloc_boxed_filled(n, 0u32)?;
        let neg_inf = alloc_boxed_filled(n, 0u32)?;
        let obs_count = alloc_boxed_filled(n, 0u32)?;
        let channel = alloc_boxed_filled(n, L::default())?;
        let mut harq = Self {
            shortening,
            code_fingerprint: plan.code_fingerprint(),
            evidence,
            pos_inf,
            neg_inf,
            obs_count,
            channel,
            rounds: 0,
        };
        harq.reset();
        Ok(harq)
    }

    /// Resets accumulated observations and rounds to zero while restoring
    /// shortened `L::INFINITY` certainty and retaining heap buffers.
    pub fn reset(&mut self) {
        self.evidence.fill(Evidence::default());
        self.pos_inf.fill(0);
        self.neg_inf.fill(0);
        self.obs_count.fill(0);
        self.channel.fill(L::default());
        for &s in self.shortening.indices() {
            let idx = s as usize;
            self.evidence[idx] = Evidence::new(L::INFINITY);
            self.pos_inf[idx] = 1;
            self.channel[idx] = L::INFINITY;
        }
        self.rounds = 0;
    }

    /// Transactionally combines one retransmission round `(plan, received)` into
    /// the HARQ state.
    ///
    /// Checks follow exact precedence:
    /// 1. `received.len() != plan.tx_len()` panics (`E3`).
    /// 2. `plan.code_fingerprint() != self.code_fingerprint()` or
    ///    `plan.shortening() != self.shortening()` returns
    ///    [`Error::IncompatibleRound`].
    /// 3. Round or per-coordinate [`MAX_EVIDENCE_OBS`] overflow returns
    ///    [`Error::EvidenceCapacity`].
    /// 4. Contradictory `±INFINITY` evidence returns
    ///    [`Error::ContradictoryEvidence`] at the smallest offending coordinate.
    ///
    /// On any `Err`, all HARQ accumulators, counts, rounds, and [`Self::channel`]
    /// remain unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`Error::IncompatibleRound`], [`Error::EvidenceCapacity`], or
    /// [`Error::ContradictoryEvidence`].
    ///
    /// # Panics
    ///
    /// Panics if `received.len() != plan.tx_len()`.
    #[track_caller]
    pub fn combine(&mut self, plan: &RatePlan, received: &[L]) -> Result<(), Error> {
        assert_eq!(
            received.len(),
            plan.tx_len(),
            "Harq::combine: received length {} does not match plan tx_len {}",
            received.len(),
            plan.tx_len()
        );
        if plan.code_fingerprint() != self.code_fingerprint || plan.shortening() != &self.shortening
        {
            return Err(Error::IncompatibleRound);
        }

        let schedule = plan.schedule();
        validate_harq_capacity(self.rounds, &self.obs_count, schedule)?;

        let n = self.shortening.code_len();
        for i in 0..n {
            let fibre = schedule.fibre(i);
            if fibre.is_empty() {
                continue;
            }
            let mut pos = self.pos_inf[i] > 0;
            let mut neg = self.neg_inf[i] > 0;
            for &j in fibre {
                let v = received[j as usize].canonicalize();
                if v.is_infinite() {
                    if v.is_negative() {
                        neg = true;
                    } else {
                        pos = true;
                    }
                }
                if pos && neg {
                    return Err(Error::ContradictoryEvidence { coordinate: i });
                }
            }
        }

        for i in 0..n {
            let fibre = schedule.fibre(i);
            if fibre.is_empty() {
                continue;
            }
            let ev = &mut self.evidence[i];
            for &j in fibre {
                let v = received[j as usize].canonicalize();
                if v.is_infinite() {
                    if v.is_negative() {
                        self.neg_inf[i] += 1;
                    } else {
                        self.pos_inf[i] += 1;
                    }
                }
                ev.add(v);
            }
            self.obs_count[i] +=
                u32::try_from(fibre.len()).expect("validated round multiplicity fits u32");
            self.channel[i] = ev.posterior();
        }
        self.rounds += 1;
        Ok(())
    }

    /// Borrows the configured mother-domain [`Shortening`] annotation.
    #[inline]
    #[must_use]
    pub const fn shortening(&self) -> &Shortening {
        &self.shortening
    }

    /// Deterministic 64-bit mother-code fingerprint validated across rounds.
    #[inline]
    #[must_use]
    pub const fn code_fingerprint(&self) -> u64 {
        self.code_fingerprint
    }

    /// Number of successfully combined HARQ rounds.
    #[inline]
    #[must_use]
    pub const fn rounds(&self) -> u32 {
        self.rounds
    }

    /// Borrows the current combined mother-domain LLR slice (`len == code_len()`).
    #[inline]
    #[must_use]
    pub fn channel(&self) -> &[L] {
        &self.channel
    }

    /// Number of received channel observations accumulated at mother `coordinate`.
    ///
    /// # Panics
    ///
    /// Panics if `coordinate >= self.shortening().code_len()`.
    #[inline]
    #[must_use]
    #[track_caller]
    pub fn observation_count(&self, coordinate: usize) -> u32 {
        let bound = self.shortening.code_len();
        assert!(
            coordinate < bound,
            "Harq::observation_count: coordinate {coordinate} out of range for code_len {bound}"
        );
        self.obs_count[coordinate]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn transmit_bits_and_word_validate_before_mutating() {
        let sched = Schedule::from_indices(8, &[4, 2, 4]).unwrap();
        let sh = Shortening::new(8, &[5, 7]).unwrap();
        let mask = [false, false, false, false, false, true, false, true];
        let plan = RatePlan::from_static_mask(&mask, sched, sh).unwrap();

        let cw = [
            Elem::<Gf1>::ZERO,
            Elem::<Gf1>::ZERO,
            Elem::<Gf1>::ONE,
            Elem::<Gf1>::ZERO,
            Elem::<Gf1>::ZERO,
            Elem::<Gf1>::ZERO,
            Elem::<Gf1>::ZERO,
            Elem::<Gf1>::ZERO,
        ];
        let mut tx_word = [Elem::<Gf1>::ZERO; 3];
        transmit_word_into(&plan, &cw, &mut tx_word).unwrap();
        assert_eq!(
            tx_word,
            [Elem::<Gf1>::ZERO, Elem::<Gf1>::ONE, Elem::<Gf1>::ZERO]
        );

        let mut bad_cw = cw;
        bad_cw[7] = Elem::<Gf1>::ONE;
        bad_cw[5] = Elem::<Gf1>::ONE;
        let sentinel_word = [Elem::<Gf1>::ONE; 3];
        let mut out_word = sentinel_word;
        assert_eq!(
            transmit_word_into(&plan, &bad_cw, &mut out_word),
            Err(Error::FillerMismatch { coordinate: 5 })
        );
        assert_eq!(out_word, sentinel_word);

        let mut tx_bits = [9u8; 3];
        transmit_bits_into(&plan, &[0, 0, 1, 0, 0, 0, 0, 0], &mut tx_bits).unwrap();
        assert_eq!(tx_bits, [0, 1, 0]);

        let sentinel_bits = [7u8; 3];
        let mut out_bits = sentinel_bits;
        assert_eq!(
            transmit_bits_into(&plan, &[0, 2, 0, 0, 0, 0, 0, 0], &mut out_bits),
            Err(Error::InvalidBit { index: 1, value: 2 })
        );
        assert_eq!(out_bits, sentinel_bits);

        assert_eq!(
            transmit_bits_into(&plan, &[0, 0, 1, 0, 0, 0, 0, 1], &mut out_bits),
            Err(Error::FillerMismatch { coordinate: 7 })
        );
        assert_eq!(out_bits, sentinel_bits);
    }

    #[test]
    fn dematch_single_shot_widened_and_transactional_contradiction() {
        // coord 0: punctured -> 0
        // coord 1: single obs -> rx[1] = -7
        // coord 2: multi obs -> 60 + 60 - 60 = 60 (widened i8)
        // coord 3: shortened -> +INF
        let sched = Schedule::from_indices(4, &[2, 1, 2, 2]).unwrap();
        let sh = Shortening::new(4, &[3]).unwrap();
        let plan = RatePlan::from_static_mask(&[false, false, false, true], sched, sh).unwrap();

        let mut out = [0i8; 4];
        dematch_into(&plan, &[60i8, -7, 60, -60], &mut out).unwrap();
        assert_eq!(out, [0, -7, 60, <i8 as Llr>::INFINITY]);

        // Single-observation noncanonical clamping (i8::MIN -> -63, NaN/-0.0 -> 0.0).
        let p_single = RatePlan::unshortened(Schedule::identity(2).unwrap()).unwrap();
        let mut out_i8 = [0i8; 2];
        dematch_into(&p_single, &[i8::MIN, 100], &mut out_i8).unwrap();
        assert_eq!(out_i8, [-<i8 as Llr>::MAX, <i8 as Llr>::MAX]);

        let mut out_f32 = [1.0f32; 2];
        dematch_into(&p_single, &[f32::NAN, -0.0], &mut out_f32).unwrap();
        assert_eq!(out_f32[0].to_bits(), 0.0f32.to_bits());
        assert_eq!(out_f32[1].to_bits(), 0.0f32.to_bits());

        // Contradiction at coord 2 must leave `out` completely untouched.
        let sentinel = [42i8; 4];
        let mut fail_out = sentinel;
        assert_eq!(
            dematch_into(
                &plan,
                &[<i8 as Llr>::INFINITY, 5, -<i8 as Llr>::INFINITY, 1],
                &mut fail_out
            ),
            Err(Error::ContradictoryEvidence { coordinate: 2 })
        );
        assert_eq!(fail_out, sentinel);
    }

    #[test]
    fn harq_widened_accumulation_reset_and_incompatibility() {
        let mask = [false, false, false, true];
        let p1 = RatePlan::from_static_mask(
            &mask,
            Schedule::keep(4, &[0, 2]).unwrap(),
            Shortening::new(4, &[3]).unwrap(),
        )
        .unwrap();
        let p2 = RatePlan::from_static_mask(
            &mask,
            Schedule::keep(4, &[0, 1]).unwrap(),
            Shortening::new(4, &[3]).unwrap(),
        )
        .unwrap();
        let p3 = RatePlan::from_static_mask(
            &mask,
            Schedule::keep(4, &[0]).unwrap(),
            Shortening::new(4, &[3]).unwrap(),
        )
        .unwrap();

        let mut harq = Harq::<i8>::new(&p1).unwrap();
        assert_eq!(harq.rounds(), 0);
        assert_eq!(harq.shortening().indices(), &[3]);
        assert_eq!(harq.code_fingerprint(), p1.code_fingerprint());
        assert_eq!(harq.channel(), &[0, 0, 0, <i8 as Llr>::INFINITY]);
        assert_eq!(harq.observation_count(0), 0);
        assert_eq!(harq.observation_count(3), 0);

        harq.combine(&p1, &[60, -10]).unwrap();
        assert_eq!(harq.rounds(), 1);
        assert_eq!(harq.channel(), &[60, 0, -10, <i8 as Llr>::INFINITY]);

        harq.combine(&p2, &[60, 5]).unwrap();
        assert_eq!(harq.rounds(), 2);
        // Clamped channel saturates to <i8 as Llr>::MAX == 63 while widened accumulator holds 120.
        assert_eq!(harq.channel(), &[63, 5, -10, <i8 as Llr>::INFINITY]);
        assert_eq!(harq.observation_count(0), 2);
        assert_eq!(harq.observation_count(1), 1);

        harq.combine(&p3, &[-60]).unwrap();
        assert_eq!(harq.rounds(), 3);
        assert_eq!(harq.channel(), &[60, 5, -10, <i8 as Llr>::INFINITY]);
        assert_eq!(harq.observation_count(0), 3);

        // Cross-round contradiction rollback: coord 0 has +INF in round 4, -INF in round 5.
        harq.combine(&p3, &[<i8 as Llr>::INFINITY]).unwrap();
        let pre_fail_rounds = harq.rounds();
        let pre_fail_chan = harq.channel().to_vec();
        let p_multi = RatePlan::from_static_mask(
            &mask,
            Schedule::from_indices(4, &[1, 0]).unwrap(),
            Shortening::new(4, &[3]).unwrap(),
        )
        .unwrap();
        assert_eq!(
            harq.combine(&p_multi, &[12, -<i8 as Llr>::INFINITY]),
            Err(Error::ContradictoryEvidence { coordinate: 0 })
        );
        assert_eq!(harq.rounds(), pre_fail_rounds);
        assert_eq!(harq.channel(), pre_fail_chan.as_slice());
        assert_eq!(harq.observation_count(1), 1);

        // Equal N and equal Shortening with a DIFFERENT frozen set must be rejected.
        let different_frozen = RatePlan::from_static_mask(
            &[true, false, false, true],
            Schedule::keep(4, &[1, 2]).unwrap(),
            Shortening::new(4, &[3]).unwrap(),
        )
        .unwrap();
        assert_ne!(different_frozen.code_fingerprint(), harq.code_fingerprint());
        assert_eq!(
            harq.combine(&different_frozen, &[1, 2]),
            Err(Error::IncompatibleRound)
        );
        assert_eq!(harq.rounds(), pre_fail_rounds);

        // Equal N and equal fingerprint with a different Shortening must be rejected.
        let different_short = RatePlan::from_static_mask(
            &mask,
            Schedule::keep(4, &[0, 1]).unwrap(),
            Shortening::new(4, &[]).unwrap(),
        )
        .unwrap();
        assert_eq!(
            harq.combine(&different_short, &[1, 2]),
            Err(Error::IncompatibleRound)
        );

        // Reset restores initial certainty and zeroes rounds/counts while retaining buffers.
        harq.reset();
        assert_eq!(harq.rounds(), 0);
        assert_eq!(harq.observation_count(0), 0);
        assert_eq!(harq.channel(), &[0, 0, 0, <i8 as Llr>::INFINITY]);

        // Widened i16 and f32 verification.
        let plan_1 = RatePlan::unshortened(Schedule::identity(1).unwrap()).unwrap();
        let mut h16 = Harq::<i16>::new(&plan_1).unwrap();
        h16.combine(&plan_1, &[16_000]).unwrap();
        h16.combine(&plan_1, &[16_000]).unwrap();
        assert_eq!(h16.channel()[0], 16_383);
        h16.combine(&plan_1, &[-16_000]).unwrap();
        assert_eq!(h16.channel()[0], 16_000);

        let mut hf32 = Harq::<f32>::new(&plan_1).unwrap();
        hf32.combine(&plan_1, &[9.0e5]).unwrap();
        hf32.combine(&plan_1, &[9.0e5]).unwrap();
        assert_eq!(hf32.channel()[0], 1.0e6);
        hf32.combine(&plan_1, &[-9.0e5]).unwrap();
        assert_eq!(hf32.channel()[0], 9.0e5);
    }

    #[test]
    fn harq_error_precedence_and_capacity() {
        let base_mask = [false, false, false, true];
        let base_plan = RatePlan::from_static_mask(
            &base_mask,
            Schedule::keep(4, &[0, 1]).unwrap(),
            Shortening::new(4, &[3]).unwrap(),
        )
        .unwrap();
        let mut harq = Harq::<f32>::new(&base_plan).unwrap();

        // 2. IncompatibleRound (different N) beats EvidenceCapacity / ContradictoryEvidence.
        let wrong_len_plan =
            RatePlan::unshortened(Schedule::from_indices(2, &[0, 0]).unwrap()).unwrap();
        assert_eq!(
            harq.combine(&wrong_len_plan, &[f32::INFINITY, f32::NEG_INFINITY]),
            Err(Error::IncompatibleRound)
        );

        // 3. EvidenceCapacity beats ContradictoryEvidence via MAX_EVIDENCE_OBS.
        let cap_plan = RatePlan::from_static_mask(
            &base_mask,
            Schedule::from_indices(4, &vec![0u32; (MAX_EVIDENCE_OBS as usize) + 1]).unwrap(),
            Shortening::new(4, &[3]).unwrap(),
        )
        .unwrap();
        let mut cap_rx = vec![1.0f32; cap_plan.tx_len()];
        cap_rx[0] = f32::INFINITY;
        cap_rx[1] = f32::NEG_INFINITY;
        assert_eq!(
            harq.combine(&cap_plan, &cap_rx),
            Err(Error::EvidenceCapacity)
        );
        assert_eq!(harq.rounds(), 0);

        // 3b. rounds == u32::MAX triggers EvidenceCapacity even with empty schedule.
        harq.rounds = u32::MAX;
        let empty_tx = RatePlan::from_static_mask(
            &base_mask,
            Schedule::keep(4, &[]).unwrap(),
            Shortening::new(4, &[3]).unwrap(),
        )
        .unwrap();
        assert_eq!(harq.combine(&empty_tx, &[]), Err(Error::EvidenceCapacity));
        harq.reset();

        // 4. ContradictoryEvidence returns smallest offending coordinate.
        let two_bad = RatePlan::from_static_mask(
            &base_mask,
            Schedule::from_indices(4, &[1, 0, 1, 0]).unwrap(),
            Shortening::new(4, &[3]).unwrap(),
        )
        .unwrap();
        assert_eq!(
            harq.combine(
                &two_bad,
                &[
                    f32::INFINITY,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY
                ],
            ),
            Err(Error::ContradictoryEvidence { coordinate: 0 })
        );
    }

    #[test]
    #[should_panic(expected = "Harq::combine: received length 1 does not match plan tx_len 2")]
    fn combine_panics_before_incompatible_round() {
        let base = RatePlan::unshortened(Schedule::identity(4).unwrap()).unwrap();
        let mut harq = Harq::<f32>::new(&base).unwrap();
        let wrong_len = RatePlan::unshortened(Schedule::identity(2).unwrap()).unwrap();
        let _ = harq.combine(&wrong_len, &[0.0]);
    }

    #[test]
    #[should_panic(expected = "Harq::observation_count: coordinate 4 out of range for code_len 4")]
    fn observation_count_panics_out_of_range() {
        let base = RatePlan::unshortened(Schedule::identity(4).unwrap()).unwrap();
        let harq = Harq::<f32>::new(&base).unwrap();
        let _ = harq.observation_count(4);
    }

    #[test]
    #[should_panic(expected = "dematch_into: out length 2 does not match code_len 4")]
    fn dematch_panics_on_out_len() {
        let plan = RatePlan::unshortened(Schedule::identity(4).unwrap()).unwrap();
        let mut out = [0.0f32; 2];
        let _ = dematch_into(&plan, &[0.0; 4], &mut out);
    }

    #[test]
    #[should_panic(expected = "transmit_bits_into: out length 2 does not match tx_len 4")]
    fn transmit_bits_panics_on_out_len() {
        let plan = RatePlan::unshortened(Schedule::identity(4).unwrap()).unwrap();
        let mut out = [0u8; 2];
        let _ = transmit_bits_into(&plan, &[0u8; 4], &mut out);
    }

    #[test]
    #[should_panic(expected = "transmit_word_into: codeword length 2 does not match code_len 4")]
    fn transmit_word_panics_on_codeword_len() {
        let plan = RatePlan::unshortened(Schedule::identity(4).unwrap()).unwrap();
        let mut out = [Elem::<Gf1>::ZERO; 4];
        let _ = transmit_word_into(&plan, &[Elem::<Gf1>::ZERO; 2], &mut out);
    }
}
