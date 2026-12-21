use super::outcome::{Outcome, Report};
use super::sc::{ScDecoder, ScWorkspace};
use super::scl::{SclDecoder, SclWorkspace};
use crate::alloc_util::try_reserve_vec;
use crate::code::PolarPresentation;
use crate::crc::CrcPlan;
use crate::error::Error;
use alloc::vec::Vec;
use core::any::TypeId;
use core::fmt;
use sc_engine::Rule;
use softmetric::llr::Llr;

const I32_FINITE_MAX: usize = (i32::MAX - 1) as usize;

fn check_batch_llr_rule_compat<L: Llr>(len: usize, rule: Rule) -> Result<(), Error> {
    let tid = TypeId::of::<L>();
    if tid == TypeId::of::<f32>() {
        return Ok(());
    }
    if rule == Rule::Exact {
        return Err(Error::Engine(sc_engine::Error::UnsupportedRule));
    }
    let factor = if tid == TypeId::of::<i8>() {
        63usize
    } else {
        16_383usize
    };
    if len.checked_mul(factor).is_none_or(|p| p > I32_FINITE_MAX) {
        return Err(Error::Engine(sc_engine::Error::GeometryOverflow {
            count: len,
            factor,
        }));
    }
    Ok(())
}

/// Preallocated pool of reusable [`ScWorkspace`] instances for serial and
/// parallel batch SC decoding.
pub struct BatchScWorkspaces<L> {
    slots: Vec<ScWorkspace<L>>,
    len: usize,
    rule: Rule,
}

impl<L: Llr> BatchScWorkspaces<L> {
    /// Preallocates `workers` independent [`ScWorkspace`] buffers compatible with
    /// `decoder` and channel LLR representation `L`.
    ///
    /// Passing `workers == 0` succeeds with an empty pool (valid for zero-frame
    /// batches) after validating `(N, rule, L)` compatibility.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::Engine`] with [`sc_engine::Error::UnsupportedRule`]
    ///   if [`Rule::Exact`] is requested for `i8` or `i16`.
    /// - Returns [`Error::Engine`] with [`sc_engine::Error::GeometryOverflow`]
    ///   if widened bounds overflow.
    /// - Returns [`Error::ReserveFailed`] or [`Error::Engine`] with
    ///   [`sc_engine::Error::ReserveFailed`] if fallible heap reservation fails.
    pub fn new<C: PolarPresentation>(
        decoder: &ScDecoder<'_, C>,
        workers: usize,
    ) -> Result<Self, Error> {
        let len = decoder.code().repr().len;
        let rule = decoder.rule();
        check_batch_llr_rule_compat::<L>(len, rule)?;
        let mut slots = try_reserve_vec::<ScWorkspace<L>>(workers)?;
        for _ in 0..workers {
            slots.push(decoder.workspace::<L>()?);
        }
        Ok(Self { slots, len, rule })
    }
}

impl<L> BatchScWorkspaces<L> {
    /// Number of preallocated worker workspaces in this batch pool.
    #[inline]
    #[must_use]
    pub fn workers(&self) -> usize {
        self.slots.len()
    }

    /// Returns `true` if `self.workers() == 0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Clears recorded output state across all worker workspaces while retaining
    /// all heap allocations.
    #[inline]
    pub fn reset(&mut self) {
        for slot in &mut self.slots {
            slot.reset();
        }
    }

    #[inline]
    #[track_caller]
    fn assert_compatible(&self, expected_len: usize, expected_rule: Rule, op: &str) {
        assert_eq!(
            self.len, expected_len,
            "{op}: batch SC workspace length {} does not match code length {expected_len}",
            self.len
        );
        assert_eq!(
            self.rule, expected_rule,
            "{op}: batch SC workspace rule {:?} does not match decoder rule {:?}",
            self.rule, expected_rule
        );
        for slot in &self.slots {
            slot.assert_compatible(expected_len, expected_rule, op);
        }
    }
}

impl<L> Clone for BatchScWorkspaces<L> {
    fn clone(&self) -> Self {
        Self {
            slots: self.slots.clone(),
            len: self.len,
            rule: self.rule,
        }
    }
}

impl<L> fmt::Debug for BatchScWorkspaces<L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BatchScWorkspaces")
            .field("workers", &self.slots.len())
            .field("len", &self.len)
            .field("rule", &self.rule)
            .finish_non_exhaustive()
    }
}

/// Preallocated pool of reusable [`SclWorkspace`] instances for serial and
/// parallel batch SCL / CA-SCL decoding.
pub struct BatchSclWorkspaces<L: Llr> {
    slots: Vec<SclWorkspace<L>>,
    len: usize,
    list_size: usize,
    rule: Rule,
    dim: usize,
    needs_dynamic: bool,
}

impl<L: Llr> BatchSclWorkspaces<L> {
    /// Preallocates `workers` independent [`SclWorkspace`] buffers compatible
    /// with `decoder` and channel LLR representation `L`.
    ///
    /// Passing `workers == 0` succeeds with an empty pool (valid for zero-frame
    /// batches) after validating `(N, rule, L)` compatibility.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::Engine`] with [`sc_engine::Error::UnsupportedRule`]
    ///   if [`Rule::Exact`] is requested for `i8` or `i16`.
    /// - Returns [`Error::Engine`] with [`sc_engine::Error::GeometryOverflow`]
    ///   if workspace bounds overflow.
    /// - Returns [`Error::ReserveFailed`] or [`Error::Engine`] with
    ///   [`sc_engine::Error::ReserveFailed`] if fallible heap reservation fails.
    pub fn new<C: PolarPresentation>(
        decoder: &SclDecoder<'_, C>,
        workers: usize,
    ) -> Result<Self, Error> {
        let repr = decoder.code().repr();
        let len = repr.len;
        let list_size = decoder.list_size();
        let rule = decoder.rule();
        let dim = repr.dimension();
        let needs_dynamic = decoder.needs_dynamic();
        check_batch_llr_rule_compat::<L>(len, rule)?;
        let mut slots = try_reserve_vec::<SclWorkspace<L>>(workers)?;
        for _ in 0..workers {
            slots.push(decoder.workspace::<L>()?);
        }
        Ok(Self {
            slots,
            len,
            list_size,
            rule,
            dim,
            needs_dynamic,
        })
    }

    /// Number of preallocated worker workspaces in this batch pool.
    #[inline]
    #[must_use]
    pub fn workers(&self) -> usize {
        self.slots.len()
    }

    /// Returns `true` if `self.workers() == 0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Clears surviving candidates and CA-SCL scratch across all worker
    /// workspaces while retaining all heap allocations.
    #[inline]
    pub fn reset(&mut self) {
        for slot in &mut self.slots {
            slot.reset();
        }
    }

    #[inline]
    #[track_caller]
    fn assert_compatible<C: PolarPresentation>(&self, decoder: &SclDecoder<'_, C>, op: &str) {
        let expected_len = decoder.code().repr().len;
        let expected_list_size = decoder.list_size();
        let expected_rule = decoder.rule();
        let expected_needs_dynamic = decoder.needs_dynamic();
        assert_eq!(
            self.len, expected_len,
            "{op}: batch SCL workspace length {} does not match code length {expected_len}",
            self.len
        );
        assert_eq!(
            self.list_size, expected_list_size,
            "{op}: batch SCL workspace list size {} does not match decoder list size {expected_list_size}",
            self.list_size
        );
        assert_eq!(
            self.rule, expected_rule,
            "{op}: batch SCL workspace rule {:?} does not match decoder rule {:?}",
            self.rule, expected_rule
        );
        assert!(
            !expected_needs_dynamic || self.needs_dynamic,
            "{op}: static BatchSclWorkspaces cannot decode a dynamic causal code"
        );
        for slot in &self.slots {
            slot.assert_compatible(
                expected_len,
                expected_list_size,
                expected_rule,
                expected_needs_dynamic,
                op,
            );
        }
    }
}

impl<L: Llr> fmt::Debug for BatchSclWorkspaces<L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BatchSclWorkspaces")
            .field("workers", &self.slots.len())
            .field("len", &self.len)
            .field("list_size", &self.list_size)
            .field("rule", &self.rule)
            .field("dim", &self.dim)
            .field("needs_dynamic", &self.needs_dynamic)
            .finish_non_exhaustive()
    }
}

#[track_caller]
fn validate_batch_slices(n: usize, channels_len: usize, out_u_len: usize, frames: usize, op: &str) {
    let expected = frames
        .checked_mul(n)
        .expect("batch frame count * code length overflows usize");
    assert_eq!(
        channels_len, expected,
        "{op}: channels length {channels_len} does not match frames * N ({frames} * {n})"
    );
    assert_eq!(
        out_u_len, expected,
        "{op}: out_u length {out_u_len} does not match frames * N ({frames} * {n})"
    );
}

#[track_caller]
fn validate_sc_batch<L: Llr, C: PolarPresentation>(
    decoder: &ScDecoder<'_, C>,
    channels_len: usize,
    workspaces: &BatchScWorkspaces<L>,
    out_u_len: usize,
    frames: usize,
    op: &str,
) -> usize {
    let n = decoder.code().repr().len;
    validate_batch_slices(n, channels_len, out_u_len, frames, op);
    workspaces.assert_compatible(n, decoder.rule(), op);
    if frames > 0 {
        assert!(
            !workspaces.is_empty(),
            "{op}: BatchScWorkspaces must contain at least 1 worker for non-empty batch of {frames} frames"
        );
    }
    n
}

#[track_caller]
fn validate_scl_batch<L: Llr, C: PolarPresentation>(
    decoder: &SclDecoder<'_, C>,
    channels_len: usize,
    crc: Option<&CrcPlan>,
    workspaces: &BatchSclWorkspaces<L>,
    out_u_len: usize,
    frames: usize,
    op: &str,
) -> usize {
    let n = decoder.code().repr().len;
    validate_batch_slices(n, channels_len, out_u_len, frames, op);
    workspaces.assert_compatible(decoder, op);
    if let Some(plan) = crc {
        decoder.assert_crc_compatible(plan, Some(workspaces.dim), op);
    }
    if frames > 0 {
        assert!(
            !workspaces.is_empty(),
            "{op}: BatchSclWorkspaces must contain at least 1 worker for non-empty batch of {frames} frames"
        );
    }
    n
}

/// Decodes a packed batch of `results.len()` frames sequentially with SC.
///
/// Validates all slice lengths, workspace compatibility, and worker count upfront
/// before mutating `workspaces`, `out_u`, or `results`. Each frame is
/// transactional: on `Err(Error::Engine(sc_engine::Error::EmptySupport { .. }))`,
/// that frame's `out_u` slice is left untouched and `results[k]` records the
/// error while remaining frames continue decoding. Performs zero heap allocations.
///
/// # Panics
///
/// Panics upfront if `results.len() * N` overflows `usize`, if `channels.len()`
/// or `out_u.len()` differs from `results.len() * N`, if `workspaces` is
/// incompatible with `decoder`, or if `results.len() > 0` and
/// `workspaces.is_empty()`.
#[track_caller]
pub fn decode_sc_batch_into<L: Llr, C: PolarPresentation>(
    decoder: &ScDecoder<'_, C>,
    channels: &[L],
    workspaces: &mut BatchScWorkspaces<L>,
    out_u: &mut [u8],
    results: &mut [Result<Outcome<Report>, Error>],
) {
    let n = validate_sc_batch(
        decoder,
        channels.len(),
        workspaces,
        out_u.len(),
        results.len(),
        "decode_sc_batch_into",
    );
    if results.is_empty() {
        return;
    }

    let ws = &mut workspaces.slots[0];
    for ((ch, out), res) in channels
        .chunks_exact(n)
        .zip(out_u.chunks_exact_mut(n))
        .zip(results.iter_mut())
    {
        *res = decoder.decode_into(ch, ws, out);
    }
}

/// Decodes a packed batch of `results.len()` frames sequentially with SCL or CA-SCL.
///
/// When `crc` is `None`, decodes each frame via [`SclDecoder::decode_into`] with
/// [`OuterCheckStatus::NotRequested`](super::OuterCheckStatus::NotRequested).
/// When `crc` is `Some(plan)`, decodes each frame via [`SclDecoder::decode_crc_into`]
/// in best-effort mode: if all surviving candidates fail a `PostList` CRC check,
/// commits rank-0 into that frame's `out_u` slice and records
/// `Ok(Outcome::Tentative(Report { selected_rank: 0, outer_check: OuterCheckStatus::Failed, .. }))`
/// (with `selected_rank: 0`).
///
/// Each frame is transactional: on `EmptySupport`, that frame's `out_u` slice
/// remains untouched and `results[k]` records the error. Performs zero heap
/// allocations.
///
/// # Panics
///
/// Panics upfront (before mutating `workspaces`, `out_u`, or `results`) if
/// `results.len() * N` overflows `usize`, if `channels.len()` or `out_u.len()`
/// differs from `results.len() * N`, if `workspaces` is incompatible with
/// `decoder`, if `crc` is incompatible with `decoder` or `workspaces`, or if
/// `results.len() > 0` and `workspaces.is_empty()`.
#[track_caller]
pub fn decode_scl_batch_into<L: Llr, C: PolarPresentation>(
    decoder: &SclDecoder<'_, C>,
    channels: &[L],
    crc: Option<&CrcPlan>,
    workspaces: &mut BatchSclWorkspaces<L>,
    out_u: &mut [u8],
    results: &mut [Result<Outcome<Report>, Error>],
) {
    let n = validate_scl_batch(
        decoder,
        channels.len(),
        crc,
        workspaces,
        out_u.len(),
        results.len(),
        "decode_scl_batch_into",
    );
    if results.is_empty() {
        return;
    }

    let ws = &mut workspaces.slots[0];
    for ((ch, out), res) in channels
        .chunks_exact(n)
        .zip(out_u.chunks_exact_mut(n))
        .zip(results.iter_mut())
    {
        *res = match crc {
            Some(plan) => decoder.decode_crc_into(ch, plan, ws, out),
            None => decoder.decode_into(ch, ws, out),
        };
    }
}

#[cfg(feature = "parallel")]
fn choose_active_workers(
    n: usize,
    list_size: usize,
    batch_len: usize,
    slot_count: usize,
    rule: Rule,
    is_scl: bool,
) -> usize {
    let pool_threads = rayon::current_num_threads().max(1);
    let avail = slot_count.min(batch_len).min(pool_threads);
    if avail <= 1 {
        return 1;
    }
    let rule_factor = if rule == Rule::Exact { 16usize } else { 1 };
    let mode_factor = if is_scl {
        list_size.saturating_mul(2).saturating_add(1)
    } else {
        1
    };
    let cost_per_frame = n.saturating_mul(mode_factor).saturating_mul(rule_factor);
    let total_cost = cost_per_frame.saturating_mul(batch_len);
    const MIN_PARALLEL_COST: usize = 4_096;
    if total_cost < MIN_PARALLEL_COST {
        return 1;
    }
    // Use all available pool workers (up to `slot_count` and `batch_len`) once
    // above the serial cutoff: spawning fewer `rayon::join` tasks than the
    // surrounding pool's thread count leaves idle threads waking and stealing
    // across barriers, hurting latency on hybrid/SMT pools.
    avail
}

#[cfg(feature = "parallel")]
fn par_decode_divide_and_conquer<W, L, F>(
    n: usize,
    slots: &mut [W],
    channels: &[L],
    out_u: &mut [u8],
    results: &mut [Result<Outcome<Report>, Error>],
    decode_one: &F,
) where
    W: Send,
    L: Sync,
    F: Fn(&[L], &mut W, &mut [u8]) -> Result<Outcome<Report>, Error> + Sync,
{
    let w = slots.len();
    let f = results.len();
    debug_assert!(w >= 1 && f >= w);

    if w == 1 {
        let ws = &mut slots[0];
        for ((ch, out), res) in channels
            .chunks_exact(n)
            .zip(out_u.chunks_exact_mut(n))
            .zip(results.iter_mut())
        {
            *res = decode_one(ch, ws, out);
        }
        return;
    }

    let mid_w = w / 2;
    let mid_f = usize::try_from((f as u128 * mid_w as u128) / (w as u128))
        .expect("mid_f < f fits in usize");
    let elem_split = mid_f * n;

    let (slots_l, slots_r) = slots.split_at_mut(mid_w);
    let (ch_l, ch_r) = channels.split_at(elem_split);
    let (out_l, out_r) = out_u.split_at_mut(elem_split);
    let (res_l, res_r) = results.split_at_mut(mid_f);

    rayon::join(
        || par_decode_divide_and_conquer(n, slots_l, ch_l, out_l, res_l, decode_one),
        || par_decode_divide_and_conquer(n, slots_r, ch_r, out_r, res_r, decode_one),
    );
}

/// Decodes a packed batch of `results.len()` frames in parallel across
/// preallocated `workspaces` using `rayon::join` divide-and-conquer.
///
/// Produces bit-identical `out_u` and `results` to [`decode_sc_batch_into`],
/// preserves per-frame transactionality on `EmptySupport`, and performs zero
/// heap allocations once Rayon's thread pool is initialized.
///
/// # Panics
///
/// Panics upfront under the same conditions as [`decode_sc_batch_into`].
#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
#[track_caller]
pub fn decode_sc_batch_par_into<L: Llr + Send + Sync, C: PolarPresentation + Sync>(
    decoder: &ScDecoder<'_, C>,
    channels: &[L],
    workspaces: &mut BatchScWorkspaces<L>,
    out_u: &mut [u8],
    results: &mut [Result<Outcome<Report>, Error>],
) {
    let n = validate_sc_batch(
        decoder,
        channels.len(),
        workspaces,
        out_u.len(),
        results.len(),
        "decode_sc_batch_par_into",
    );
    if results.is_empty() {
        return;
    }

    let active = choose_active_workers(
        n,
        1,
        results.len(),
        workspaces.workers(),
        decoder.rule(),
        false,
    );
    par_decode_divide_and_conquer(
        n,
        &mut workspaces.slots[..active],
        channels,
        out_u,
        results,
        &|ch, ws, out| decoder.decode_into(ch, ws, out),
    );
}

/// Decodes a packed batch of `results.len()` frames in parallel across
/// preallocated `workspaces` using `rayon::join` divide-and-conquer.
///
/// Produces bit-identical `out_u` and `results` to [`decode_scl_batch_into`],
/// including best-effort [`Outcome::Tentative`] rank-0 fallback when `PostList`
/// CRC misses across all surviving candidates, preserves per-frame
/// transactionality on `EmptySupport`, and performs zero heap allocations once
/// Rayon's thread pool is initialized.
///
/// # Panics
///
/// Panics upfront under the same conditions as [`decode_scl_batch_into`].
#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
#[track_caller]
pub fn decode_scl_batch_par_into<L: Llr + Send + Sync, C: PolarPresentation + Sync>(
    decoder: &SclDecoder<'_, C>,
    channels: &[L],
    crc: Option<&CrcPlan>,
    workspaces: &mut BatchSclWorkspaces<L>,
    out_u: &mut [u8],
    results: &mut [Result<Outcome<Report>, Error>],
) {
    let n = validate_scl_batch(
        decoder,
        channels.len(),
        crc,
        workspaces,
        out_u.len(),
        results.len(),
        "decode_scl_batch_par_into",
    );
    if results.is_empty() {
        return;
    }

    let active = choose_active_workers(
        n,
        decoder.list_size(),
        results.len(),
        workspaces.workers(),
        decoder.rule(),
        true,
    );
    par_decode_divide_and_conquer(
        n,
        &mut workspaces.slots[..active],
        channels,
        out_u,
        results,
        &|ch, ws, out| match crc {
            Some(plan) => decoder.decode_crc_into(ch, plan, ws, out),
            None => decoder.decode_into(ch, ws, out),
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::{Constraint, PolarCode};
    use crate::construction::from_frozen_mask;
    use crate::crc::{Crc, CrcPolicy, InputInterleaver};
    use crate::decode::OuterCheckStatus;
    use crate::encode::Encoder;
    use alloc::{format, vec, vec::Vec};
    use sc_engine::Traversal;

    fn make_post_list_setup() -> (PolarCode, CrcPlan) {
        let crc4 = Crc::custom(4, 0b10011, false, 0).unwrap();
        let ilv = InputInterleaver::identity(6).unwrap();
        let plan = CrcPlan::new(crc4, ilv, CrcPolicy::PostList).unwrap();
        let frozen =
            from_frozen_mask(&[true, true, false, false, false, false, false, false]).unwrap();
        let code = PolarCode::from_frozen_set(&frozen).unwrap();
        (code, plan)
    }

    fn make_mixed_scl_batch_inputs(code: &PolarCode, plan: &CrcPlan, frames: usize) -> Vec<f32> {
        let mut crc_ws = plan.workspace().unwrap();
        let enc = Encoder::new(code);
        let mut enc_ws = enc.workspace().unwrap();
        let mut channels = Vec::with_capacity(frames * 8);

        for f in 0..frames {
            match f % 4 {
                0 => {
                    // Valid codeword, passes CRC cleanly.
                    let payload = [(f & 1) as u8, ((f >> 1) & 1) as u8];
                    let mut msg_k = [0u8; 6];
                    plan.encode_into(&payload, &mut msg_k, &mut crc_ws).unwrap();
                    let mut x = [0u8; 8];
                    enc.encode_bits_into(&msg_k, &mut x, &mut enc_ws).unwrap();
                    for &b in &x {
                        channels.push(if b == 0 { 8.0 } else { -8.0 });
                    }
                }
                1 => {
                    // Flipped {0, 2}: passes CRC at rank > 0.
                    let mut msg_k = [0u8; 6];
                    plan.encode_into(&[1, 0], &mut msg_k, &mut crc_ws).unwrap();
                    let mut x = [0u8; 8];
                    enc.encode_bits_into(&msg_k, &mut x, &mut enc_ws).unwrap();
                    for (i, &b) in x.iter().enumerate() {
                        let base = if b == 0 { 10.0 } else { -10.0 };
                        channels.push(if i == 0 || i == 2 { -0.2 * base } else { base });
                    }
                }
                2 => {
                    // All -10: best 4 survivors fail CRC -> Tentative fallback.
                    channels.extend_from_slice(&[-10.0f32; 8]);
                }
                _ => {
                    // EmptySupport sentinel conflict: x = [1, 0, 0, 0, 0, 0, 0, 0] forces u_0 = 1,
                    // violating FrozenZero at coordinate 0.
                    channels.extend_from_slice(&[
                        f32::NEG_INFINITY,
                        f32::INFINITY,
                        f32::INFINITY,
                        f32::INFINITY,
                        f32::INFINITY,
                        f32::INFINITY,
                        f32::INFINITY,
                        f32::INFINITY,
                    ]);
                }
            }
        }
        channels
    }

    #[test]
    fn batch_workspaces_construction_reset_and_empty_batches() {
        let code = PolarCode::from_constraints(
            4,
            &[
                Constraint::FrozenZero,
                Constraint::Free,
                Constraint::Free,
                Constraint::Free,
            ],
        )
        .unwrap();
        let sc_dec = ScDecoder::new(&code, Rule::MinSum, Traversal::Fast).unwrap();
        let scl_dec = SclDecoder::new(&code, 4, Rule::MinSum, Traversal::Fast).unwrap();

        let sc_exact = ScDecoder::new(&code, Rule::Exact, Traversal::Canonical).unwrap();
        assert_eq!(
            BatchScWorkspaces::<i8>::new(&sc_exact, 0).unwrap_err(),
            Error::Engine(sc_engine::Error::UnsupportedRule)
        );
        let scl_exact = SclDecoder::new(&code, 2, Rule::Exact, Traversal::Canonical).unwrap();
        assert_eq!(
            BatchSclWorkspaces::<i16>::new(&scl_exact, 0).unwrap_err(),
            Error::Engine(sc_engine::Error::UnsupportedRule)
        );

        let mut sc_empty = BatchScWorkspaces::<f32>::new(&sc_dec, 0).unwrap();
        assert_eq!(sc_empty.workers(), 0);
        assert!(sc_empty.is_empty());
        assert!(!format!("{sc_empty:?}").is_empty());
        decode_sc_batch_into(&sc_dec, &[], &mut sc_empty, &mut [], &mut []);

        let mut scl_empty = BatchSclWorkspaces::<f32>::new(&scl_dec, 0).unwrap();
        assert_eq!(scl_empty.workers(), 0);
        assert!(scl_empty.is_empty());
        assert!(!format!("{scl_empty:?}").is_empty());
        decode_scl_batch_into(&scl_dec, &[], None, &mut scl_empty, &mut [], &mut []);

        let mut sc_ws = BatchScWorkspaces::<f32>::new(&sc_dec, 2).unwrap();
        assert_eq!(sc_ws.workers(), 2);
        assert!(!sc_ws.is_empty());
        let cloned_sc = sc_ws.clone();
        assert_eq!(cloned_sc.workers(), 2);
        sc_ws.reset();

        let mut scl_ws = BatchSclWorkspaces::<f32>::new(&scl_dec, 2).unwrap();
        assert_eq!(scl_ws.workers(), 2);
        assert!(!scl_ws.is_empty());
        scl_ws.reset();
    }

    #[test]
    fn sequential_sc_and_scl_batches_are_transactional() {
        let (code, plan) = make_post_list_setup();
        let sc_dec = ScDecoder::new(&code, Rule::MinSum, Traversal::Fast).unwrap();
        let scl_dec = SclDecoder::new(&code, 4, Rule::MinSum, Traversal::Fast).unwrap();

        let mut sc_ws = BatchScWorkspaces::<f32>::new(&sc_dec, 2).unwrap();
        let mut scl_ws = BatchSclWorkspaces::<f32>::new(&scl_dec, 2).unwrap();

        let channels = make_mixed_scl_batch_inputs(&code, &plan, 4);
        let dummy_err = || Err(Error::InvalidBit { index: 0, value: 9 });

        let mut sc_out = vec![0xA5u8; 32];
        let mut sc_res = vec![dummy_err(); 4];
        decode_sc_batch_into(&sc_dec, &channels, &mut sc_ws, &mut sc_out, &mut sc_res);
        assert!(sc_res[0].as_ref().unwrap().is_verified());
        assert!(sc_res[1].as_ref().unwrap().is_verified());
        assert!(sc_res[2].as_ref().unwrap().is_verified());
        assert!(matches!(
            sc_res[3],
            Err(Error::Engine(sc_engine::Error::EmptySupport { .. }))
        ));
        assert_eq!(&sc_out[24..32], &[0xA5u8; 8]);
        sc_ws.reset();

        let mut scl_plain_out = vec![0x5Au8; 32];
        let mut scl_plain_res = vec![dummy_err(); 4];
        decode_scl_batch_into(
            &scl_dec,
            &channels,
            None,
            &mut scl_ws,
            &mut scl_plain_out,
            &mut scl_plain_res,
        );
        assert_eq!(
            scl_plain_res[0].as_ref().unwrap().report().outer_check,
            OuterCheckStatus::NotRequested
        );
        assert!(matches!(
            scl_plain_res[3],
            Err(Error::Engine(sc_engine::Error::EmptySupport { .. }))
        ));
        assert_eq!(&scl_plain_out[24..32], &[0x5Au8; 8]);

        let mut scl_crc_out = vec![0x3Cu8; 32];
        let mut scl_crc_res = vec![dummy_err(); 4];
        decode_scl_batch_into(
            &scl_dec,
            &channels,
            Some(&plan),
            &mut scl_ws,
            &mut scl_crc_out,
            &mut scl_crc_res,
        );
        let r0 = scl_crc_res[0].as_ref().unwrap();
        assert!(r0.is_verified());
        assert_eq!(r0.report().outer_check, OuterCheckStatus::Passed);

        let r1 = scl_crc_res[1].as_ref().unwrap();
        assert!(r1.is_verified());
        assert_eq!(r1.report().outer_check, OuterCheckStatus::Passed);
        assert!(r1.report().selected_rank > 0);

        let r2 = scl_crc_res[2].as_ref().unwrap();
        assert!(!r2.is_verified());
        assert_eq!(r2.report().outer_check, OuterCheckStatus::Failed);
        assert_eq!(r2.report().selected_rank, 0);
        assert_eq!(&scl_crc_out[16..24], &[0, 0, 0, 0, 0, 0, 0, 1]);

        assert!(matches!(
            scl_crc_res[3],
            Err(Error::Engine(sc_engine::Error::EmptySupport { .. }))
        ));
        assert_eq!(&scl_crc_out[24..32], &[0x3Cu8; 8]);
        scl_ws.reset();

        // CausalAffine batch path.
        let mut mask_16 = [false; 16];
        mask_16[..4].fill(true);
        let frozen_16 = from_frozen_mask(&mask_16).unwrap();
        let causal_plan = CrcPlan::new(
            Crc::crc6(),
            InputInterleaver::identity(12).unwrap(),
            CrcPolicy::CausalAffine,
        )
        .unwrap();
        let causal_constraints = causal_plan.to_causal_constraints(&frozen_16).unwrap();
        let causal_code = PolarCode::from_constraints(16, &causal_constraints).unwrap();
        let causal_dec = SclDecoder::new(&causal_code, 4, Rule::MinSum, Traversal::Fast).unwrap();
        let mut causal_ws = BatchSclWorkspaces::<i8>::new(&causal_dec, 1).unwrap();
        let causal_enc = Encoder::new(&causal_code);
        let mut causal_enc_ws = causal_enc.workspace().unwrap();
        let mut x16 = [0u8; 16];
        causal_enc
            .encode_bits_into(&[1, 0, 1, 1, 0, 1], &mut x16, &mut causal_enc_ws)
            .unwrap();
        let mut u16 = [0u8; 16];
        causal_enc
            .encode_u_into(&[1, 0, 1, 1, 0, 1], &mut u16)
            .unwrap();
        let ch_i8: Vec<i8> = x16
            .iter()
            .map(|&b| if b == 0 { 10i8 } else { -10i8 })
            .collect();
        let mut out_c = [0u8; 16];
        let mut res_c = [Err(Error::InvalidBit { index: 0, value: 9 })];
        decode_scl_batch_into(
            &causal_dec,
            &ch_i8,
            Some(&causal_plan),
            &mut causal_ws,
            &mut out_c,
            &mut res_c,
        );
        let rc = res_c[0].as_ref().unwrap();
        assert!(rc.is_verified());
        assert_eq!(rc.report().outer_check, OuterCheckStatus::CausalConstrained);
        assert_eq!(out_c, u16);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn parallel_sc_and_scl_batches_match_sequential_across_worker_ratios() {
        let (code, plan) = make_post_list_setup();
        let sc_dec = ScDecoder::new(&code, Rule::MinSum, Traversal::Fast).unwrap();
        let scl_dec = SclDecoder::new(&code, 4, Rule::MinSum, Traversal::Fast).unwrap();

        let mut sc_empty = BatchScWorkspaces::<f32>::new(&sc_dec, 0).unwrap();
        decode_sc_batch_par_into(&sc_dec, &[], &mut sc_empty, &mut [], &mut []);
        let mut scl_empty = BatchSclWorkspaces::<f32>::new(&scl_dec, 0).unwrap();
        decode_scl_batch_par_into(&scl_dec, &[], Some(&plan), &mut scl_empty, &mut [], &mut []);

        let dummy_err = || Err(Error::InvalidBit { index: 0, value: 9 });

        for (frames, workers) in [(1usize, 1usize), (3, 8), (4, 4), (19, 4)] {
            let channels = make_mixed_scl_batch_inputs(&code, &plan, frames);

            let mut sc_ws_seq = BatchScWorkspaces::<f32>::new(&sc_dec, 1).unwrap();
            let mut sc_ws_par = BatchScWorkspaces::<f32>::new(&sc_dec, workers).unwrap();
            let mut out_sc_seq = vec![0xA5u8; frames * 8];
            let mut out_sc_par = vec![0xA5u8; frames * 8];
            let mut res_sc_seq = vec![dummy_err(); frames];
            let mut res_sc_par = vec![dummy_err(); frames];

            decode_sc_batch_into(
                &sc_dec,
                &channels,
                &mut sc_ws_seq,
                &mut out_sc_seq,
                &mut res_sc_seq,
            );
            decode_sc_batch_par_into(
                &sc_dec,
                &channels,
                &mut sc_ws_par,
                &mut out_sc_par,
                &mut res_sc_par,
            );
            assert_eq!(out_sc_seq, out_sc_par);
            assert_eq!(res_sc_seq, res_sc_par);

            let mut scl_ws_seq = BatchSclWorkspaces::<f32>::new(&scl_dec, 1).unwrap();
            let mut scl_ws_par = BatchSclWorkspaces::<f32>::new(&scl_dec, workers).unwrap();
            for crc_opt in [None, Some(&plan)] {
                let mut out_scl_seq = vec![0x5Au8; frames * 8];
                let mut out_scl_par = vec![0x5Au8; frames * 8];
                let mut res_scl_seq = vec![dummy_err(); frames];
                let mut res_scl_par = vec![dummy_err(); frames];

                decode_scl_batch_into(
                    &scl_dec,
                    &channels,
                    crc_opt,
                    &mut scl_ws_seq,
                    &mut out_scl_seq,
                    &mut res_scl_seq,
                );
                decode_scl_batch_par_into(
                    &scl_dec,
                    &channels,
                    crc_opt,
                    &mut scl_ws_par,
                    &mut out_scl_par,
                    &mut res_scl_par,
                );
                assert_eq!(out_scl_seq, out_scl_par);
                assert_eq!(res_scl_seq, res_scl_par);
            }
        }

        // Exercise dynamic chunk partitioning above threshold and verify bit-exactness.
        let big_code =
            PolarCode::from_constraints(256, &[const { Constraint::Free }; 256]).unwrap();
        let big_sc = ScDecoder::new(&big_code, Rule::MinSum, Traversal::Fast).unwrap();
        let big_scl = SclDecoder::new(&big_code, 4, Rule::MinSum, Traversal::Fast).unwrap();
        let big_frames = 16usize;
        let big_ch = vec![4i8; big_frames * 256];
        let mut big_sc_seq_ws = BatchScWorkspaces::<i8>::new(&big_sc, 1).unwrap();
        let mut big_sc_par_ws = BatchScWorkspaces::<i8>::new(&big_sc, 4).unwrap();
        let mut big_out_seq = vec![0u8; big_frames * 256];
        let mut big_out_par = vec![0u8; big_frames * 256];
        let mut big_res_seq = vec![dummy_err(); big_frames];
        let mut big_res_par = vec![dummy_err(); big_frames];
        decode_sc_batch_into(
            &big_sc,
            &big_ch,
            &mut big_sc_seq_ws,
            &mut big_out_seq,
            &mut big_res_seq,
        );
        decode_sc_batch_par_into(
            &big_sc,
            &big_ch,
            &mut big_sc_par_ws,
            &mut big_out_par,
            &mut big_res_par,
        );
        assert_eq!(big_out_seq, big_out_par);
        assert_eq!(big_res_seq, big_res_par);

        let mut big_scl_seq_ws = BatchSclWorkspaces::<i8>::new(&big_scl, 1).unwrap();
        let mut big_scl_par_ws = BatchSclWorkspaces::<i8>::new(&big_scl, 4).unwrap();
        decode_scl_batch_into(
            &big_scl,
            &big_ch,
            None,
            &mut big_scl_seq_ws,
            &mut big_out_seq,
            &mut big_res_seq,
        );
        decode_scl_batch_par_into(
            &big_scl,
            &big_ch,
            None,
            &mut big_scl_par_ws,
            &mut big_out_par,
            &mut big_res_par,
        );
        assert_eq!(big_out_seq, big_out_par);
        assert_eq!(big_res_seq, big_res_par);

        assert_eq!(choose_active_workers(8, 1, 8, 4, Rule::MinSum, false), 1);
        assert!(choose_active_workers(256, 1, 64, 8, Rule::MinSum, false) >= 1);
        assert!(choose_active_workers(256, 4, 64, 8, Rule::MinSum, true) >= 1);
        assert!(
            choose_active_workers(256, 1, 64, 8, Rule::Exact, false)
                >= choose_active_workers(256, 1, 64, 8, Rule::MinSum, false)
        );
    }

    #[test]
    #[should_panic(
        expected = "decode_sc_batch_into: BatchScWorkspaces must contain at least 1 worker"
    )]
    fn sc_batch_panics_on_zero_workers_for_non_empty() {
        let code = PolarCode::from_constraints(4, &[const { Constraint::Free }; 4]).unwrap();
        let dec = ScDecoder::new(&code, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws = BatchScWorkspaces::<i8>::new(&dec, 0).unwrap();
        let mut out = [0u8; 4];
        let mut res = [Err(Error::InvalidBit { index: 0, value: 9 })];
        decode_sc_batch_into(&dec, &[1i8; 4], &mut ws, &mut out, &mut res);
    }

    #[test]
    #[should_panic(
        expected = "decode_scl_batch_into: BatchSclWorkspaces must contain at least 1 worker"
    )]
    fn scl_batch_panics_on_zero_workers_for_non_empty() {
        let code = PolarCode::from_constraints(4, &[const { Constraint::Free }; 4]).unwrap();
        let dec = SclDecoder::new(&code, 2, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws = BatchSclWorkspaces::<i8>::new(&dec, 0).unwrap();
        let mut out = [0u8; 4];
        let mut res = [Err(Error::InvalidBit { index: 0, value: 9 })];
        decode_scl_batch_into(&dec, &[1i8; 4], None, &mut ws, &mut out, &mut res);
    }

    #[test]
    #[should_panic(
        expected = "decode_sc_batch_into: channels length 3 does not match frames * N (1 * 4)"
    )]
    fn sc_batch_panics_on_channels_len_mismatch() {
        let code = PolarCode::from_constraints(4, &[const { Constraint::Free }; 4]).unwrap();
        let dec = ScDecoder::new(&code, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws = BatchScWorkspaces::<i8>::new(&dec, 1).unwrap();
        let mut out = [0u8; 4];
        let mut res = [Err(Error::InvalidBit { index: 0, value: 9 })];
        decode_sc_batch_into(&dec, &[1i8; 3], &mut ws, &mut out, &mut res);
    }

    #[test]
    #[should_panic(
        expected = "decode_scl_batch_into: PostList CRC coded length 6 does not match code dimension 4"
    )]
    fn scl_batch_panics_on_crc_mismatch_even_when_empty() {
        let code = PolarCode::from_constraints(4, &[const { Constraint::Free }; 4]).unwrap();
        let dec = SclDecoder::new(&code, 2, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws = BatchSclWorkspaces::<i8>::new(&dec, 1).unwrap();
        let plan = CrcPlan::new(
            Crc::crc6(),
            InputInterleaver::identity(6).unwrap(),
            CrcPolicy::PostList,
        )
        .unwrap();
        decode_scl_batch_into(&dec, &[], Some(&plan), &mut ws, &mut [], &mut []);
    }

    #[cfg(feature = "parallel")]
    #[test]
    #[should_panic(
        expected = "decode_scl_batch_par_into: BatchSclWorkspaces must contain at least 1 worker"
    )]
    fn scl_par_batch_panics_on_zero_workers_for_non_empty() {
        let code = PolarCode::from_constraints(4, &[const { Constraint::Free }; 4]).unwrap();
        let dec = SclDecoder::new(&code, 2, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws = BatchSclWorkspaces::<i8>::new(&dec, 0).unwrap();
        let mut out = [0u8; 4];
        let mut res = [Err(Error::InvalidBit { index: 0, value: 9 })];
        decode_scl_batch_par_into(&dec, &[1i8; 4], None, &mut ws, &mut out, &mut res);
    }
}
