use super::outcome::{Outcome, OuterCheckStatus, Report};
use crate::alloc_util::alloc_vec_filled;
use crate::code::{PolarCode, PolarPresentation};
use crate::crc::{CrcPlan, CrcPolicy, CrcWorkspace};
use crate::error::Error;
use alloc::vec::Vec;
use core::fmt;
use sc_engine::scl::Candidates;
use sc_engine::{Rule, Traversal};
use softmetric::llr::Llr;

/// Preallocated reusable workspace for [`SclDecoder`].
///
/// Holds `sc-engine` Tal–Vardy list pools together with zero-allocation scratch
/// buffers for post-list CRC-aided SCL (`PostList`) candidate verification.
pub struct SclWorkspace<L: Llr> {
    pub(crate) engine: sc_engine::scl::SclWorkspace<L>,
    pub(crate) len: usize,
    pub(crate) list_size: usize,
    pub(crate) rule: Rule,
    pub(crate) dim: usize,
    pub(crate) needs_dynamic: bool,
    pub(crate) scratch_v: Vec<u8>,
    pub(crate) scratch_k: Vec<u8>,
    pub(crate) crc_ws: CrcWorkspace,
    pub(crate) has_candidates: bool,
    pub(crate) selected_rank: Option<usize>,
}

impl<L: Llr> SclWorkspace<L> {
    /// Block length `N` for which this workspace was prepared.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if this workspace has zero block length.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Configured maximum SCL list size `L`.
    #[inline]
    #[must_use]
    pub const fn list_size(&self) -> usize {
        self.list_size
    }

    /// Iterates over surviving decoded candidates in ascending `(path_metric, lex_rank)` order.
    ///
    /// Returns an empty iterator before decoding, after [`Self::reset`], or
    /// after an `EmptySupport` failure.
    #[inline]
    #[must_use]
    pub fn candidates(&self) -> Candidates<'_> {
        let mut cands = self.engine.candidates();
        if !self.has_candidates {
            while cands.next().is_some() {}
        }
        cands
    }

    /// Number of surviving candidates retained from the most recent decode.
    #[inline]
    #[must_use]
    pub fn candidate_count(&self) -> usize {
        if self.has_candidates {
            self.engine.candidates().len()
        } else {
            0
        }
    }

    /// Transform-input estimate `u_hat` (`N` bytes in `{0, 1}`) of the selected
    /// candidate committed to `out_u`, or `None` before decoding, after
    /// [`Self::reset`], after `EmptySupport`, or when checked CA-SCL returned `Ok(None)`.
    #[inline]
    #[must_use]
    pub fn u_hat(&self) -> Option<&[u8]> {
        self.selected_rank
            .and_then(|rank| self.candidates().nth(rank).map(|cand| cand.u_hat))
    }

    /// Clears surviving candidate visibility and zeroes internal CA-SCL scratch
    /// buffers while retaining all heap allocations.
    #[inline]
    pub fn reset(&mut self) {
        self.has_candidates = false;
        self.selected_rank = None;
        self.scratch_v.fill(0);
        self.scratch_k.fill(0);
        self.crc_ws.reset();
    }

    #[inline]
    #[track_caller]
    pub(crate) fn assert_compatible(
        &self,
        expected_len: usize,
        expected_list_size: usize,
        expected_rule: Rule,
        expected_needs_dynamic: bool,
        op: &str,
    ) {
        assert_eq!(
            self.len, expected_len,
            "{op}: workspace length {} does not match code length {expected_len}",
            self.len
        );
        assert_eq!(
            self.list_size, expected_list_size,
            "{op}: workspace list size {} does not match decoder list size {expected_list_size}",
            self.list_size
        );
        assert_eq!(
            self.rule, expected_rule,
            "{op}: workspace rule {:?} does not match decoder rule {:?}",
            self.rule, expected_rule
        );
        assert!(
            !expected_needs_dynamic || self.needs_dynamic,
            "{op}: static SclWorkspace cannot decode a dynamic causal code"
        );
    }
}

impl<L: Llr> fmt::Debug for SclWorkspace<L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SclWorkspace")
            .field("len", &self.len)
            .field("list_size", &self.list_size)
            .field("rule", &self.rule)
            .field("dim", &self.dim)
            .field("needs_dynamic", &self.needs_dynamic)
            .field("candidate_count", &self.candidate_count())
            .field("selected_rank", &self.selected_rank)
            .finish_non_exhaustive()
    }
}

/// Bounded Successive Cancellation List (SCL / Fast-SSCL / CA-SCL) decoder bound
/// to a polar code presentation.
///
/// Defaults to [`PolarCode`] (`SclDecoder<'c>`) and also supports
/// [`AffineCode`](crate::code::AffineCode) via [`SclDecoder::new`].
pub struct SclDecoder<'c, C: PolarPresentation = PolarCode> {
    code: &'c C,
    engine: sc_engine::scl::SclDecoder<'c>,
}

impl<C: PolarPresentation> Clone for SclDecoder<'_, C> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<C: PolarPresentation> Copy for SclDecoder<'_, C> {}

impl<C: PolarPresentation> fmt::Debug for SclDecoder<'_, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let repr = self.code.repr();
        f.debug_struct("SclDecoder")
            .field("length", &repr.len)
            .field("dimension", &repr.dimension())
            .field("list_size", &self.engine.list_size())
            .field("rule", &self.engine.rule())
            .field("traversal", &self.engine.traversal())
            .finish_non_exhaustive()
    }
}

impl<C: PolarPresentation + PartialEq> PartialEq for SclDecoder<'_, C> {
    fn eq(&self, other: &Self) -> bool {
        self.code == other.code
            && self.list_size() == other.list_size()
            && self.rule() == other.rule()
            && self.traversal() == other.traversal()
    }
}

impl<C: PolarPresentation + Eq> Eq for SclDecoder<'_, C> {}

impl<'c, C: PolarPresentation> SclDecoder<'c, C> {
    /// Creates an SCL decoder bound to `code` with list size `list_size` (`1..=65535`),
    /// update `rule`, and tree `traversal`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Engine`] with [`sc_engine::Error::InvalidListSize`] if
    /// `list_size == 0` or `list_size > 65535`.
    pub fn new(
        code: &'c C,
        list_size: usize,
        rule: Rule,
        traversal: Traversal,
    ) -> Result<Self, Error> {
        let tree = &code.repr().tree;
        let engine = sc_engine::scl::SclDecoder::new(tree, list_size, rule, traversal)?;
        Ok(Self { code, engine })
    }

    /// Borrows the bound polar code presentation.
    #[inline]
    #[must_use]
    pub const fn code(&self) -> &'c C {
        self.code
    }

    /// Configured maximum list size `L`.
    #[inline]
    #[must_use]
    pub const fn list_size(&self) -> usize {
        self.engine.list_size()
    }

    /// Configured check-node and path-metric update rule.
    #[inline]
    #[must_use]
    pub const fn rule(&self) -> Rule {
        self.engine.rule()
    }

    /// Configured tree traversal strategy.
    #[inline]
    #[must_use]
    pub const fn traversal(&self) -> Traversal {
        self.engine.traversal()
    }

    #[inline]
    pub(crate) fn needs_dynamic(&self) -> bool {
        let repr = self.code.repr();
        repr.tree.has_dynamic() && repr.len > 1
    }

    /// Allocates a reusable [`SclWorkspace`] compatible with this decoder and
    /// channel LLR type `L`.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::Engine`] with [`sc_engine::Error::UnsupportedRule`]
    ///   if [`Rule::Exact`] is requested for `i8` or `i16`.
    /// - Returns [`Error::Engine`] with [`sc_engine::Error::GeometryOverflow`]
    ///   if workspace bounds overflow.
    /// - Returns [`Error::ReserveFailed`] or [`Error::Engine`] with
    ///   [`sc_engine::Error::ReserveFailed`] if fallible heap reservation fails.
    pub fn workspace<L: Llr>(&self) -> Result<SclWorkspace<L>, Error> {
        let repr = self.code.repr();
        let len = repr.len;
        let dim = repr.dimension();
        let needs_dynamic = self.needs_dynamic();
        let engine = self.engine.workspace::<L>()?;
        let scratch_v = alloc_vec_filled(len, 0u8)?;
        let scratch_k = alloc_vec_filled(dim, 0u8)?;
        let crc_ws = CrcWorkspace {
            buf: alloc_vec_filled(dim, 0u8)?,
        };
        Ok(SclWorkspace {
            engine,
            len,
            list_size: self.list_size(),
            rule: self.rule(),
            dim,
            needs_dynamic,
            scratch_v,
            scratch_k,
            crc_ws,
            has_candidates: false,
            selected_rank: None,
        })
    }

    #[track_caller]
    pub(crate) fn assert_crc_compatible(
        &self,
        crc: &CrcPlan,
        workspace_dim: Option<usize>,
        op: &str,
    ) {
        let dim = self.code.repr().free_indices.len();
        match crc.policy() {
            CrcPolicy::PostList => {
                assert_eq!(
                    crc.coded_len(),
                    dim,
                    "{op}: PostList CRC coded length {} does not match code dimension {dim}",
                    crc.coded_len()
                );
                if let Some(ws_dim) = workspace_dim {
                    assert_eq!(
                        ws_dim, dim,
                        "{op}: workspace dimension {ws_dim} does not match code dimension {dim}"
                    );
                }
            }
            CrcPolicy::CausalAffine => {
                assert_eq!(
                    crc.payload_len(),
                    dim,
                    "{op}: CausalAffine CRC payload length {} does not match code dimension {dim}",
                    crc.payload_len()
                );
            }
        }
    }

    #[track_caller]
    fn validate_decode_inputs<L: Llr>(
        &self,
        channel: &[L],
        workspace: &SclWorkspace<L>,
        out_u: &[u8],
        crc: Option<&CrcPlan>,
        op: &str,
    ) {
        let n = self.code.repr().len;
        assert_eq!(
            channel.len(),
            n,
            "{op}: channel length {} does not match code length {n}",
            channel.len()
        );
        assert_eq!(
            out_u.len(),
            n,
            "{op}: out_u length {} does not match code length {n}",
            out_u.len()
        );
        workspace.assert_compatible(n, self.list_size(), self.rule(), self.needs_dynamic(), op);
        if let Some(plan) = crc {
            self.assert_crc_compatible(plan, Some(workspace.dim), op);
        }
    }

    /// Decodes one block of channel LLRs `channel` into `out_u` (`u_hat`, length `N`),
    /// selecting the lowest-metric surviving candidate without outer CRC checking.
    ///
    /// Validates all slice lengths and workspace compatibility upfront before
    /// modifying `workspace` or `out_u`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Engine`] with [`sc_engine::Error::EmptySupport`] if all
    /// surviving paths violate hard `±INFINITY` observations or code constraints,
    /// leaving `out_u` untouched and `workspace.candidates()` empty.
    ///
    /// # Panics
    ///
    /// Panics if `channel.len()` or `out_u.len()` differs from `N`, or if
    /// `workspace` is incompatible with `(N, list_size, rule, needs_dynamic)`.
    #[track_caller]
    pub fn decode_into<L: Llr>(
        &self,
        channel: &[L],
        workspace: &mut SclWorkspace<L>,
        out_u: &mut [u8],
    ) -> Result<Outcome<Report>, Error> {
        self.validate_decode_inputs(channel, workspace, out_u, None, "SclDecoder::decode_into");
        workspace.has_candidates = false;
        workspace.selected_rank = None;

        let report = self
            .engine
            .decode_into(channel, &mut workspace.engine, out_u)?;
        workspace.has_candidates = true;
        workspace.selected_rank = Some(report.selected_rank);
        Ok(Outcome::Verified(Report::from_engine(
            report,
            OuterCheckStatus::NotRequested,
        )))
    }

    #[track_caller]
    fn decode_checked_impl<L: Llr>(
        &self,
        channel: &[L],
        crc: Option<&CrcPlan>,
        workspace: &mut SclWorkspace<L>,
        out_u: &mut [u8],
        op: &str,
    ) -> Result<Option<Report>, Error> {
        self.validate_decode_inputs(channel, workspace, out_u, crc, op);
        workspace.has_candidates = false;
        workspace.selected_rank = None;

        let Some(plan) = crc else {
            let report = self
                .engine
                .decode_into(channel, &mut workspace.engine, out_u)?;
            workspace.has_candidates = true;
            workspace.selected_rank = Some(report.selected_rank);
            return Ok(Some(Report::from_engine(
                report,
                OuterCheckStatus::NotRequested,
            )));
        };

        match plan.policy() {
            CrcPolicy::CausalAffine => {
                let report = self
                    .engine
                    .decode_into(channel, &mut workspace.engine, out_u)?;
                workspace.has_candidates = true;
                workspace.selected_rank = Some(report.selected_rank);
                Ok(Some(Report::from_engine(
                    report,
                    OuterCheckStatus::CausalConstrained,
                )))
            }
            CrcPolicy::PostList => {
                let repr = self.code.repr();
                let engine_ws = &mut workspace.engine;
                let scratch_v = &mut workspace.scratch_v;
                let scratch_k = &mut workspace.scratch_k;
                let crc_ws = &mut workspace.crc_ws;
                let maybe_report =
                    self.engine
                        .decode_with_into(channel, engine_ws, out_u, |cand| {
                            if let Some(pac) = &repr.pac {
                                pac.recover_v_into(cand.u_hat, scratch_v);
                                for (dst, &coord) in scratch_k.iter_mut().zip(&repr.free_indices) {
                                    *dst = scratch_v[coord as usize];
                                }
                            } else {
                                for (dst, &coord) in scratch_k.iter_mut().zip(&repr.free_indices) {
                                    *dst = cand.u_hat[coord as usize];
                                }
                            }
                            plan.verify_interleaved(scratch_k, crc_ws)
                                .expect("u_hat entries are binary")
                        })?;
                workspace.has_candidates = true;
                match maybe_report {
                    Some(report) => {
                        workspace.selected_rank = Some(report.selected_rank);
                        Ok(Some(Report::from_engine(report, OuterCheckStatus::Passed)))
                    }
                    None => Ok(None),
                }
            }
        }
    }

    /// Strict outer-checked decoding for SCL and CA-SCL without fallback.
    ///
    /// - When `crc` is `None`, behaves like [`Self::decode_into`] with
    ///   [`OuterCheckStatus::NotRequested`].
    /// - When `crc` uses [`CrcPolicy::PostList`], selects the lowest-ranked
    ///   surviving candidate whose extracted free bits pass `crc.verify_interleaved`.
    ///   If no surviving candidate passes CRC, leaves `out_u` untouched, retains
    ///   all surviving candidates in `workspace.candidates()`, leaves
    ///   `workspace.u_hat()` as `None`, and returns `Ok(None)`.
    /// - When `crc` uses [`CrcPolicy::CausalAffine`], assumes CRC equations are
    ///   already embedded in `code` and commits rank-0 with
    ///   [`OuterCheckStatus::CausalConstrained`].
    ///
    /// Performs zero heap allocations during execution.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Engine`] with [`sc_engine::Error::EmptySupport`] if no
    /// feasible polar path survives, leaving `out_u` untouched and
    /// `workspace.candidates()` empty.
    ///
    /// # Panics
    ///
    /// Panics upfront (before mutating `workspace` or `out_u`) if `channel.len()`
    /// or `out_u.len()` differs from `N`, if `workspace` is incompatible with
    /// `(N, list_size, rule, needs_dynamic)`, or if `crc` length/workspace
    /// dimension does not match `code`'s free-coordinate count.
    #[track_caller]
    pub fn decode_checked_into<L: Llr>(
        &self,
        channel: &[L],
        crc: Option<&CrcPlan>,
        workspace: &mut SclWorkspace<L>,
        out_u: &mut [u8],
    ) -> Result<Option<Report>, Error> {
        let op = "SclDecoder::decode_checked_into";
        self.decode_checked_impl(channel, crc, workspace, out_u, op)
    }

    /// Best-effort CRC-aided SCL decoding returning [`Outcome::Verified`] or
    /// [`Outcome::Tentative`].
    ///
    /// Uses [`Self::decode_checked_into`] semantics for `Some(crc)`; if a
    /// [`CrcPolicy::PostList`] check fails across every surviving list candidate,
    /// commits the rank-0 best-metric candidate into `out_u` and returns
    /// [`Outcome::Tentative`] with `selected_rank: 0` and
    /// [`OuterCheckStatus::Failed`].
    ///
    /// Performs zero heap allocations during execution.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Engine`] with [`sc_engine::Error::EmptySupport`] if no
    /// feasible polar path survives, leaving `out_u` untouched and
    /// `workspace.candidates()` empty.
    ///
    /// # Panics
    ///
    /// Panics upfront under the same geometry, workspace, and CRC compatibility
    /// preconditions as [`Self::decode_checked_into`].
    #[track_caller]
    pub fn decode_crc_into<L: Llr>(
        &self,
        channel: &[L],
        crc: &CrcPlan,
        workspace: &mut SclWorkspace<L>,
        out_u: &mut [u8],
    ) -> Result<Outcome<Report>, Error> {
        let op = "SclDecoder::decode_crc_into";
        match self.decode_checked_impl(channel, Some(crc), workspace, out_u, op)? {
            Some(report) => Ok(Outcome::Verified(report)),
            None => {
                let surviving_paths = workspace.candidate_count();
                let cand0 = workspace
                    .candidates()
                    .next()
                    .expect("checked decode returning Ok(None) leaves at least one survivor");
                out_u.copy_from_slice(cand0.u_hat);
                let path_metric = cand0.path_metric;
                workspace.selected_rank = Some(0);
                Ok(Outcome::Tentative(Report {
                    surviving_paths,
                    selected_rank: 0,
                    path_metric,
                    outer_check: OuterCheckStatus::Failed,
                }))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::{AffineCode, Constraint, PolarCode};
    use crate::construction::from_frozen_mask;
    use crate::crc::{Crc, InputInterleaver};
    use crate::encode::{Encoder, extract_info_bits_into};
    use crate::precode::{DEFAULT_DEPENDENCY_LIMIT, Pac, ParityChecks};
    use alloc::{format, vec, vec::Vec};

    fn bpsk_llrs<L: Llr>(cw: &[u8], amp: f32) -> Vec<L> {
        cw.iter()
            .map(|&b| L::from_f32(if b == 0 { amp } else { -amp }))
            .collect()
    }

    fn verify_scl_round_trip<C: PolarPresentation>(code: &C, msg: &[u8], list_size: usize) {
        let enc = Encoder::new(code);
        let mut enc_ws = enc.workspace().unwrap();
        let n = code.repr().len;
        let mut x = vec![0u8; n];
        let mut u_expected = vec![0u8; n];
        enc.encode_bits_into(msg, &mut x, &mut enc_ws).unwrap();
        enc.encode_u_into(msg, &mut u_expected).unwrap();

        let dec_c = SclDecoder::new(code, list_size, Rule::MinSum, Traversal::Canonical).unwrap();
        let dec_f = SclDecoder::new(code, list_size, Rule::MinSum, Traversal::Fast).unwrap();

        let ch_i8 = bpsk_llrs::<i8>(&x, 10.0);
        let ch_i16 = bpsk_llrs::<i16>(&x, 250.0);
        let ch_f32 = bpsk_llrs::<f32>(&x, 6.0);

        let mut ws_ci8 = dec_c.workspace::<i8>().unwrap();
        let mut ws_fi8 = dec_f.workspace::<i8>().unwrap();
        let mut out_c = vec![0u8; n];
        let mut out_f = vec![0u8; n];
        let rc = dec_c.decode_into(&ch_i8, &mut ws_ci8, &mut out_c).unwrap();
        let rf = dec_f.decode_into(&ch_i8, &mut ws_fi8, &mut out_f).unwrap();
        assert_eq!(rc, rf);
        assert!(rf.is_verified());
        assert_eq!(rf.report().outer_check, OuterCheckStatus::NotRequested);
        assert_eq!(out_c, u_expected);
        assert_eq!(out_f, u_expected);
        assert_eq!(ws_fi8.u_hat(), Some(u_expected.as_slice()));

        let mut recovered = vec![0u8; msg.len()];
        extract_info_bits_into(code, &out_f, &mut recovered, &mut enc_ws).unwrap();
        assert_eq!(recovered, msg);

        let mut ws_ci16 = dec_c.workspace::<i16>().unwrap();
        let mut ws_fi16 = dec_f.workspace::<i16>().unwrap();
        let rc16 = dec_c
            .decode_into(&ch_i16, &mut ws_ci16, &mut out_c)
            .unwrap();
        let rf16 = dec_f
            .decode_into(&ch_i16, &mut ws_fi16, &mut out_f)
            .unwrap();
        assert_eq!(rc16, rf16);
        assert_eq!(out_f, u_expected);

        let mut ws_cf32 = dec_c.workspace::<f32>().unwrap();
        let mut ws_ff32 = dec_f.workspace::<f32>().unwrap();
        let rcf = dec_c
            .decode_into(&ch_f32, &mut ws_cf32, &mut out_c)
            .unwrap();
        let rff = dec_f
            .decode_into(&ch_f32, &mut ws_ff32, &mut out_f)
            .unwrap();
        assert_eq!(rcf, rff);
        assert_eq!(out_f, u_expected);

        let dec_ex_c = SclDecoder::new(code, list_size, Rule::Exact, Traversal::Canonical).unwrap();
        let dec_ex_f = SclDecoder::new(code, list_size, Rule::Exact, Traversal::Fast).unwrap();
        assert_eq!(
            dec_ex_c.workspace::<i8>().unwrap_err(),
            Error::Engine(sc_engine::Error::UnsupportedRule)
        );
        assert_eq!(
            dec_ex_f.workspace::<i16>().unwrap_err(),
            Error::Engine(sc_engine::Error::UnsupportedRule)
        );
        let mut ws_exc = dec_ex_c.workspace::<f32>().unwrap();
        let mut ws_exf = dec_ex_f.workspace::<f32>().unwrap();
        let ch_f32 = bpsk_llrs::<f32>(&x, 5.0);
        let mut out_c = vec![0u8; n];
        let mut out_f = vec![0u8; n];
        dec_ex_c
            .decode_into(&ch_f32, &mut ws_exc, &mut out_c)
            .unwrap();
        dec_ex_f
            .decode_into(&ch_f32, &mut ws_exf, &mut out_f)
            .unwrap();
        assert_eq!(out_c, u_expected);
        assert_eq!(out_f, u_expected);
    }

    #[test]
    fn scl_constructor_traits_workspace_and_presentations() {
        let frozen_8 =
            from_frozen_mask(&[true, true, true, false, true, false, false, false]).unwrap();
        let static_code = PolarCode::from_frozen_set(&frozen_8).unwrap();

        assert_eq!(
            SclDecoder::new(&static_code, 0, Rule::MinSum, Traversal::Fast).unwrap_err(),
            Error::Engine(sc_engine::Error::InvalidListSize { size: 0 })
        );
        assert_eq!(
            SclDecoder::new(&static_code, 65_536, Rule::MinSum, Traversal::Fast).unwrap_err(),
            Error::Engine(sc_engine::Error::InvalidListSize { size: 65_536 })
        );

        let dec = SclDecoder::new(&static_code, 4, Rule::MinSum, Traversal::Fast).unwrap();
        let dec_copy = dec;
        assert_eq!(dec, dec_copy);
        assert_eq!(dec.code(), &static_code);
        assert_eq!(dec.list_size(), 4);
        assert_eq!(dec.rule(), Rule::MinSum);
        assert_eq!(dec.traversal(), Traversal::Fast);
        assert!(!format!("{dec:?}").is_empty());

        let mut ws = dec.workspace::<f32>().unwrap();
        assert_eq!(ws.len(), 8);
        assert!(!ws.is_empty());
        assert_eq!(ws.list_size(), 4);
        assert_eq!(ws.candidate_count(), 0);
        assert_eq!(ws.candidates().len(), 0);
        assert_eq!(ws.u_hat(), None);
        assert!(!format!("{ws:?}").is_empty());

        let mut out = [0u8; 8];
        let rep = dec
            .decode_checked_into(&[4.0f32; 8], None, &mut ws, &mut out)
            .unwrap()
            .unwrap();
        assert_eq!(rep.outer_check, OuterCheckStatus::NotRequested);
        assert_eq!(ws.candidate_count(), 4);
        assert_eq!(ws.u_hat(), Some(out.as_slice()));

        ws.reset();
        assert_eq!(ws.candidate_count(), 0);
        assert_eq!(ws.candidates().len(), 0);
        assert_eq!(ws.u_hat(), None);

        verify_scl_round_trip(&static_code, &[1, 0, 1, 1], 4);

        let pc = ParityChecks::new_cyclic_5(16, &[5, 7, 9, 10, 12, 13], &[11, 14, 15]).unwrap();
        let pc_code = PolarCode::from_parity_checks(&pc).unwrap();
        verify_scl_round_trip(&pc_code, &[1, 1, 0, 1, 0, 1], 4);

        let mut mask_16 = [true; 16];
        for idx in [7usize, 11, 13, 14, 15] {
            mask_16[idx] = false;
        }
        let frozen_16 = from_frozen_mask(&mask_16).unwrap();
        let pac = Pac::new(&[1, 0, 1, 1, 0, 1, 1]).unwrap();
        let pac_code = PolarCode::from_pac(&frozen_16, &pac, DEFAULT_DEPENDENCY_LIMIT).unwrap();
        verify_scl_round_trip(&pac_code, &[1, 0, 0, 1, 1], 4);

        let affine = AffineCode::from_constraints(
            8,
            &[
                Constraint::FrozenOne,
                Constraint::FrozenZero,
                Constraint::FrozenOne,
                Constraint::Free,
                Constraint::Causal {
                    constant: true,
                    dependencies: vec![0, 3],
                },
                Constraint::Free,
                Constraint::Free,
                Constraint::Free,
            ],
        )
        .unwrap();
        verify_scl_round_trip(&affine, &[0, 1, 1, 0], 4);

        let n1_zero = PolarCode::from_constraints(1, &[Constraint::FrozenZero]).unwrap();
        verify_scl_round_trip(&n1_zero, &[], 2);
        let n1_free = PolarCode::from_constraints(1, &[Constraint::Free]).unwrap();
        verify_scl_round_trip(&n1_free, &[1], 2);
    }

    #[test]
    fn post_list_ca_scl_pass_at_nonzero_rank_miss_and_pac() {
        // N=8, K=6 (frozen {0, 1}), A=2, r=4 CRC-4 (D^4 + D + 1).
        let crc4 = Crc::custom(4, 0b10011, false, 0).unwrap();
        let ilv = InputInterleaver::identity(6).unwrap();
        let plan = CrcPlan::new(crc4, ilv, CrcPolicy::PostList).unwrap();
        let frozen =
            from_frozen_mask(&[true, true, false, false, false, false, false, false]).unwrap();
        let code = PolarCode::from_frozen_set(&frozen).unwrap();

        let mut crc_ws = plan.workspace().unwrap();
        let mut msg_k = [0u8; 6];
        let payload = [1u8, 0];
        plan.encode_into(&payload, &mut msg_k, &mut crc_ws).unwrap();

        let enc = Encoder::new(&code);
        let mut enc_ws = enc.workspace().unwrap();
        let mut x = [0u8; 8];
        let mut u_expected = [0u8; 8];
        enc.encode_bits_into(&msg_k, &mut x, &mut enc_ws).unwrap();
        enc.encode_u_into(&msg_k, &mut u_expected).unwrap();

        // Flip coordinates {0, 2} weakly so rank-0 corresponds to u_expected ^ e_2 (invalid CRC)
        // while true u_expected survives at rank > 0 and passes CRC!
        let mut ch = bpsk_llrs::<f32>(&x, 10.0);
        ch[0] = if x[0] == 0 { -2.0 } else { 2.0 };
        ch[2] = if x[2] == 0 { -2.0 } else { 2.0 };

        let dec = SclDecoder::new(&code, 4, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws = dec.workspace::<f32>().unwrap();
        let mut out_checked = [0u8; 8];
        let rep = dec
            .decode_checked_into(&ch, Some(&plan), &mut ws, &mut out_checked)
            .unwrap()
            .unwrap();
        assert_eq!(rep.outer_check, OuterCheckStatus::Passed);
        assert!(rep.selected_rank > 0);
        assert_eq!(out_checked, u_expected);
        assert_eq!(ws.u_hat(), Some(u_expected.as_slice()));

        let mut out_crc = [0u8; 8];
        let outcome = dec
            .decode_crc_into(&ch, &plan, &mut ws, &mut out_crc)
            .unwrap();
        assert!(outcome.is_verified());
        assert_eq!(outcome.report(), &rep);
        assert_eq!(out_crc, u_expected);

        let mut rec_k = [0u8; 6];
        let mut rec_payload = [0u8; 2];
        extract_info_bits_into(&code, &out_crc, &mut rec_k, &mut enc_ws).unwrap();
        plan.extract_payload_into(&rec_k, &mut rec_payload, &mut crc_ws);
        assert_eq!(rec_payload, payload);

        // Channel centered at x=[1;8] (u=[0,0,0,0,0,0,0,1]): all 4 top candidates fail CRC-4.
        let ch_miss = [-10.0f32; 8];
        let mut out_sentinel = [0x5Au8; 8];
        assert_eq!(
            dec.decode_checked_into(&ch_miss, Some(&plan), &mut ws, &mut out_sentinel)
                .unwrap(),
            None
        );
        assert_eq!(out_sentinel, [0x5Au8; 8]);
        assert_eq!(ws.candidate_count(), 4);
        assert_eq!(ws.u_hat(), None);

        let mut out_tent = [0u8; 8];
        let tent = dec
            .decode_crc_into(&ch_miss, &plan, &mut ws, &mut out_tent)
            .unwrap();
        assert!(!tent.is_verified());
        assert_eq!(tent.report().outer_check, OuterCheckStatus::Failed);
        assert_eq!(tent.report().selected_rank, 0);
        assert_eq!(out_tent, [0, 0, 0, 0, 0, 0, 0, 1]);
        assert_eq!(ws.u_hat(), Some(out_tent.as_slice()));

        // PAC + PostList CA-SCL verifies recover_v_into inside the check closure.
        let pac = Pac::new(&[1, 1]).unwrap();
        let pac_code = PolarCode::from_pac(&frozen, &pac, DEFAULT_DEPENDENCY_LIMIT).unwrap();
        let pac_enc = Encoder::new(&pac_code);
        let mut pac_x = [0u8; 8];
        let mut pac_u = [0u8; 8];
        pac_enc
            .encode_bits_into(&msg_k, &mut pac_x, &mut enc_ws)
            .unwrap();
        pac_enc.encode_u_into(&msg_k, &mut pac_u).unwrap();
        let pac_ch = bpsk_llrs::<i8>(&pac_x, 12.0);
        let pac_dec = SclDecoder::new(&pac_code, 4, Rule::MinSum, Traversal::Fast).unwrap();
        let mut pac_ws = pac_dec.workspace::<i8>().unwrap();
        let mut pac_out = [0u8; 8];
        let pac_outcome = pac_dec
            .decode_crc_into(&pac_ch, &plan, &mut pac_ws, &mut pac_out)
            .unwrap();
        assert!(pac_outcome.is_verified());
        assert_eq!(pac_outcome.report().outer_check, OuterCheckStatus::Passed);
        assert_eq!(pac_out, pac_u);

        // AffineCode + PostList CA-SCL.
        let affine = AffineCode::from_constraints(
            8,
            &[
                Constraint::FrozenOne,
                Constraint::FrozenZero,
                Constraint::Free,
                Constraint::Free,
                Constraint::Free,
                Constraint::Free,
                Constraint::Free,
                Constraint::Free,
            ],
        )
        .unwrap();
        let aff_enc = Encoder::new(&affine);
        let mut aff_x = [0u8; 8];
        let mut aff_u = [0u8; 8];
        aff_enc
            .encode_bits_into(&msg_k, &mut aff_x, &mut enc_ws)
            .unwrap();
        aff_enc.encode_u_into(&msg_k, &mut aff_u).unwrap();
        let aff_ch = bpsk_llrs::<f32>(&aff_x, 8.0);
        let aff_dec = SclDecoder::new(&affine, 4, Rule::Exact, Traversal::Fast).unwrap();
        let mut aff_ws = aff_dec.workspace::<f32>().unwrap();
        let mut aff_out = [0u8; 8];
        let aff_r = aff_dec
            .decode_crc_into(&aff_ch, &plan, &mut aff_ws, &mut aff_out)
            .unwrap();
        assert!(aff_r.is_verified());
        assert_eq!(aff_out, aff_u);
    }

    #[test]
    fn causal_affine_crc_and_empty_support_transactionality() {
        // N=16, K_coded=12, A=6, r=6 CausalAffine
        let mut mask_16 = [false; 16];
        mask_16[..4].fill(true);
        let frozen_16 = from_frozen_mask(&mask_16).unwrap();
        let plan = CrcPlan::new(
            Crc::crc6(),
            InputInterleaver::identity(12).unwrap(),
            CrcPolicy::CausalAffine,
        )
        .unwrap();
        let constraints = plan.to_causal_constraints(&frozen_16).unwrap();
        let code = PolarCode::from_constraints(16, &constraints).unwrap();

        let payload = [1u8, 0, 1, 1, 0, 1];
        let enc = Encoder::new(&code);
        let mut enc_ws = enc.workspace().unwrap();
        let mut x = [0u8; 16];
        let mut u_expected = [0u8; 16];
        enc.encode_bits_into(&payload, &mut x, &mut enc_ws).unwrap();
        enc.encode_u_into(&payload, &mut u_expected).unwrap();

        let ch = bpsk_llrs::<f32>(&x, 5.0);
        let dec = SclDecoder::new(&code, 4, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws = dec.workspace::<f32>().unwrap();
        let mut out = [0u8; 16];
        let rep = dec
            .decode_checked_into(&ch, Some(&plan), &mut ws, &mut out)
            .unwrap()
            .unwrap();
        assert_eq!(rep.outer_check, OuterCheckStatus::CausalConstrained);
        assert_eq!(out, u_expected);

        let crc_outc = dec.decode_crc_into(&ch, &plan, &mut ws, &mut out).unwrap();
        assert!(crc_outc.is_verified());
        assert_eq!(
            crc_outc.report().outer_check,
            OuterCheckStatus::CausalConstrained
        );

        // DCI AffineCode with CausalAffine CRC-24C
        let mut mask_32 = [false; 32];
        mask_32[..2].fill(true);
        let frozen_32 = from_frozen_mask(&mask_32).unwrap();
        let dci_plan = CrcPlan::new(
            Crc::crc24c_dci(0xBEEF),
            InputInterleaver::identity(30).unwrap(),
            CrcPolicy::CausalAffine,
        )
        .unwrap();
        let dci_constraints = dci_plan.to_causal_constraints(&frozen_32).unwrap();
        let dci_code = AffineCode::from_constraints(32, &dci_constraints).unwrap();
        let dci_enc = Encoder::new(&dci_code);
        let mut dci_enc_ws = dci_enc.workspace().unwrap();
        let mut dci_x = [0u8; 32];
        let mut dci_u = [0u8; 32];
        dci_enc
            .encode_bits_into(&payload, &mut dci_x, &mut dci_enc_ws)
            .unwrap();
        dci_enc.encode_u_into(&payload, &mut dci_u).unwrap();
        let dci_dec = SclDecoder::new(&dci_code, 4, Rule::MinSum, Traversal::Fast).unwrap();
        let mut dci_ws = dci_dec.workspace::<f32>().unwrap();
        let mut dci_out = [0u8; 32];
        let dci_ch = bpsk_llrs::<f32>(&dci_x, 6.0);
        let dci_res = dci_dec
            .decode_crc_into(&dci_ch, &dci_plan, &mut dci_ws, &mut dci_out)
            .unwrap();
        assert!(dci_res.is_verified());
        assert_eq!(
            dci_res.report().outer_check,
            OuterCheckStatus::CausalConstrained
        );
        assert_eq!(dci_out, dci_u);

        // EmptySupport leaves out_u untouched and clears candidates across all entry points.
        let mut bad_ch = [1.0f32; 16];
        bad_ch.fill(f32::NEG_INFINITY);
        let mut sentinel = [0xAAu8; 16];
        assert!(matches!(
            dec.decode_into(&bad_ch, &mut ws, &mut sentinel),
            Err(Error::Engine(sc_engine::Error::EmptySupport { .. }))
        ));
        assert_eq!(sentinel, [0xAAu8; 16]);
        assert_eq!(ws.candidate_count(), 0);
        assert_eq!(ws.u_hat(), None);

        assert!(matches!(
            dec.decode_crc_into(&bad_ch, &plan, &mut ws, &mut sentinel),
            Err(Error::Engine(sc_engine::Error::EmptySupport { .. }))
        ));
        assert_eq!(sentinel, [0xAAu8; 16]);
        assert_eq!(ws.candidate_count(), 0);
    }

    #[test]
    #[should_panic(
        expected = "SclDecoder::decode_into: channel length 2 does not match code length 4"
    )]
    fn scl_panics_on_channel_len() {
        let code = PolarCode::from_constraints(4, &[const { Constraint::Free }; 4]).unwrap();
        let dec = SclDecoder::new(&code, 2, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws = dec.workspace::<i8>().unwrap();
        let mut out = [0u8; 4];
        let _ = dec.decode_into(&[1i8; 2], &mut ws, &mut out);
    }

    #[test]
    #[should_panic(
        expected = "SclDecoder::decode_into: workspace list size 2 does not match decoder list size 4"
    )]
    fn scl_panics_on_list_size_mismatch() {
        let code = PolarCode::from_constraints(4, &[const { Constraint::Free }; 4]).unwrap();
        let dec2 = SclDecoder::new(&code, 2, Rule::MinSum, Traversal::Fast).unwrap();
        let dec4 = SclDecoder::new(&code, 4, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws2 = dec2.workspace::<i8>().unwrap();
        let mut out = [0u8; 4];
        let _ = dec4.decode_into(&[1i8; 4], &mut ws2, &mut out);
    }

    #[test]
    #[should_panic(
        expected = "SclDecoder::decode_into: static SclWorkspace cannot decode a dynamic causal code"
    )]
    fn scl_panics_on_static_ws_with_dynamic_code() {
        let static_c = PolarCode::from_constraints(4, &[const { Constraint::Free }; 4]).unwrap();
        let dyn_c = PolarCode::from_constraints(
            4,
            &[
                Constraint::Free,
                Constraint::Causal {
                    constant: false,
                    dependencies: vec![0],
                },
                Constraint::Free,
                Constraint::Free,
            ],
        )
        .unwrap();
        let dec_s = SclDecoder::new(&static_c, 2, Rule::MinSum, Traversal::Fast).unwrap();
        let dec_d = SclDecoder::new(&dyn_c, 2, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws_s = dec_s.workspace::<i8>().unwrap();
        let mut out = [0u8; 4];
        let _ = dec_d.decode_into(&[1i8; 4], &mut ws_s, &mut out);
    }

    #[test]
    #[should_panic(
        expected = "SclDecoder::decode_checked_into: PostList CRC coded length 6 does not match code dimension 4"
    )]
    fn scl_panics_on_post_list_crc_dim_mismatch() {
        let code = PolarCode::from_constraints(4, &[const { Constraint::Free }; 4]).unwrap();
        let dec = SclDecoder::new(&code, 2, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws = dec.workspace::<i8>().unwrap();
        let plan = CrcPlan::new(
            Crc::crc6(),
            InputInterleaver::identity(6).unwrap(),
            CrcPolicy::PostList,
        )
        .unwrap();
        let mut out = [0u8; 4];
        let _ = dec.decode_checked_into(&[1i8; 4], Some(&plan), &mut ws, &mut out);
    }

    #[test]
    #[should_panic(
        expected = "SclDecoder::decode_checked_into: workspace dimension 3 does not match code dimension 6"
    )]
    fn scl_panics_on_post_list_workspace_dim_mismatch() {
        let c3 = PolarCode::from_constraints(
            8,
            &[
                Constraint::FrozenZero,
                Constraint::FrozenZero,
                Constraint::FrozenZero,
                Constraint::FrozenZero,
                Constraint::FrozenZero,
                Constraint::Free,
                Constraint::Free,
                Constraint::Free,
            ],
        )
        .unwrap();
        let c6 = PolarCode::from_constraints(
            8,
            &[
                Constraint::FrozenZero,
                Constraint::FrozenZero,
                Constraint::Free,
                Constraint::Free,
                Constraint::Free,
                Constraint::Free,
                Constraint::Free,
                Constraint::Free,
            ],
        )
        .unwrap();
        let dec3 = SclDecoder::new(&c3, 2, Rule::MinSum, Traversal::Fast).unwrap();
        let dec6 = SclDecoder::new(&c6, 2, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws3 = dec3.workspace::<f32>().unwrap();
        let plan = CrcPlan::new(
            Crc::custom(4, 0b10011, false, 0).unwrap(),
            InputInterleaver::identity(6).unwrap(),
            CrcPolicy::PostList,
        )
        .unwrap();
        let mut out = [0u8; 8];
        let _ = dec6.decode_checked_into(&[1.0f32; 8], Some(&plan), &mut ws3, &mut out);
    }

    #[test]
    #[should_panic(
        expected = "SclDecoder::decode_crc_into: CausalAffine CRC payload length 2 does not match code dimension 4"
    )]
    fn scl_panics_on_causal_affine_payload_mismatch() {
        let code = PolarCode::from_constraints(4, &[const { Constraint::Free }; 4]).unwrap();
        let dec = SclDecoder::new(&code, 2, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws = dec.workspace::<i8>().unwrap();
        let plan = CrcPlan::new(
            Crc::crc6(),
            InputInterleaver::identity(8).unwrap(),
            CrcPolicy::CausalAffine,
        )
        .unwrap();
        let mut out = [0u8; 4];
        let _ = dec.decode_crc_into(&[1i8; 4], &plan, &mut ws, &mut out);
    }
}
