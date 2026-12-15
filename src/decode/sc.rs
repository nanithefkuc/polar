use super::outcome::{Outcome, OuterCheckStatus, Report};
use crate::code::{PolarCode, PolarPresentation};
use crate::error::Error;
use crate::precode::Pac;
use core::fmt;
use sc_engine::{Rule, Traversal};
use softmetric::llr::Llr;

/// Preallocated reusable workspace for [`ScDecoder`].
///
/// Created via [`ScDecoder::workspace`] and reusable across any polar code
/// presentation with matching block length `N`, update [`Rule`], and channel LLR
/// representation `L`.
pub struct ScWorkspace<L> {
    pub(crate) engine: sc_engine::sc::ScWorkspace<L>,
    pub(crate) len: usize,
    pub(crate) rule: Rule,
    pub(crate) pac_degree: Option<usize>,
    pub(crate) has_output: bool,
}

impl<L> ScWorkspace<L> {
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

    /// Decoded transform-input vector `u_hat` (`N` bytes in `{0, 1}`) from the
    /// most recent successful decode, or `None` before decoding, after
    /// [`Self::reset`], or after an `EmptySupport` failure.
    #[inline]
    #[must_use]
    pub fn u_hat(&self) -> Option<&[u8]> {
        if self.has_output {
            self.engine.u_hat()
        } else {
            None
        }
    }

    /// Decoded polar codeword `x_hat = u_hat * G_N` (`N` bytes in `{0, 1}`) from
    /// the most recent successful decode, or `None` before decoding, after
    /// [`Self::reset`], or after an `EmptySupport` failure.
    #[inline]
    #[must_use]
    pub fn x_hat(&self) -> Option<&[u8]> {
        if self.has_output {
            self.engine.x_hat()
        } else {
            None
        }
    }

    /// Clears the recorded decoded output state while retaining all allocated buffers.
    #[inline]
    pub fn reset(&mut self) {
        self.has_output = false;
    }

    #[inline]
    #[track_caller]
    pub(crate) fn assert_compatible(&self, expected_len: usize, expected_rule: Rule, op: &str) {
        assert_eq!(
            self.len, expected_len,
            "{op}: workspace length {} does not match code length {expected_len}",
            self.len
        );
        assert_eq!(
            self.rule, expected_rule,
            "{op}: workspace rule {:?} does not match decoder rule {:?}",
            self.rule, expected_rule
        );
    }
}

impl<L> Clone for ScWorkspace<L> {
    fn clone(&self) -> Self {
        Self {
            engine: self.engine.clone(),
            len: self.len,
            rule: self.rule,
            pac_degree: self.pac_degree,
            has_output: self.has_output,
        }
    }
}

impl<L> fmt::Debug for ScWorkspace<L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScWorkspace")
            .field("len", &self.len)
            .field("rule", &self.rule)
            .field("pac_degree", &self.pac_degree)
            .field("has_output", &self.has_output)
            .finish_non_exhaustive()
    }
}

/// Single-path Successive Cancellation (SC and Fast-SSC) decoder bound to a polar
/// code presentation.
///
/// Defaults to [`PolarCode`] (`ScDecoder<'c>`) and also supports
/// [`AffineCode`](crate::code::AffineCode) via [`ScDecoder::new`].
pub struct ScDecoder<'c, C: PolarPresentation = PolarCode> {
    code: &'c C,
    engine: sc_engine::sc::ScDecoder<'c>,
}

impl<C: PolarPresentation> Clone for ScDecoder<'_, C> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<C: PolarPresentation> Copy for ScDecoder<'_, C> {}

impl<C: PolarPresentation> fmt::Debug for ScDecoder<'_, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let repr = self.code.repr();
        f.debug_struct("ScDecoder")
            .field("length", &repr.len)
            .field("dimension", &repr.dimension())
            .field("rule", &self.engine.rule())
            .field("traversal", &self.engine.traversal())
            .finish_non_exhaustive()
    }
}

impl<C: PolarPresentation + PartialEq> PartialEq for ScDecoder<'_, C> {
    fn eq(&self, other: &Self) -> bool {
        self.code == other.code
            && self.rule() == other.rule()
            && self.traversal() == other.traversal()
    }
}

impl<C: PolarPresentation + Eq> Eq for ScDecoder<'_, C> {}

impl<'c, C: PolarPresentation> ScDecoder<'c, C> {
    /// Creates a single-path SC decoder bound to `code` with update `rule` and
    /// tree `traversal`.
    ///
    /// # Errors
    ///
    /// Forwards any configuration error returned by `sc_engine::sc::ScDecoder::new`.
    /// Note that `Rule::Exact` compatibility with `i8`/`i16` channel types is
    /// validated when allocating [`Self::workspace`].
    pub fn new(code: &'c C, rule: Rule, traversal: Traversal) -> Result<Self, Error> {
        let engine = sc_engine::sc::ScDecoder::new(&code.repr().tree, rule, traversal)?;
        Ok(Self { code, engine })
    }

    /// Borrows the bound polar code presentation.
    #[inline]
    #[must_use]
    pub const fn code(&self) -> &'c C {
        self.code
    }

    /// Returns the check-node and path-metric update rule.
    #[inline]
    #[must_use]
    pub const fn rule(&self) -> Rule {
        self.engine.rule()
    }

    /// Returns the tree traversal strategy.
    #[inline]
    #[must_use]
    pub const fn traversal(&self) -> Traversal {
        self.engine.traversal()
    }

    /// Allocates a reusable [`ScWorkspace`] for channel LLR representation `L`.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::Engine`] with [`sc_engine::Error::UnsupportedRule`]
    ///   if [`Rule::Exact`] is requested for `i8` or `i16`.
    /// - Returns [`Error::Engine`] with [`sc_engine::Error::GeometryOverflow`]
    ///   or [`sc_engine::Error::ReserveFailed`] if widened bounds overflow or
    ///   workspace reservation fails.
    pub fn workspace<L: Llr>(&self) -> Result<ScWorkspace<L>, Error> {
        let repr = self.code.repr();
        let engine = self.engine.workspace::<L>()?;
        Ok(ScWorkspace {
            engine,
            len: repr.len,
            rule: self.engine.rule(),
            pac_degree: repr.pac.as_ref().map(Pac::degree),
            has_output: false,
        })
    }

    /// Decodes one block of mother-domain channel LLRs `channel` into `out_u`
    /// (`u_hat`, length `N`).
    ///
    /// Validates all slice lengths and workspace compatibility before mutating
    /// `workspace` or `out_u`. On [`sc_engine::Error::EmptySupport`], `out_u`
    /// remains untouched and `workspace.u_hat()` / `workspace.x_hat()` return
    /// `None`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Engine`] with [`sc_engine::Error::EmptySupport`] when
    /// `±INFINITY` hard channel observations conflict with frozen or causal
    /// constraints.
    ///
    /// # Panics
    ///
    /// Panics if `channel.len()` or `out_u.len()` differs from `N`, or if
    /// `workspace` was prepared for a different block length or [`Rule`].
    #[track_caller]
    pub fn decode_into<L: Llr>(
        &self,
        channel: &[L],
        workspace: &mut ScWorkspace<L>,
        out_u: &mut [u8],
    ) -> Result<Outcome<Report>, Error> {
        let n = self.code.repr().len;
        assert_eq!(
            channel.len(),
            n,
            "ScDecoder::decode_into: channel length {} does not match code length {n}",
            channel.len()
        );
        assert_eq!(
            out_u.len(),
            n,
            "ScDecoder::decode_into: out_u length {} does not match code length {n}",
            out_u.len()
        );
        workspace.assert_compatible(n, self.rule(), "ScDecoder::decode_into");
        self.decode_validated_into(channel, workspace, out_u)
    }

    pub(crate) fn decode_validated_into<L: Llr>(
        &self,
        channel: &[L],
        workspace: &mut ScWorkspace<L>,
        out_u: &mut [u8],
    ) -> Result<Outcome<Report>, Error> {
        workspace.has_output = false;
        let report = self
            .engine
            .decode_into(channel, &mut workspace.engine, out_u)?;
        workspace.has_output = true;
        Ok(Outcome::Verified(Report::from_engine(
            report,
            OuterCheckStatus::NotRequested,
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::{AffineCode, Constraint, PolarCode};
    use crate::construction::from_frozen_mask;
    use crate::encode::{Encoder, extract_info_bits_into};
    use crate::precode::{DEFAULT_DEPENDENCY_LIMIT, Pac, ParityChecks};
    use alloc::{format, vec, vec::Vec};

    fn bpsk_llrs<L: Llr>(cw: &[u8], amp: f32) -> Vec<L> {
        cw.iter()
            .map(|&b| L::from_f32(if b == 0 { amp } else { -amp }))
            .collect()
    }

    fn verify_round_trip<C: PolarPresentation>(code: &C, msg: &[u8]) {
        let enc = Encoder::new(code);
        let mut enc_ws = enc.workspace().unwrap();
        let n = code.repr().len;
        let mut x = vec![0u8; n];
        let mut u_expected = vec![0u8; n];
        enc.encode_bits_into(msg, &mut x, &mut enc_ws).unwrap();
        enc.encode_u_into(msg, &mut u_expected).unwrap();

        let dec_c = ScDecoder::new(code, Rule::MinSum, Traversal::Canonical).unwrap();
        let dec_f = ScDecoder::new(code, Rule::MinSum, Traversal::Fast).unwrap();

        let ch_i8 = bpsk_llrs::<i8>(&x, 10.0);
        let ch_i16 = bpsk_llrs::<i16>(&x, 200.0);
        let ch_f32 = bpsk_llrs::<f32>(&x, 6.0);

        let mut ws_ci8 = dec_c.workspace::<i8>().unwrap();
        let mut ws_fi8 = dec_f.workspace::<i8>().unwrap();
        let mut out_c = vec![0u8; n];
        let mut out_f = vec![0u8; n];
        let rc = dec_c.decode_into(&ch_i8, &mut ws_ci8, &mut out_c).unwrap();
        let rf = dec_f.decode_into(&ch_i8, &mut ws_fi8, &mut out_f).unwrap();
        assert_eq!(rc, rf);
        assert!(rc.is_verified());
        assert_eq!(rc.report().outer_check, OuterCheckStatus::NotRequested);
        assert_eq!(out_c, u_expected);
        assert_eq!(out_f, u_expected);
        assert_eq!(ws_fi8.u_hat(), Some(u_expected.as_slice()));
        assert_eq!(ws_fi8.x_hat(), Some(x.as_slice()));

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

        let dec_ex_c = ScDecoder::new(code, Rule::Exact, Traversal::Canonical).unwrap();
        let dec_ex_f = ScDecoder::new(code, Rule::Exact, Traversal::Fast).unwrap();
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
        let r_exc = dec_ex_c
            .decode_into(&ch_f32, &mut ws_exc, &mut out_c)
            .unwrap();
        let r_exf = dec_ex_f
            .decode_into(&ch_f32, &mut ws_exf, &mut out_f)
            .unwrap();
        assert_eq!(out_c, u_expected);
        assert_eq!(out_f, u_expected);
        assert!(r_exc.is_verified());
        assert!(r_exf.is_verified());
    }

    #[test]
    fn sc_decodes_static_pc_pac_affine_and_endpoints() {
        // Static N=8, K=4
        let frozen_8 =
            from_frozen_mask(&[true, true, true, false, true, false, false, false]).unwrap();
        let static_code = PolarCode::from_frozen_set(&frozen_8).unwrap();
        verify_round_trip(&static_code, &[1, 0, 1, 1]);

        // PC-Polar N=16
        let pc = ParityChecks::new_cyclic_5(16, &[5, 7, 9, 10, 12, 13], &[11, 14, 15]).unwrap();
        let pc_code = PolarCode::from_parity_checks(&pc).unwrap();
        verify_round_trip(&pc_code, &[1, 1, 0, 1, 0, 1]);

        // PAC N=16
        let mut mask_16 = [true; 16];
        for idx in [7usize, 11, 13, 14, 15] {
            mask_16[idx] = false;
        }
        let frozen_16 = from_frozen_mask(&mask_16).unwrap();
        let pac = Pac::new(&[1, 0, 1, 1, 0, 1, 1]).unwrap();
        let pac_code = PolarCode::from_pac(&frozen_16, &pac, DEFAULT_DEPENDENCY_LIMIT).unwrap();
        verify_round_trip(&pac_code, &[1, 0, 0, 1, 1]);

        // AffineCode N=8 with FrozenOne + Causal constant=true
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
        verify_round_trip(&affine, &[0, 1, 1, 0]);

        // N=1 endpoints (K=0 and K=1)
        let n1_zero = PolarCode::from_constraints(1, &[Constraint::FrozenZero]).unwrap();
        verify_round_trip(&n1_zero, &[]);
        let n1_free = PolarCode::from_constraints(1, &[Constraint::Free]).unwrap();
        verify_round_trip(&n1_free, &[1]);
    }

    #[test]
    fn sc_workspace_lifecycle_traits_and_empty_support_transactionality() {
        let code = PolarCode::from_constraints(
            4,
            &[
                Constraint::FrozenZero,
                Constraint::FrozenZero,
                Constraint::FrozenZero,
                Constraint::Free,
            ],
        )
        .unwrap();
        let dec = ScDecoder::new(&code, Rule::MinSum, Traversal::Fast).unwrap();
        let dec_copy = dec;
        assert_eq!(dec, dec_copy);
        assert_eq!(dec.code(), &code);
        assert_eq!(dec.rule(), Rule::MinSum);
        assert_eq!(dec.traversal(), Traversal::Fast);
        assert!(!format!("{dec:?}").is_empty());

        let mut ws = dec.workspace::<f32>().unwrap();
        assert_eq!(ws.len(), 4);
        assert!(!ws.is_empty());
        assert_eq!(ws.u_hat(), None);
        assert_eq!(ws.x_hat(), None);
        assert!(!format!("{ws:?}").is_empty());

        let mut out_u = [0xAAu8; 4];
        dec.decode_into(&[-5.0f32, -5.0, -5.0, -5.0], &mut ws, &mut out_u)
            .unwrap();
        assert_eq!(out_u, [0, 0, 0, 1]);
        assert_eq!(ws.u_hat(), Some([0u8, 0, 0, 1].as_slice()));
        assert_eq!(ws.x_hat(), Some([1u8, 1, 1, 1].as_slice()));

        let cloned = ws.clone();
        assert_eq!(cloned.u_hat(), Some([0u8, 0, 0, 1].as_slice()));

        ws.reset();
        assert_eq!(ws.u_hat(), None);
        assert_eq!(ws.x_hat(), None);

        // Re-decode then trigger EmptySupport: out_u untouched and workspace output cleared.
        dec.decode_into(&[5.0f32; 4], &mut ws, &mut out_u).unwrap();
        assert_eq!(ws.u_hat(), Some([0u8; 4].as_slice()));

        let mut sentinel = [0x5Au8; 4];
        let inf_ch = [f32::INFINITY, f32::NEG_INFINITY, 1.0, 1.0];
        let err = dec
            .decode_into(&inf_ch, &mut ws, &mut sentinel)
            .unwrap_err();
        assert!(matches!(
            err,
            Error::Engine(sc_engine::Error::EmptySupport { .. })
        ));
        assert_eq!(sentinel, [0x5Au8; 4]);
        assert_eq!(ws.u_hat(), None);
        assert_eq!(ws.x_hat(), None);
    }

    #[test]
    #[should_panic(
        expected = "ScDecoder::decode_into: channel length 2 does not match code length 4"
    )]
    fn sc_panics_on_channel_len_mismatch() {
        let code = PolarCode::from_constraints(4, &[const { Constraint::Free }; 4]).unwrap();
        let dec = ScDecoder::new(&code, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws = dec.workspace::<i8>().unwrap();
        let mut out = [0u8; 4];
        let _ = dec.decode_into(&[1i8, 2], &mut ws, &mut out);
    }

    #[test]
    #[should_panic(
        expected = "ScDecoder::decode_into: out_u length 2 does not match code length 4"
    )]
    fn sc_panics_on_out_len_mismatch() {
        let code = PolarCode::from_constraints(4, &[const { Constraint::Free }; 4]).unwrap();
        let dec = ScDecoder::new(&code, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws = dec.workspace::<i8>().unwrap();
        let mut out = [0u8; 2];
        let _ = dec.decode_into(&[1i8; 4], &mut ws, &mut out);
    }

    #[test]
    #[should_panic(
        expected = "ScDecoder::decode_into: workspace length 2 does not match code length 4"
    )]
    fn sc_panics_on_workspace_len_mismatch() {
        let c4 = PolarCode::from_constraints(4, &[const { Constraint::Free }; 4]).unwrap();
        let c2 = PolarCode::from_constraints(2, &[const { Constraint::Free }; 2]).unwrap();
        let dec4 = ScDecoder::new(&c4, Rule::MinSum, Traversal::Fast).unwrap();
        let dec2 = ScDecoder::new(&c2, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws2 = dec2.workspace::<f32>().unwrap();
        let mut out = [0u8; 4];
        let _ = dec4.decode_into(&[1.0f32; 4], &mut ws2, &mut out);
    }

    #[test]
    #[should_panic(
        expected = "ScDecoder::decode_into: workspace rule Exact does not match decoder rule MinSum"
    )]
    fn sc_panics_on_workspace_rule_mismatch() {
        let code = PolarCode::from_constraints(4, &[const { Constraint::Free }; 4]).unwrap();
        let dec_ms = ScDecoder::new(&code, Rule::MinSum, Traversal::Fast).unwrap();
        let dec_ex = ScDecoder::new(&code, Rule::Exact, Traversal::Canonical).unwrap();
        let mut ws_ex = dec_ex.workspace::<f32>().unwrap();
        let mut out = [0u8; 4];
        let _ = dec_ms.decode_into(&[1.0f32; 4], &mut ws_ex, &mut out);
    }
}
