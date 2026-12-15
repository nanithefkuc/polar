//! Prepared 3GPP TS 38.212 single-block NR polar code, CRC, and rate-matching plans.

use crate::alloc_util::{alloc_boxed_filled, try_reserve_vec};
use crate::code::PolarCode;
use crate::construction::from_information_set;
use crate::crc::{CrcPlan, CrcPolicy, CrcWorkspace, InputInterleaver};
use crate::encode::{EncodeWorkspace, Encoder};
use crate::error::Error;
use crate::nr::params::{Parameters, RateMode};
use crate::nr::tables::{Q_1024, SUBBLOCK_P};
use crate::precode::ParityChecks;
use crate::rate::{RatePlan, transmit_bits_into};
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::cmp::Reverse;
use ratematch::interleave::{subblocks, triangular};
use ratematch::schedule::{Schedule, Shortening};

/// Prepared 3GPP TS 38.212 single-block NR polar coding, CRC, and rate-matching plan.
///
/// Bundles validated [`Parameters`], natural-order [`PolarCode`] (CA-Polar or
/// cyclic-5 PC-Polar), [`CrcPlan`] (with downlink `I_IL` interleaver when active),
/// and certified [`RatePlan`] (sub-block interleaver, circular selection, and
/// uplink triangular interleaver `I_BIL` when active).
#[derive(Debug, PartialEq, Eq)]
pub struct NrPlan {
    params: Parameters,
    code: PolarCode,
    crc_plan: CrcPlan,
    rate_plan: RatePlan,
    pc_coords: Box<[u32]>,
    info_coords: Box<[u32]>,
    pre_frozen: Box<[bool]>,
}

fn usize_to_boxed_u32(indices: &[usize]) -> Result<Box<[u32]>, Error> {
    let mut out = try_reserve_vec::<u32>(indices.len())?;
    for &idx in indices {
        #[allow(clippy::cast_possible_truncation)]
        out.push(idx as u32);
    }
    Ok(out.into_boxed_slice())
}

fn select_nr_positions(
    pre_frozen: &[bool],
    k: usize,
    n_pc: usize,
    n_pc_wm: usize,
) -> Result<(Vec<usize>, Vec<usize>), Error> {
    let n = pre_frozen.len();
    let mut reliable = try_reserve_vec::<usize>(n)?;
    for &q in &Q_1024 {
        let coord = usize::from(q);
        if coord < n && !pre_frozen[coord] {
            reliable.push(coord);
        }
    }
    let required = k + n_pc;
    if reliable.len() < required {
        return Err(Error::InsufficientPositions {
            required,
            available: reliable.len(),
        });
    }
    let q_i = &reliable[reliable.len() - required..];

    let mut pc_coords = try_reserve_vec::<usize>(n_pc)?;
    if n_pc > 0 {
        pc_coords.extend_from_slice(&q_i[..n_pc - n_pc_wm]);
        if n_pc_wm > 0 {
            let eligible_wm = &q_i[n_pc..];
            if let Some((_, &best)) = eligible_wm
                .iter()
                .enumerate()
                .min_by_key(|&(rank, &coord)| (coord.count_ones(), Reverse(rank)))
            {
                pc_coords.push(best);
            }
        }
        pc_coords.sort_unstable();
    }

    let mut info_coords = try_reserve_vec::<usize>(k)?;
    for &coord in q_i {
        if !pc_coords.contains(&coord) {
            info_coords.push(coord);
        }
    }
    info_coords.sort_unstable();

    Ok((info_coords, pc_coords))
}

impl NrPlan {
    /// Builds a complete 5G NR coding, CRC, and rate-matching plan from validated
    /// [`Parameters`].
    ///
    /// # Errors
    ///
    /// - Returns [`Error::InsufficientPositions`] if rate-matching pre-freezing
    ///   leaves fewer than `K + n_PC` eligible coordinates.
    /// - Returns [`Error::RateMatch`], [`Error::IncompatibleShortening`],
    ///   [`Error::Engine`], [`Error::InvalidDimension`], [`Error::InvalidRanking`],
    ///   [`Error::DuplicateIndex`], or [`Error::ReserveFailed`] if plan
    ///   construction or shortening certification fails.
    pub fn new(params: Parameters) -> Result<Self, Error> {
        let n = params.mother_len();
        let k = params.coded_len();
        let e = params.tx_len();
        let n_pc = params.pc_count();
        let n_pc_wm = params.pc_wm_count();
        let mode = params.rate_mode();

        let subblock_sched = subblocks(n, &SUBBLOCK_P)?;
        let start = if mode == RateMode::Puncturing {
            n - e
        } else {
            0
        };
        let circ = Schedule::circular(n, start, e, &[])?;
        let mut sched = subblock_sched.then(&circ)?;
        if params.uses_triangular_interleaver() {
            let tri = triangular(e)?;
            sched = sched.then(&tri)?;
        }

        let mut pre_frozen = alloc_boxed_filled(n, false)?;
        let shortening = {
            let j = subblock_sched.tx_to_code();
            match mode {
                RateMode::Repetition => Shortening::new(n, &[])?,
                RateMode::Puncturing => {
                    for &p in &j[..n - e] {
                        pre_frozen[p as usize] = true;
                    }
                    let t = if 4 * e >= 3 * n {
                        (6 * n - 4 * e).div_ceil(8)
                    } else {
                        (9 * n - 4 * e).div_ceil(16)
                    };
                    for slot in pre_frozen.iter_mut().take(t) {
                        *slot = true;
                    }
                    Shortening::new(n, &[])?
                }
                RateMode::Shortening => {
                    let shortened = &j[e..];
                    for &s in shortened {
                        pre_frozen[s as usize] = true;
                    }
                    Shortening::new(n, shortened)?
                }
            }
        };

        let (info_usize, pc_usize) = select_nr_positions(&pre_frozen, k, n_pc, n_pc_wm)?;
        let code = if n_pc > 0 {
            let checks = ParityChecks::new_cyclic_5(n, &info_usize, &pc_usize)?;
            PolarCode::from_parity_checks(&checks)?
        } else {
            let frozen = from_information_set(n, &info_usize)?;
            PolarCode::from_frozen_set(&frozen)?
        };
        let pc_coords = usize_to_boxed_u32(&pc_usize)?;
        let info_coords = usize_to_boxed_u32(&info_usize)?;

        let interleaver = if params.uses_input_interleaver() {
            InputInterleaver::nr_downlink(k)?
        } else {
            InputInterleaver::identity(k)?
        };
        let crc_plan = CrcPlan::new(params.crc(), interleaver, CrcPolicy::PostList)?;
        let rate_plan = RatePlan::new(&code, sched, shortening)?;

        Ok(Self {
            params,
            code,
            crc_plan,
            rate_plan,
            pc_coords,
            info_coords,
            pre_frozen,
        })
    }

    /// Constructs an ordinary TS 38.212 §7.1/§7.3 single-block downlink plan
    /// (`1 <= payload_len <= 140`, unprefixed `CRC-24C`, `I_IL = true`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidProfile`] or plan construction errors if parameters
    /// violate TS 38.212 single-block downlink bounds.
    pub fn downlink(payload_len: usize, tx_len: usize) -> Result<Self, Error> {
        Self::new(Parameters::downlink(payload_len, tx_len)?)
    }

    /// Constructs a TS 38.212 §7.3.2 single-block DCI downlink plan
    /// (`1 <= payload_len <= 140`, `CRC-24C` with 24-bit all-ones prefix and
    /// trailing 16-bit `rnti` mask, `I_IL = true`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidProfile`] or plan construction errors if parameters
    /// violate TS 38.212 single-block DCI bounds.
    pub fn dci(payload_len: usize, tx_len: usize, rnti: u16) -> Result<Self, Error> {
        Self::new(Parameters::dci(payload_len, tx_len, rnti)?)
    }

    /// Constructs a TS 38.212 §6.3.1.2–§6.3.1.4 single-block uplink UCI plan
    /// (`12 <= payload_len <= 1012` without multi-CB segmentation, `I_BIL = true`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidProfile`] or plan construction errors if parameters
    /// violate TS 38.212 single-block uplink bounds.
    pub fn uplink(payload_len: usize, tx_len: usize) -> Result<Self, Error> {
        Self::new(Parameters::uplink(payload_len, tx_len)?)
    }

    /// Borrows the validated NR parameter bundle.
    #[inline]
    #[must_use]
    pub const fn parameters(&self) -> &Parameters {
        &self.params
    }

    /// Borrows the underlying mother [`PolarCode`].
    #[inline]
    #[must_use]
    pub const fn code(&self) -> &PolarCode {
        &self.code
    }

    /// Borrows the outer [`CrcPlan`] (CRC attachment and optional `I_IL` interleaver).
    #[inline]
    #[must_use]
    pub const fn crc_plan(&self) -> &CrcPlan {
        &self.crc_plan
    }

    /// Borrows the certified [`RatePlan`] (sub-block, circular, and optional triangular schedule).
    #[inline]
    #[must_use]
    pub const fn rate_plan(&self) -> &RatePlan {
        &self.rate_plan
    }

    /// Returns a non-systematic [`Encoder`] bound to [`Self::code`].
    #[inline]
    #[must_use]
    pub const fn encoder(&self) -> Encoder<'_, PolarCode> {
        Encoder::new(&self.code)
    }

    /// Strictly ascending parity-check coordinates selected in `0..mother_len()`
    /// (empty when `n_PC == 0`).
    #[inline]
    #[must_use]
    pub fn pc_coords(&self) -> &[u32] {
        &self.pc_coords
    }

    /// Strictly ascending unconstrained information coordinates in `0..mother_len()`
    /// matching [`PolarCode::free_indices`].
    #[inline]
    #[must_use]
    pub fn info_coords(&self) -> &[u32] {
        &self.info_coords
    }

    /// Boolean length-`mother_len()` mask of positions pre-frozen by rate matching.
    #[inline]
    #[must_use]
    pub fn pre_frozen(&self) -> &[bool] {
        &self.pre_frozen
    }

    /// Encodes `payload` (`len == payload_len`) into `out_tx` (`len == tx_len`)
    /// through CRC attachment, input interleaving, polar/PC-polar encoding, and
    /// NR rate matching with zero heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBit`] if any byte in `payload` exceeds `1`, before
    /// mutating `out_tx`.
    ///
    /// # Panics
    ///
    /// Panics if any slice or workspace length fails to match `self.parameters()`:
    /// `payload.len() == payload_len()`, `out_tx.len() == tx_len()`,
    /// `crc_ws.len() == coded_len()`, `enc_ws.len() == mother_len()`,
    /// `scratch_k.len() == coded_len()`, or `scratch_cw.len() == mother_len()`,
    /// before mutating `out_tx`.
    #[track_caller]
    pub fn encode_bits_into(
        &self,
        payload: &[u8],
        out_tx: &mut [u8],
        crc_ws: &mut CrcWorkspace,
        enc_ws: &mut EncodeWorkspace,
        scratch_k: &mut [u8],
        scratch_cw: &mut [u8],
    ) -> Result<(), Error> {
        let a = self.params.payload_len();
        let k = self.params.coded_len();
        let n = self.params.mother_len();
        let e = self.params.tx_len();

        assert_eq!(
            payload.len(),
            a,
            "NrPlan::encode_bits_into: payload length {} does not match payload_len {a}",
            payload.len()
        );
        assert_eq!(
            out_tx.len(),
            e,
            "NrPlan::encode_bits_into: out_tx length {} does not match tx_len {e}",
            out_tx.len()
        );
        assert_eq!(
            crc_ws.len(),
            k,
            "NrPlan::encode_bits_into: crc_ws length {} does not match coded_len {k}",
            crc_ws.len()
        );
        assert_eq!(
            enc_ws.len(),
            n,
            "NrPlan::encode_bits_into: enc_ws length {} does not match mother_len {n}",
            enc_ws.len()
        );
        assert_eq!(
            scratch_k.len(),
            k,
            "NrPlan::encode_bits_into: scratch_k length {} does not match coded_len {k}",
            scratch_k.len()
        );
        assert_eq!(
            scratch_cw.len(),
            n,
            "NrPlan::encode_bits_into: scratch_cw length {} does not match mother_len {n}",
            scratch_cw.len()
        );

        self.crc_plan.encode_into(payload, scratch_k, crc_ws)?;
        self.encoder()
            .encode_bits_into(scratch_k, scratch_cw, enc_ws)?;
        transmit_bits_into(&self.rate_plan, scratch_cw, out_tx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crc::Crc;
    use crate::encode::extract_info_bits_into;
    use crate::rate::dematch_into;
    use alloc::vec;
    use sc_engine::scl::SclDecoder;
    use sc_engine::{Rule, Traversal};

    fn round_trip_nr(plan: &NrPlan, payload: &[u8]) -> Vec<u8> {
        let p = plan.parameters();
        let mut crc_ws = plan.crc_plan().workspace().unwrap();
        let mut enc_ws = plan.encoder().workspace().unwrap();
        let mut scratch_k = vec![0u8; p.coded_len()];
        let mut scratch_cw = vec![0u8; p.mother_len()];
        let mut tx = vec![0u8; p.tx_len()];

        plan.encode_bits_into(
            payload,
            &mut tx,
            &mut crc_ws,
            &mut enc_ws,
            &mut scratch_k,
            &mut scratch_cw,
        )
        .unwrap();

        let mut chk_ws = plan.code().check_workspace().unwrap();
        assert!(
            plan.code()
                .contains_bits_into(&scratch_cw, &mut chk_ws)
                .unwrap()
        );

        let rx_llr: Vec<f32> = tx
            .iter()
            .map(|&bit| if bit == 0 { 4.0 } else { -4.0 })
            .collect();
        let mut mother_llr = vec![0.0f32; p.mother_len()];
        dematch_into(plan.rate_plan(), &rx_llr, &mut mother_llr).unwrap();

        for (idx, &llr) in mother_llr.iter().enumerate() {
            if plan.rate_plan().shortening().contains(idx) {
                assert_eq!(llr, f32::INFINITY);
            } else if plan.rate_plan().schedule().multiplicity(idx) == 0 {
                assert_eq!(llr, 0.0);
            }
        }

        let scl = SclDecoder::new(plan.code().tree(), 8, Rule::MinSum, Traversal::Fast).unwrap();
        let mut scl_ws = scl.workspace::<f32>().unwrap();
        let mut u_hat = vec![0u8; p.mother_len()];
        let mut cand_k = vec![0u8; p.coded_len()];
        let report = scl
            .decode_with_into(&mother_llr, &mut scl_ws, &mut u_hat, |cand| {
                extract_info_bits_into(plan.code(), cand.u_hat, &mut cand_k, &mut enc_ws).unwrap();
                plan.crc_plan()
                    .verify_interleaved(&cand_k, &mut crc_ws)
                    .unwrap()
            })
            .unwrap()
            .expect("noiseless NR codeword must pass CRC in SCL list");
        assert!(report.surviving_paths >= 1);

        extract_info_bits_into(plan.code(), &u_hat, &mut cand_k, &mut enc_ws).unwrap();
        let mut decoded_payload = vec![0u8; p.payload_len()];
        plan.crc_plan()
            .extract_payload_into(&cand_k, &mut decoded_payload, &mut crc_ws);
        decoded_payload
    }

    fn pattern_bits(len: usize, salt: usize) -> Vec<u8> {
        (0..len)
            .map(|i| u8::from((i * 5 + salt).is_multiple_of(3)))
            .collect()
    }

    #[test]
    fn repetition_puncturing_shortening_and_pc_round_trips() {
        // Uplink Shortening (A=30, E=45), Puncturing with 4E < 3N (A=14, E=95)
        // and 4E >= 3N (A=14, E=96), Puncturing PC without wm (A=14, E=100),
        // Puncturing PC with wm (A=12, E=208), Repetition PC with wm (A=14, E=300),
        // Repetition without PC (A=40, E=600), Downlink Shortening (A=1, E=25 and
        // A=39, E=108), Puncturing (A=20, E=120), Repetition (A=40, E=600).
        let uplink_cases = [
            (12, 21, RateMode::Shortening),
            (12, 207, RateMode::Puncturing),
            (12, 208, RateMode::Puncturing),
            (14, 95, RateMode::Puncturing),
            (14, 96, RateMode::Puncturing),
            (14, 100, RateMode::Puncturing),
            (14, 300, RateMode::Repetition),
            (19, 214, RateMode::Puncturing),
            (19, 215, RateMode::Puncturing),
            (20, 31, RateMode::Shortening),
            (30, 45, RateMode::Shortening),
            (40, 600, RateMode::Repetition),
            (359, 1088, RateMode::Repetition),
            (360, 1087, RateMode::Repetition),
        ];
        for (a, e, expected_mode) in uplink_cases {
            let plan = NrPlan::uplink(a, e).unwrap();
            assert_eq!(plan.parameters().rate_mode(), expected_mode);
            assert_eq!(plan.info_coords(), plan.code().free_indices());
            assert_eq!(plan.pc_coords().len(), plan.parameters().pc_count());
            let payload = pattern_bits(a, a + e);
            assert_eq!(
                round_trip_nr(&plan, &payload),
                payload,
                "uplink A={a}, E={e}"
            );
        }

        let downlink_cases = [
            (1, 25, RateMode::Shortening),
            (20, 120, RateMode::Puncturing),
            (39, 108, RateMode::Shortening),
            (40, 600, RateMode::Repetition),
            (140, 220, RateMode::Shortening),
        ];
        for (a, e, expected_mode) in downlink_cases {
            let plan = NrPlan::downlink(a, e).unwrap();
            assert_eq!(plan.parameters().rate_mode(), expected_mode);
            assert!(plan.pc_coords().is_empty());
            assert_eq!(plan.info_coords(), plan.code().free_indices());
            let payload = pattern_bits(a, a + e);
            assert_eq!(
                round_trip_nr(&plan, &payload),
                payload,
                "downlink A={a}, E={e}"
            );
        }

        // DCI round-trip and wrong-RNTI / unprefixed rejection.
        let dci_plan = NrPlan::dci(24, 108, 0xCAFE).unwrap();
        assert_eq!(dci_plan.parameters().rnti(), Some(0xCAFE));
        let payload = pattern_bits(24, 7);
        assert_eq!(round_trip_nr(&dci_plan, &payload), payload);

        let dl_same = NrPlan::downlink(24, 108).unwrap();
        let dci_zero = NrPlan::dci(24, 108, 0).unwrap();
        let dci_other = NrPlan::dci(24, 108, 0xBEEF).unwrap();
        assert_eq!(dl_same.code(), dci_zero.code());
        assert_eq!(dl_same.rate_plan(), dci_zero.rate_plan());
        assert_eq!(dl_same.pre_frozen(), dci_zero.pre_frozen());

        // Encoding the all-zero payload separates downlink, dci(0), and dci(0xCAFE).
        let zeros = vec![0u8; 24];
        let encode_tx = |p: &NrPlan| {
            let mut crc_ws = p.crc_plan().workspace().unwrap();
            let mut enc_ws = p.encoder().workspace().unwrap();
            let mut sk = vec![0u8; p.parameters().coded_len()];
            let mut scw = vec![0u8; p.parameters().mother_len()];
            let mut tx = vec![0u8; p.parameters().tx_len()];
            p.encode_bits_into(&zeros, &mut tx, &mut crc_ws, &mut enc_ws, &mut sk, &mut scw)
                .unwrap();
            (sk, tx)
        };
        let (sk_dl, tx_dl) = encode_tx(&dl_same);
        let (sk_dci0, tx_dci0) = encode_tx(&dci_zero);
        let (sk_dci_cafe, tx_dci_cafe) = encode_tx(&dci_plan);
        assert_ne!(tx_dl, tx_dci0);
        assert_ne!(tx_dci0, tx_dci_cafe);

        let mut ws = dl_same.crc_plan().workspace().unwrap();
        assert!(
            dl_same
                .crc_plan()
                .verify_interleaved(&sk_dl, &mut ws)
                .unwrap()
        );
        assert!(
            !dl_same
                .crc_plan()
                .verify_interleaved(&sk_dci0, &mut ws)
                .unwrap()
        );
        assert!(
            !dci_other
                .crc_plan()
                .verify_interleaved(&sk_dci_cafe, &mut ws)
                .unwrap()
        );
    }

    #[test]
    fn pc_polar_wm_selection_restricts_to_k_most_reliable_and_tiebreaks_highest() {
        // Construct pre_frozen on N = 32 leaving exactly 7 coordinates eligible.
        // In Q_1024 reliability order these appear as [4, 8, 16, 6, 24, 7, 23]:
        //   q_i[0]=4 (pc0, wt 1), q_i[1]=8 (pc1, wt 1), q_i[2]=16 (wt 1, NOT in eligible_wm),
        //   eligible_wm = q_i[3..] = [6 (wt 2), 24 (wt 2), 7 (wt 3), 23 (wt 4)].
        // Even though q_i[2]=16 has strictly smaller weight (1 < 2), w_min must search
        // strictly over eligible_wm and break the weight-2 tie {6, 24} in favor of the
        // highest reliability coordinate 24.
        let keep = [4usize, 8, 16, 6, 24, 7, 23];
        let mut pre_frozen = [true; 32];
        for &c in &keep {
            pre_frozen[c] = false;
        }
        let (info, pc) = select_nr_positions(&pre_frozen, 4, 3, 1).unwrap();
        assert_eq!(pc, vec![4, 8, 24]);
        assert_eq!(info, vec![6, 7, 16, 23]);

        // Also check real NR PC-Polar (A=12, E=208 -> N=256, K=18, n_PC=3, n_PC^wm=1)
        // matches independent Q_1024 scan and cyclic-5 shift-register equation.
        let plan = NrPlan::uplink(12, 208).unwrap();
        assert_eq!(plan.parameters().crc(), Crc::crc6());
        let reliable: Vec<usize> = Q_1024
            .iter()
            .map(|&q| usize::from(q))
            .filter(|&q| q < 256 && !plan.pre_frozen()[q])
            .collect();
        let q_i = &reliable[reliable.len() - 21..];
        let expected_wm = q_i[3..]
            .iter()
            .enumerate()
            .min_by_key(|&(rank, &c)| (c.count_ones(), Reverse(rank)))
            .map(|(_, &c)| c as u32)
            .unwrap();
        let mut expected_pc = vec![q_i[0] as u32, q_i[1] as u32, expected_wm];
        expected_pc.sort_unstable();
        assert_eq!(plan.pc_coords(), expected_pc.as_slice());
    }

    #[test]
    fn error_and_validation_contracts() {
        assert_eq!(
            NrPlan::downlink(0, 40),
            Err(Error::InvalidProfile { k: 0, e: 40 })
        );
        assert_eq!(
            NrPlan::dci(141, 200, 1),
            Err(Error::InvalidProfile { k: 141, e: 200 })
        );
        assert_eq!(
            NrPlan::uplink(11, 40),
            Err(Error::InvalidProfile { k: 11, e: 40 })
        );

        let all_frozen = [true; 32];
        assert_eq!(
            select_nr_positions(&all_frozen, 4, 3, 1),
            Err(Error::InsufficientPositions {
                required: 7,
                available: 0,
            })
        );
        let mut two_free = [true; 32];
        two_free[30] = false;
        two_free[31] = false;
        assert_eq!(
            select_nr_positions(&two_free, 4, 0, 0),
            Err(Error::InsufficientPositions {
                required: 4,
                available: 2,
            })
        );

        // InvalidBit leaves out_tx untouched.
        let plan = NrPlan::uplink(12, 40).unwrap();
        let p = plan.parameters();
        let mut crc_ws = plan.crc_plan().workspace().unwrap();
        let mut enc_ws = plan.encoder().workspace().unwrap();
        let mut sk = vec![0u8; p.coded_len()];
        let mut scw = vec![0u8; p.mother_len()];
        let mut bad_payload = vec![0u8; p.payload_len()];
        bad_payload[3] = 2;
        let sentinel = vec![9u8; p.tx_len()];
        let mut out_tx = sentinel.clone();
        assert_eq!(
            plan.encode_bits_into(
                &bad_payload,
                &mut out_tx,
                &mut crc_ws,
                &mut enc_ws,
                &mut sk,
                &mut scw,
            ),
            Err(Error::InvalidBit { index: 3, value: 2 })
        );
        assert_eq!(out_tx, sentinel);
    }

    #[test]
    #[should_panic(
        expected = "NrPlan::encode_bits_into: payload length 11 does not match payload_len 12"
    )]
    fn encode_panics_on_payload_len() {
        let plan = NrPlan::uplink(12, 40).unwrap();
        let p = plan.parameters();
        let mut crc_ws = plan.crc_plan().workspace().unwrap();
        let mut enc_ws = plan.encoder().workspace().unwrap();
        let mut sk = vec![0u8; p.coded_len()];
        let mut scw = vec![0u8; p.mother_len()];
        let mut out_tx = vec![0u8; p.tx_len()];
        let _ = plan.encode_bits_into(
            &[0; 11],
            &mut out_tx,
            &mut crc_ws,
            &mut enc_ws,
            &mut sk,
            &mut scw,
        );
    }

    #[test]
    #[should_panic(
        expected = "NrPlan::encode_bits_into: out_tx length 39 does not match tx_len 40"
    )]
    fn encode_panics_on_out_tx_len() {
        let plan = NrPlan::uplink(12, 40).unwrap();
        let p = plan.parameters();
        let mut crc_ws = plan.crc_plan().workspace().unwrap();
        let mut enc_ws = plan.encoder().workspace().unwrap();
        let mut sk = vec![0u8; p.coded_len()];
        let mut scw = vec![0u8; p.mother_len()];
        let mut out_tx = vec![0u8; 39];
        let _ = plan.encode_bits_into(
            &[0; 12],
            &mut out_tx,
            &mut crc_ws,
            &mut enc_ws,
            &mut sk,
            &mut scw,
        );
    }

    #[test]
    #[should_panic(
        expected = "NrPlan::encode_bits_into: crc_ws length 19 does not match coded_len 18"
    )]
    fn encode_panics_on_crc_ws_len() {
        let plan = NrPlan::uplink(12, 40).unwrap();
        let other = NrPlan::uplink(13, 40).unwrap();
        let p = plan.parameters();
        let mut crc_ws = other.crc_plan().workspace().unwrap();
        let mut enc_ws = plan.encoder().workspace().unwrap();
        let mut sk = vec![0u8; p.coded_len()];
        let mut scw = vec![0u8; p.mother_len()];
        let mut out_tx = vec![0u8; p.tx_len()];
        let _ = plan.encode_bits_into(
            &[0; 12],
            &mut out_tx,
            &mut crc_ws,
            &mut enc_ws,
            &mut sk,
            &mut scw,
        );
    }

    #[test]
    #[should_panic(
        expected = "NrPlan::encode_bits_into: enc_ws length 32 does not match mother_len 64"
    )]
    fn encode_panics_on_enc_ws_len() {
        let plan = NrPlan::uplink(12, 40).unwrap();
        let other = NrPlan::uplink(12, 24).unwrap();
        let p = plan.parameters();
        let mut crc_ws = plan.crc_plan().workspace().unwrap();
        let mut enc_ws = other.encoder().workspace().unwrap();
        let mut sk = vec![0u8; p.coded_len()];
        let mut scw = vec![0u8; p.mother_len()];
        let mut out_tx = vec![0u8; p.tx_len()];
        let _ = plan.encode_bits_into(
            &[0; 12],
            &mut out_tx,
            &mut crc_ws,
            &mut enc_ws,
            &mut sk,
            &mut scw,
        );
    }

    #[test]
    #[should_panic(
        expected = "NrPlan::encode_bits_into: scratch_k length 17 does not match coded_len 18"
    )]
    fn encode_panics_on_scratch_k_len() {
        let plan = NrPlan::uplink(12, 40).unwrap();
        let p = plan.parameters();
        let mut crc_ws = plan.crc_plan().workspace().unwrap();
        let mut enc_ws = plan.encoder().workspace().unwrap();
        let mut sk = vec![0u8; 17];
        let mut scw = vec![0u8; p.mother_len()];
        let mut out_tx = vec![0u8; p.tx_len()];
        let _ = plan.encode_bits_into(
            &[0; 12],
            &mut out_tx,
            &mut crc_ws,
            &mut enc_ws,
            &mut sk,
            &mut scw,
        );
    }

    #[test]
    #[should_panic(
        expected = "NrPlan::encode_bits_into: scratch_cw length 63 does not match mother_len 64"
    )]
    fn encode_panics_on_scratch_cw_len() {
        let plan = NrPlan::uplink(12, 40).unwrap();
        let p = plan.parameters();
        let mut crc_ws = plan.crc_plan().workspace().unwrap();
        let mut enc_ws = plan.encoder().workspace().unwrap();
        let mut sk = vec![0u8; p.coded_len()];
        let mut scw = vec![0u8; 63];
        let mut out_tx = vec![0u8; p.tx_len()];
        let _ = plan.encode_bits_into(
            &[0; 12],
            &mut out_tx,
            &mut crc_ws,
            &mut enc_ws,
            &mut sk,
            &mut scw,
        );
    }
}
