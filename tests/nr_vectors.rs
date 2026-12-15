//! End-to-end 3GPP TS 38.212 Release 18 5G NR polar integration tests.
#![forbid(unsafe_code)]

use core::cmp::Reverse;

use polar::construction::{FrozenSet, ReliabilityOrder};
use polar::crc::Crc;
use polar::decode::{OuterCheckStatus, SclDecoder};
use polar::encode::extract_info_bits_into;
use polar::error::Error;
use polar::nr::{NrPlan, Parameters, Profile, Q_1024, RateMode, mother_length, rate_mode};
use polar::rate::dematch_into;
use sc_engine::{Rule, Traversal};
use softmetric::channel::awgn_llr_into;
use wchannel::binary::Bits;
use wchannel::observation::BiAwgn;
use wchannel::rng::{Domain, Seed};

fn pattern_bits(len: usize, seed: u64) -> Vec<u8> {
    let mut rng = Seed::new(seed).stream(0).rng(Domain::BitFlip);
    (0..len).map(|_| (rng.next_u64() & 1) as u8).collect()
}

fn verify_nr_pipeline(plan: &NrPlan, payload: &[u8], sigma: Option<f32>, seed: u64) -> usize {
    let p = plan.parameters();
    let e = p.tx_len();
    let n = p.mother_len();
    let k = p.coded_len();

    let mut crc_ws = plan.crc_plan().workspace().unwrap();
    let mut enc_ws = plan.encoder().workspace().unwrap();
    let mut scratch_k = vec![0u8; k];
    let mut scratch_cw = vec![0u8; n];
    let mut tx = vec![9u8; e];

    plan.encode_bits_into(
        payload,
        &mut tx,
        &mut crc_ws,
        &mut enc_ws,
        &mut scratch_k,
        &mut scratch_cw,
    )
    .unwrap();
    assert_eq!(tx.len(), e);
    assert!(tx.iter().all(|&b| b <= 1));

    // Verify zero filler invariant on all shortened coordinates in mother codeword.
    for &s in plan.rate_plan().shortening().indices() {
        let idx = s as usize;
        assert_eq!(scratch_cw[idx], 0, "shortened coordinate {idx} must be 0");
        assert!(plan.pre_frozen()[idx]);
        assert!(plan.code().is_frozen(idx));
    }

    // Verify codeword membership.
    let mut chk_ws = plan.code().check_workspace().unwrap();
    assert!(
        plan.code()
            .contains_bits_into(&scratch_cw, &mut chk_ws)
            .unwrap()
    );

    // Deterministic repeatability across independent runs.
    let mut tx_repeat = vec![9u8; e];
    let mut cw_repeat = vec![0u8; n];
    plan.encode_bits_into(
        payload,
        &mut tx_repeat,
        &mut crc_ws,
        &mut enc_ws,
        &mut scratch_k,
        &mut cw_repeat,
    )
    .unwrap();
    assert_eq!(tx_repeat, tx);
    assert_eq!(cw_repeat, scratch_cw);

    // Channel observations: noiseless BPSK or wchannel BiAwgn -> awgn_llr_into.
    let (rx_llr, raw_flips): (Vec<f32>, usize) = match sigma {
        None => (
            tx.iter()
                .map(|&bit| if bit == 0 { 6.0 } else { -6.0 })
                .collect(),
            0,
        ),
        Some(sig) => {
            let mut ch = BiAwgn::new(Seed::new(seed).stream(0), sig).unwrap();
            let samples = ch.apply(Bits::unpacked(&tx)).unwrap();
            let mut llrs = vec![0.0f32; e];
            awgn_llr_into(&samples, ch.variance(), &mut llrs);
            let flips = llrs
                .iter()
                .zip(&tx)
                .filter(|&(&llr, &bit)| u8::from(llr < 0.0) != bit)
                .count();
            (llrs, flips)
        }
    };

    let mut mother_llr = vec![0.0f32; n];
    dematch_into(plan.rate_plan(), &rx_llr, &mut mother_llr).unwrap();
    for (idx, &llr) in mother_llr.iter().enumerate() {
        if plan.rate_plan().shortening().contains(idx) {
            assert_eq!(llr, f32::INFINITY);
        } else if plan.rate_plan().schedule().multiplicity(idx) == 0 {
            assert_eq!(llr, 0.0);
        }
    }

    // Decode with both decode_checked_into and decode_crc_into.
    let scl = SclDecoder::new(plan.code(), 8, Rule::MinSum, Traversal::Fast).unwrap();
    let mut scl_ws = scl.workspace::<f32>().unwrap();
    let mut u_checked = vec![0u8; n];
    let rep = scl
        .decode_checked_into(
            &mother_llr,
            Some(plan.crc_plan()),
            &mut scl_ws,
            &mut u_checked,
        )
        .unwrap()
        .expect("NR codeword should pass outer CRC check");
    assert_eq!(rep.outer_check, OuterCheckStatus::Passed);

    let mut u_crc = vec![0u8; n];
    let outcome = scl
        .decode_crc_into(&mother_llr, plan.crc_plan(), &mut scl_ws, &mut u_crc)
        .unwrap();
    assert!(outcome.is_verified());
    assert_eq!(u_crc, u_checked);

    let mut dec_k = vec![0u8; k];
    extract_info_bits_into(plan.code(), &u_crc, &mut dec_k, &mut enc_ws).unwrap();
    let mut dec_payload = vec![0u8; p.payload_len()];
    plan.crc_plan()
        .extract_payload_into(&dec_k, &mut dec_payload, &mut crc_ws);
    assert_eq!(dec_payload, payload);
    raw_flips
}

#[test]
fn nr_ordinary_downlink_and_dci_rnti_pipelines() {
    let downlink_cases = [
        (1usize, 25usize, RateMode::Shortening),
        (32, 108, RateMode::Shortening),
        (32, 200, RateMode::Puncturing),
        (39, 108, RateMode::Shortening),
        (140, 220, RateMode::Shortening),
        (140, 600, RateMode::Repetition),
    ];

    for &(a, e, expected_mode) in &downlink_cases {
        let plan_a = NrPlan::downlink(a, e).unwrap();
        let plan_b = NrPlan::new(Parameters::downlink(a, e).unwrap()).unwrap();
        assert_eq!(plan_a, plan_b);
        assert_eq!(plan_a.parameters().profile(), Profile::Downlink);
        assert_eq!(plan_a.parameters().rate_mode(), expected_mode);
        assert_eq!(plan_a.parameters().crc(), Crc::crc24c());
        assert!(plan_a.parameters().uses_input_interleaver());
        assert!(!plan_a.parameters().uses_triangular_interleaver());
        assert!(!plan_a.parameters().is_dci());
        assert_eq!(plan_a.parameters().rnti(), None);

        let payload = pattern_bits(a, 0x4E52_444C_0000 ^ ((a as u64) << 16) ^ (e as u64));
        verify_nr_pipeline(&plan_a, &payload, None, 0);
    }

    // Noisy BiAWGN end-to-end downlink verification across multiple frames.
    let dl_noisy = NrPlan::downlink(39, 160).unwrap();
    let dl_payload = pattern_bits(39, 0x4E52_444C_4E4F_4953);
    let mut dl_flips = 0usize;
    for frame in 0..4u64 {
        dl_flips +=
            verify_nr_pipeline(&dl_noisy, &dl_payload, Some(0.65), 0x444C_4E52_0001 + frame);
    }
    assert!(dl_flips > 0);

    // DCI with RNTI across A = 12, 39, 140 (noiseless and noisy BiAWGN).
    let dci_cases = [
        (12usize, 108usize, 0x1234u16),
        (39, 140, 0xCAFE),
        (140, 220, 0xBEEF),
    ];
    for &(a, e, rnti) in &dci_cases {
        let dci_plan = NrPlan::dci(a, e, rnti).unwrap();
        assert!(dci_plan.parameters().is_dci());
        assert_eq!(dci_plan.parameters().rnti(), Some(rnti));
        assert_eq!(dci_plan.parameters().crc(), Crc::crc24c_dci(rnti));
        let payload = pattern_bits(a, 0x4443_4900 ^ u64::from(rnti));
        verify_nr_pipeline(&dci_plan, &payload, None, 0);
    }

    let dci_noisy = NrPlan::dci(39, 160, 0xCAFE).unwrap();
    let dci_payload = pattern_bits(39, 0x4443_494E_4F49_5345);
    let mut dci_flips = 0usize;
    for frame in 0..4u64 {
        dci_flips += verify_nr_pipeline(&dci_noisy, &dci_payload, Some(0.65), 0x4443_4902 + frame);
    }
    assert!(dci_flips > 0);

    // DCI with rnti = 0 must differ from ordinary Downlink; wrong RNTI must fail CRC check.
    for &(a, e) in &[(12usize, 108usize), (39, 108), (140, 220)] {
        let dl_plain = NrPlan::downlink(a, e).unwrap();
        let dci_zero = NrPlan::dci(a, e, 0).unwrap();
        let dci_cafe = NrPlan::dci(a, e, 0xCAFE).unwrap();
        let dci_wrong = NrPlan::dci(a, e, 0xCAFF).unwrap();

        assert_eq!(dl_plain.code(), dci_zero.code());
        assert_eq!(dl_plain.rate_plan(), dci_zero.rate_plan());
        assert_eq!(dl_plain.pre_frozen(), dci_zero.pre_frozen());
        assert_ne!(dl_plain.crc_plan(), dci_zero.crc_plan());

        let zeros = vec![0u8; a];
        let mut crc_ws = dci_cafe.crc_plan().workspace().unwrap();
        let mut enc_ws = dci_cafe.encoder().workspace().unwrap();
        let mut sk_dl = vec![0u8; dl_plain.parameters().coded_len()];
        let mut sk_dci0 = vec![0u8; dci_zero.parameters().coded_len()];
        let mut sk_cafe = vec![0u8; dci_cafe.parameters().coded_len()];
        let mut scw = vec![0u8; dci_cafe.parameters().mother_len()];
        let mut tx_dl = vec![0u8; e];
        let mut tx_dci0 = vec![0u8; e];
        let mut tx_cafe = vec![0u8; e];

        dl_plain
            .encode_bits_into(
                &zeros,
                &mut tx_dl,
                &mut crc_ws,
                &mut enc_ws,
                &mut sk_dl,
                &mut scw,
            )
            .unwrap();
        dci_zero
            .encode_bits_into(
                &zeros,
                &mut tx_dci0,
                &mut crc_ws,
                &mut enc_ws,
                &mut sk_dci0,
                &mut scw,
            )
            .unwrap();
        dci_cafe
            .encode_bits_into(
                &zeros,
                &mut tx_cafe,
                &mut crc_ws,
                &mut enc_ws,
                &mut sk_cafe,
                &mut scw,
            )
            .unwrap();

        assert_ne!(tx_dl, tx_dci0);
        assert_ne!(tx_dci0, tx_cafe);
        assert!(
            dl_plain
                .crc_plan()
                .verify_interleaved(&sk_dl, &mut crc_ws)
                .unwrap()
        );
        assert!(
            !dl_plain
                .crc_plan()
                .verify_interleaved(&sk_dci0, &mut crc_ws)
                .unwrap()
        );
        assert!(
            !dci_wrong
                .crc_plan()
                .verify_interleaved(&sk_cafe, &mut crc_ws)
                .unwrap()
        );

        // End-to-end wrong-RNTI receiver rejects transmitted DCI codeword.
        let rx_llr: Vec<f32> = tx_cafe
            .iter()
            .map(|&bit| if bit == 0 { 6.0 } else { -6.0 })
            .collect();
        let mut mother_llr = vec![0.0f32; dci_wrong.parameters().mother_len()];
        dematch_into(dci_wrong.rate_plan(), &rx_llr, &mut mother_llr).unwrap();
        let scl_wrong =
            SclDecoder::new(dci_wrong.code(), 8, Rule::MinSum, Traversal::Fast).unwrap();
        let mut scl_ws = scl_wrong.workspace::<f32>().unwrap();
        let mut out_u = vec![0xA5u8; dci_wrong.parameters().mother_len()];
        assert_eq!(
            scl_wrong
                .decode_checked_into(
                    &mother_llr,
                    Some(dci_wrong.crc_plan()),
                    &mut scl_ws,
                    &mut out_u,
                )
                .unwrap(),
            None
        );
        let tent = scl_wrong
            .decode_crc_into(&mother_llr, dci_wrong.crc_plan(), &mut scl_ws, &mut out_u)
            .unwrap();
        assert!(!tent.is_verified());
        assert_eq!(tent.report().outer_check, OuterCheckStatus::Failed);
    }
}

#[test]
fn nr_uplink_pc_polar_wmin_and_crc11_pipelines() {
    // 1. Uplink CRC-6 + 3 PC bits, exercising n_pc_wm = 0 vs n_pc_wm = 1 boundaries.
    let pc_cases = [
        (12usize, 207usize, 0usize, RateMode::Puncturing),
        (12, 208, 1, RateMode::Puncturing),
        (14, 100, 0, RateMode::Puncturing),
        (14, 300, 1, RateMode::Repetition),
        (19, 214, 0, RateMode::Puncturing),
        (19, 215, 1, RateMode::Puncturing),
    ];

    for &(a, e, expected_wm, expected_mode) in &pc_cases {
        let plan = NrPlan::uplink(a, e).unwrap();
        let p = plan.parameters();
        assert_eq!(p.profile(), Profile::Uplink);
        assert_eq!(p.crc(), Crc::crc6());
        assert_eq!(p.pc_count(), 3);
        assert_eq!(p.pc_wm_count(), expected_wm);
        assert_eq!(p.rate_mode(), expected_mode);
        assert!(!p.uses_input_interleaver());
        assert!(p.uses_triangular_interleaver());

        // Verify Q_1024 selection & PC-Polar w_min over K most reliable
        // with highest-rank tie-break.
        let n = p.mother_len();
        let k = p.coded_len();
        let eligible: Vec<usize> = Q_1024
            .iter()
            .map(|&q| usize::from(q))
            .filter(|&q| q < n && !plan.pre_frozen()[q])
            .collect();
        let q_i = &eligible[eligible.len() - (k + 3)..];
        let mut expected_pc = if expected_wm == 0 {
            vec![q_i[0] as u32, q_i[1] as u32, q_i[2] as u32]
        } else {
            let wm = q_i[3..]
                .iter()
                .enumerate()
                .min_by_key(|&(rank, &coord)| (coord.count_ones(), Reverse(rank)))
                .map(|(_, &coord)| coord as u32)
                .unwrap();
            vec![q_i[0] as u32, q_i[1] as u32, wm]
        };
        expected_pc.sort_unstable();
        assert_eq!(plan.pc_coords(), expected_pc.as_slice());

        // Verify 5-bit cyclic shift register (no PC feedback) matches PolarCode causal equations.
        let info_usize: Vec<usize> = plan.info_coords().iter().map(|&c| c as usize).collect();
        let pc_usize: Vec<usize> = plan.pc_coords().iter().map(|&c| c as usize).collect();
        let payload = pattern_bits(a, 0x554C_5043 ^ ((a as u64) << 12) ^ (e as u64));
        verify_nr_pipeline(&plan, &payload, None, 0);

        let mut crc_ws = plan.crc_plan().workspace().unwrap();
        let mut sk = vec![0u8; k];
        plan.crc_plan()
            .encode_into(&payload, &mut sk, &mut crc_ws)
            .unwrap();
        let mut u = vec![0u8; n];
        plan.encoder().encode_u_into(&sk, &mut u).unwrap();

        let mut y = [0u8; 5];
        for (coord, &u_val) in u.iter().enumerate() {
            let yt = y[0];
            y[0] = y[1];
            y[1] = y[2];
            y[2] = y[3];
            y[3] = y[4];
            y[4] = yt;
            if info_usize.binary_search(&coord).is_ok() {
                y[0] ^= u_val;
            } else if pc_usize.binary_search(&coord).is_ok() {
                assert_eq!(u_val, y[0], "PC shift register mismatch at coord {coord}");
                assert!(
                    plan.code()
                        .check_indices()
                        .binary_search(&(coord as u32))
                        .is_ok()
                );
            } else {
                assert_eq!(u_val, 0);
            }
        }
    }

    // Noisy BiAWGN PC-Polar round-trip.
    let pc_noisy = NrPlan::uplink(14, 128).unwrap();
    let pc_payload = pattern_bits(14, 0x5043_4E4F_4953);
    let mut pc_flips = 0usize;
    for frame in 0..4u64 {
        pc_flips += verify_nr_pipeline(&pc_noisy, &pc_payload, Some(0.65), 0x5043_0001 + frame);
    }
    assert!(pc_flips > 0);

    // 2. Uplink CRC-11 across short, medium (45..=200), repetition, and segmentation boundaries.
    let mut crc11_cases = vec![
        (20usize, 31usize, RateMode::Shortening),
        (20, 100, RateMode::Puncturing),
        (30, 45, RateMode::Shortening),
        (40, 600, RateMode::Repetition),
        (359, 1088, RateMode::Repetition),
        (360, 1087, RateMode::Repetition),
        (1012, 1087, RateMode::Repetition),
    ];
    for a in [45usize, 75, 110, 155, 200] {
        crc11_cases.push((a, a + 45, RateMode::Shortening));
        crc11_cases.push((a, 520, RateMode::Repetition));
    }

    for &(a, e, expected_mode) in &crc11_cases {
        let plan = NrPlan::uplink(a, e).unwrap();
        let p = plan.parameters();
        assert_eq!(p.crc(), Crc::crc11());
        assert_eq!(p.pc_count(), 0);
        assert_eq!(p.pc_wm_count(), 0);
        assert_eq!(p.rate_mode(), expected_mode);
        let payload = pattern_bits(a, 0x4352_4331_3100 ^ ((a as u64) << 12) ^ (e as u64));
        verify_nr_pipeline(&plan, &payload, None, 0);
    }

    let ul_noisy = NrPlan::uplink(45, 200).unwrap();
    let ul_payload = pattern_bits(45, 0x554C_3131_4E4F);
    let mut ul_flips = 0usize;
    for frame in 0..4u64 {
        ul_flips += verify_nr_pipeline(&ul_noisy, &ul_payload, Some(0.65), 0x554C_0002 + frame);
    }
    assert!(ul_flips > 0);
}

#[test]
fn nr_rejects_short_segmented_and_insufficient_positions() {
    // Short uplink A < 12 rejected.
    for bad_a in [0usize, 1, 5, 11] {
        assert_eq!(
            Parameters::uplink(bad_a, 100),
            Err(Error::InvalidProfile { k: bad_a, e: 100 })
        );
        assert_eq!(
            NrPlan::uplink(bad_a, 100),
            Err(Error::InvalidProfile { k: bad_a, e: 100 })
        );
    }

    // Segmented uplink regimes rejected: (360, 1088), (1013, 1087), and e > 8192.
    for &(a, e) in &[(360usize, 1088usize), (1013, 1087), (359, 8193)] {
        assert_eq!(
            Parameters::uplink(a, e),
            Err(Error::InvalidProfile { k: a, e })
        );
        assert_eq!(NrPlan::uplink(a, e), Err(Error::InvalidProfile { k: a, e }));
    }

    // Rate-match capacity violations and downlink limits rejected.
    for &(a, e) in &[(12usize, 20usize), (20, 30), (14, 22)] {
        assert_eq!(NrPlan::uplink(a, e), Err(Error::InvalidProfile { k: a, e }));
    }
    for &(a, e) in &[(0usize, 40usize), (1, 24), (141, 200), (140, 8193)] {
        assert_eq!(
            NrPlan::downlink(a, e),
            Err(Error::InvalidProfile { k: a, e })
        );
        assert_eq!(
            NrPlan::dci(a, e, 0x1234),
            Err(Error::InvalidProfile { k: a, e })
        );
    }

    // mother_length & rate_mode helper validation.
    assert_eq!(
        mother_length(Profile::Downlink, 0, 64),
        Err(Error::InvalidProfile { k: 0, e: 64 })
    );
    assert_eq!(
        rate_mode(48, 8, 16),
        Err(Error::InvalidDimension {
            length: 48,
            dimension: 8,
        })
    );
    assert_eq!(
        rate_mode(64, 10, 9),
        Err(Error::InvalidProfile { k: 10, e: 9 })
    );

    // InsufficientPositions when requesting more positions than
    // NrPlan::pre_frozen() leaves eligible.
    let plan = NrPlan::uplink(12, 40).unwrap();
    let n = plan.parameters().mother_len();
    let order_indices: Vec<usize> = Q_1024
        .iter()
        .map(|&q| usize::from(q))
        .filter(|&q| q < n)
        .collect();
    let order = ReliabilityOrder::from_ranking(&order_indices).unwrap();
    let available = plan.pre_frozen().iter().filter(|&&f| !f).count();
    assert_eq!(
        FrozenSet::from_order_excluding(&order, available + 1, plan.pre_frozen()),
        Err(Error::InsufficientPositions {
            required: available + 1,
            available,
        })
    );
}
