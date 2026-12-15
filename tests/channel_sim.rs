//! Realistic noisy channel simulation tests driving `polar` codecs through
//! `wchannel` and `softmetric`.
#![forbid(unsafe_code)]

use polar::code::PolarCode;
use polar::construction::{
    FrozenSet, gaussian_approximation, polarization_weight, reed_muller, rm_polar,
};
use polar::crc::{Crc, CrcPlan, CrcPolicy, InputInterleaver};
use polar::decode::{OuterCheckStatus, ScDecoder, SclDecoder};
use polar::encode::{Encoder, SystematicEncoder, extract_info_bits_into};
use polar::nr::NrPlan;
use polar::precode::{DEFAULT_DEPENDENCY_LIMIT, Pac};
use polar::rate::{Harq, RatePlan, dematch_into, transmit_bits_into};
use ratematch::schedule::Shortening;
use sc_engine::{Rule, Traversal};
use softmetric::channel::awgn_llr_into;
use softmetric::quantize::UniformQuantizer;
use wchannel::binary::Bits;
use wchannel::observation::BiAwgn;
use wchannel::rng::{Domain, FrameAddress, Seed};

fn seeded_bits(len: usize, seed: u64) -> Vec<u8> {
    let mut rng = Seed::new(seed).stream(0).rng(Domain::BitFlip);
    (0..len).map(|_| (rng.next_u64() & 1) as u8).collect()
}

fn awgn_frame_llrs(tx_bits: &[u8], key: wchannel::rng::StreamKey, sigma: f32) -> (Vec<f32>, usize) {
    let mut ch = BiAwgn::new(key, sigma).unwrap();
    let samples = ch.apply(Bits::unpacked(tx_bits)).unwrap();
    let mut llrs = vec![0.0f32; tx_bits.len()];
    awgn_llr_into(&samples, ch.variance(), &mut llrs);
    let raw_flips = llrs
        .iter()
        .zip(tx_bits)
        .filter(|&(&llr, &bit)| u8::from(llr < 0.0) != bit)
        .count();
    (llrs, raw_flips)
}

#[test]
fn ga_polar_n256_k128_sc_and_scl_over_biawgn() {
    let eb_n0_db = 4.5;
    let rate = 0.5;
    // Construct BiAwgn first so GA uses the exact channel sigma.
    let probe_ch =
        BiAwgn::from_eb_n0_db(Seed::new(0x4741_3235_3600).stream(0), eb_n0_db, rate).unwrap();
    let sigma = f64::from(probe_ch.sigma());
    let initial_mean = 2.0 / (sigma * sigma);

    let ga = gaussian_approximation(256, initial_mean).unwrap();
    let frozen = FrozenSet::from_order(&ga, 128).unwrap();
    let code = PolarCode::from_frozen_set(&frozen).unwrap();

    let enc = Encoder::new(&code);
    let sys = SystematicEncoder::new(&code).unwrap();
    let mut enc_ws = enc.workspace().unwrap();

    let sc_minsum = ScDecoder::new(&code, Rule::MinSum, Traversal::Fast).unwrap();
    let sc_exact = ScDecoder::new(&code, Rule::Exact, Traversal::Fast).unwrap();
    let scl_minsum = SclDecoder::new(&code, 8, Rule::MinSum, Traversal::Fast).unwrap();
    let scl_exact = SclDecoder::new(&code, 8, Rule::Exact, Traversal::Fast).unwrap();

    let mut sc_ms_ws = sc_minsum.workspace::<f32>().unwrap();
    let mut sc_ex_ws = sc_exact.workspace::<f32>().unwrap();
    let mut sc_i8_ws = sc_minsum.workspace::<i8>().unwrap();
    let mut scl_ms_ws = scl_minsum.workspace::<f32>().unwrap();
    let mut scl_ex_ws = scl_exact.workspace::<f32>().unwrap();
    let mut scl_i8_ws = scl_minsum.workspace::<i8>().unwrap();

    let quant_i8 = UniformQuantizer::<i8>::default();
    let master = Seed::new(0x504F_4C41_5247_4131);

    let frames = 16u64;
    let mut total_raw_flips = 0usize;
    let mut sc_minsum_ok = 0usize;
    let mut sc_i8_ok = 0usize;
    let mut sc_exact_ok = 0usize;
    let mut scl_minsum_ok = 0usize;
    let mut scl_exact_ok = 0usize;
    let mut scl_i8_ok = 0usize;

    for frame in 0..frames {
        let msg = seeded_bits(128, 0x4D53_4700 + frame);
        let mut cw = vec![0u8; 256];
        if frame.is_multiple_of(2) {
            enc.encode_bits_into(&msg, &mut cw, &mut enc_ws).unwrap();
        } else {
            sys.encode_bits_into(&msg, &mut cw, &mut enc_ws).unwrap();
        }

        let mut ch = BiAwgn::from_eb_n0_db(
            master.frame(FrameAddress { link: 1, frame }),
            eb_n0_db,
            rate,
        )
        .unwrap();
        let samples = ch.apply(Bits::unpacked(&cw)).unwrap();
        let mut llrs = vec![0.0f32; 256];
        awgn_llr_into(&samples, ch.variance(), &mut llrs);
        total_raw_flips += llrs
            .iter()
            .zip(&cw)
            .filter(|&(&llr, &bit)| u8::from(llr < 0.0) != bit)
            .count();

        let mut llrs_i8 = vec![0i8; 256];
        quant_i8.quantize_into(&llrs, &mut llrs_i8);

        let mut u_out = vec![0u8; 256];
        let mut rec_msg = vec![0u8; 128];

        let extract_msg =
            |u_hat: &[u8], dst: &mut [u8], ws: &mut polar::encode::EncodeWorkspace| {
                if frame.is_multiple_of(2) {
                    extract_info_bits_into(&code, u_hat, dst, ws).unwrap();
                } else {
                    let mut x_hat = u_hat.to_vec();
                    sc_engine::tree::polar_transform_in_place(&mut x_hat);
                    sys.extract_info_bits_into(&x_hat, dst).unwrap();
                }
            };

        sc_minsum
            .decode_into(&llrs, &mut sc_ms_ws, &mut u_out)
            .unwrap();
        extract_msg(&u_out, &mut rec_msg, &mut enc_ws);
        if rec_msg == msg {
            sc_minsum_ok += 1;
        }
        sc_minsum
            .decode_into(&llrs_i8, &mut sc_i8_ws, &mut u_out)
            .unwrap();
        extract_msg(&u_out, &mut rec_msg, &mut enc_ws);
        if rec_msg == msg {
            sc_i8_ok += 1;
        }
        sc_exact
            .decode_into(&llrs, &mut sc_ex_ws, &mut u_out)
            .unwrap();
        extract_msg(&u_out, &mut rec_msg, &mut enc_ws);
        if rec_msg == msg {
            sc_exact_ok += 1;
        }

        scl_minsum
            .decode_into(&llrs, &mut scl_ms_ws, &mut u_out)
            .unwrap();
        extract_msg(&u_out, &mut rec_msg, &mut enc_ws);
        if rec_msg == msg {
            scl_minsum_ok += 1;
        }

        scl_exact
            .decode_into(&llrs, &mut scl_ex_ws, &mut u_out)
            .unwrap();
        extract_msg(&u_out, &mut rec_msg, &mut enc_ws);
        if rec_msg == msg {
            scl_exact_ok += 1;
        }

        scl_minsum
            .decode_into(&llrs_i8, &mut scl_i8_ws, &mut u_out)
            .unwrap();
        extract_msg(&u_out, &mut rec_msg, &mut enc_ws);
        if rec_msg == msg {
            scl_i8_ok += 1;
        }
    }

    assert!(total_raw_flips > 0);
    assert!(sc_minsum_ok >= 12, "expected >=12/16, got {sc_minsum_ok}");
    assert!(sc_i8_ok >= 12, "expected >=12/16, got {sc_i8_ok}");
    assert!(scl_exact_ok >= sc_exact_ok);
    assert!(scl_exact_ok >= 14, "expected >=14/16, got {scl_exact_ok}");
    assert!(scl_minsum_ok >= 14, "expected >=14/16, got {scl_minsum_ok}");
    assert!(scl_i8_ok >= 14, "expected >=14/16, got {scl_i8_ok}");
}

#[test]
fn ca_scl_l8_recovers_noisy_frames_where_sc_fails() {
    let crc = Crc::crc16_ccitt();
    let crc_plan = CrcPlan::new(
        crc,
        InputInterleaver::identity(144).unwrap(),
        CrcPolicy::PostList,
    )
    .unwrap();
    let ga = gaussian_approximation(256, 3.3).unwrap();
    let frozen = FrozenSet::from_order(&ga, 144).unwrap();
    let code = PolarCode::from_frozen_set(&frozen).unwrap();

    let enc = Encoder::new(&code);
    let mut enc_ws = enc.workspace().unwrap();
    let mut crc_ws = crc_plan.workspace().unwrap();

    let sc_dec = ScDecoder::new(&code, Rule::Exact, Traversal::Fast).unwrap();
    let scl_dec = SclDecoder::new(&code, 8, Rule::Exact, Traversal::Fast).unwrap();
    let scl_i8_dec = SclDecoder::new(&code, 8, Rule::MinSum, Traversal::Fast).unwrap();
    let mut sc_ws = sc_dec.workspace::<f32>().unwrap();
    let mut scl_ws = scl_dec.workspace::<f32>().unwrap();
    let mut scl_i8_ws = scl_i8_dec.workspace::<i8>().unwrap();
    let quant_i8 = UniformQuantizer::<i8>::default();

    let master = Seed::new(0x4341_5343_4C38_0001);
    let mut sc_ok = 0usize;
    let mut ca_scl_ok = 0usize;
    let mut recovered_where_sc_failed = 0usize;
    let mut quantized_verified = 0usize;

    for frame in 0..128u64 {
        let payload = seeded_bits(128, 0xCA00 + frame);
        let mut msg_k = vec![0u8; 144];
        crc_plan
            .encode_into(&payload, &mut msg_k, &mut crc_ws)
            .unwrap();
        let mut cw = vec![0u8; 256];
        enc.encode_bits_into(&msg_k, &mut cw, &mut enc_ws).unwrap();

        let mut ch =
            BiAwgn::from_eb_n0_db(master.frame(FrameAddress { link: 2, frame }), 2.2, 0.5).unwrap();
        let samples = ch.apply(Bits::unpacked(&cw)).unwrap();
        let mut llrs = vec![0.0f32; 256];
        awgn_llr_into(&samples, ch.variance(), &mut llrs);

        let mut u_sc = vec![0u8; 256];
        let mut rec_k = vec![0u8; 144];
        sc_dec.decode_into(&llrs, &mut sc_ws, &mut u_sc).unwrap();
        extract_info_bits_into(&code, &u_sc, &mut rec_k, &mut enc_ws).unwrap();
        let sc_passed = rec_k == msg_k;
        if sc_passed {
            sc_ok += 1;
        }

        let mut u_scl = vec![0u8; 256];
        let outcome = scl_dec
            .decode_crc_into(&llrs, &crc_plan, &mut scl_ws, &mut u_scl)
            .unwrap();
        let scl_passed = if outcome.is_verified() {
            extract_info_bits_into(&code, &u_scl, &mut rec_k, &mut enc_ws).unwrap();
            let mut rec_payload = vec![0u8; 128];
            crc_plan.extract_payload_into(&rec_k, &mut rec_payload, &mut crc_ws);
            rec_payload == payload
        } else {
            false
        };
        if scl_passed {
            ca_scl_ok += 1;
        }
        if !sc_passed && scl_passed {
            recovered_where_sc_failed += 1;
        }

        let mut llrs_i8 = vec![0i8; 256];
        quant_i8.quantize_into(&llrs, &mut llrs_i8);
        let mut u_i8 = vec![0u8; 256];
        let out_i8 = scl_i8_dec
            .decode_crc_into(&llrs_i8, &crc_plan, &mut scl_i8_ws, &mut u_i8)
            .unwrap();
        if out_i8.is_verified() {
            extract_info_bits_into(&code, &u_i8, &mut rec_k, &mut enc_ws).unwrap();
            let mut rec_payload = vec![0u8; 128];
            crc_plan.extract_payload_into(&rec_k, &mut rec_payload, &mut crc_ws);
            if rec_payload == payload {
                quantized_verified += 1;
            }
        }
    }

    assert!(
        recovered_where_sc_failed >= 1,
        "expected CA-SCL L=8 to recover at least one SC-failed frame"
    );
    assert!(
        ca_scl_ok > sc_ok,
        "expected ca_scl_ok ({ca_scl_ok}) > sc_ok ({sc_ok})"
    );
    assert!(quantized_verified > sc_ok);
}

#[test]
fn pac_n128_k64_rm_polar_scl_over_biawgn() {
    let pw = polarization_weight(128).unwrap();
    let rm_frozen = reed_muller(3, 7).unwrap();
    let rmp_frozen = rm_polar(128, 64, &pw).unwrap();
    assert_eq!(rm_frozen, rmp_frozen);

    let pac = Pac::new(&[1, 0, 1, 1, 0, 1, 1]).unwrap();
    let pac_code = PolarCode::from_pac(&rmp_frozen, &pac, DEFAULT_DEPENDENCY_LIMIT).unwrap();
    let enc = Encoder::new(&pac_code);
    let mut enc_ws = enc.workspace().unwrap();

    let scl_exact = SclDecoder::new(&pac_code, 8, Rule::Exact, Traversal::Fast).unwrap();
    let scl_minsum = SclDecoder::new(&pac_code, 8, Rule::MinSum, Traversal::Fast).unwrap();
    let mut ws_exact = scl_exact.workspace::<f32>().unwrap();
    let mut ws_i8 = scl_minsum.workspace::<i8>().unwrap();
    let quant_i8 = UniformQuantizer::<i8>::default();

    let master = Seed::new(0x5041_4331_3238_0001);
    let mut total_flips = 0usize;

    for frame in 0..8u64 {
        let msg = seeded_bits(64, 0x5041_4300 + frame);
        let mut cw = vec![0u8; 128];
        enc.encode_bits_into(&msg, &mut cw, &mut enc_ws).unwrap();

        let mut ch =
            BiAwgn::from_eb_n0_db(master.frame(FrameAddress { link: 3, frame }), 5.0, 0.5).unwrap();
        let samples = ch.apply(Bits::unpacked(&cw)).unwrap();
        let mut llrs = vec![0.0f32; 128];
        awgn_llr_into(&samples, ch.variance(), &mut llrs);
        total_flips += llrs
            .iter()
            .zip(&cw)
            .filter(|&(&llr, &bit)| u8::from(llr < 0.0) != bit)
            .count();

        let mut u_exact = vec![0u8; 128];
        scl_exact
            .decode_into(&llrs, &mut ws_exact, &mut u_exact)
            .unwrap();
        let mut rec = vec![0u8; 64];
        extract_info_bits_into(&pac_code, &u_exact, &mut rec, &mut enc_ws).unwrap();
        assert_eq!(rec, msg);

        let mut llrs_i8 = vec![0i8; 128];
        quant_i8.quantize_into(&llrs, &mut llrs_i8);
        let mut u_i8 = vec![0u8; 128];
        scl_minsum
            .decode_into(&llrs_i8, &mut ws_i8, &mut u_i8)
            .unwrap();
        extract_info_bits_into(&pac_code, &u_i8, &mut rec, &mut enc_ws).unwrap();
        assert_eq!(rec, msg);
    }

    assert!(total_flips > 0);
}

#[test]
fn nr_dci_and_uplink_pc_polar_ir_harq_over_biawgn() {
    let master = Seed::new(0x4E52_4841_5251_0001);

    // 1. Downlink DCI (A=16, E=120, Puncturing -> empty shortening):
    //    Round 1 sends first 40 bits (insufficient: all 96..127 mother bits punctured);
    //    Round 2 sends remaining 80 bits via Harq IR combining -> passes CRC-24C.
    let dci = NrPlan::dci(16, 120, 0xCAFE).unwrap();
    let dci_n = dci.parameters().mother_len();
    let dci_payload = seeded_bits(16, 0x4443_4950_4159);
    let mut dci_crc_ws = dci.crc_plan().workspace().unwrap();
    let mut dci_enc_ws = dci.encoder().workspace().unwrap();
    let mut dci_sk = vec![0u8; dci.parameters().coded_len()];
    let mut dci_cw = vec![0u8; dci_n];
    let mut dci_tx_full = vec![0u8; 120];
    dci.encode_bits_into(
        &dci_payload,
        &mut dci_tx_full,
        &mut dci_crc_ws,
        &mut dci_enc_ws,
        &mut dci_sk,
        &mut dci_cw,
    )
    .unwrap();

    let dci_p1 = RatePlan::new(
        dci.code(),
        dci.rate_plan().schedule().window(0..40).unwrap(),
        Shortening::new(dci_n, &[]).unwrap(),
    )
    .unwrap();
    let dci_p2 = RatePlan::new(
        dci.code(),
        dci.rate_plan().schedule().window(40..120).unwrap(),
        Shortening::new(dci_n, &[]).unwrap(),
    )
    .unwrap();
    let mut dci_tx1 = vec![0u8; 40];
    let mut dci_tx2 = vec![0u8; 80];
    transmit_bits_into(&dci_p1, &dci_cw, &mut dci_tx1).unwrap();
    transmit_bits_into(&dci_p2, &dci_cw, &mut dci_tx2).unwrap();

    let (dci_rx1, _) = awgn_frame_llrs(
        &dci_tx1,
        master.frame(FrameAddress { link: 10, frame: 0 }),
        0.70,
    );
    let (dci_rx2, _) = awgn_frame_llrs(
        &dci_tx2,
        master.frame(FrameAddress { link: 10, frame: 1 }),
        0.55,
    );

    // Round 1 alone cannot pass CRC.
    let mut dci_llr1 = vec![0.0f32; dci_n];
    dematch_into(&dci_p1, &dci_rx1, &mut dci_llr1).unwrap();
    let dci_scl = SclDecoder::new(dci.code(), 8, Rule::MinSum, Traversal::Fast).unwrap();
    let mut dci_scl_ws = dci_scl.workspace::<f32>().unwrap();
    let mut dci_u_out = vec![0u8; dci_n];
    assert_eq!(
        dci_scl
            .decode_checked_into(
                &dci_llr1,
                Some(dci.crc_plan()),
                &mut dci_scl_ws,
                &mut dci_u_out
            )
            .unwrap(),
        None
    );

    // 2-round IR HARQ combining recovers exact DCI payload.
    let mut dci_harq = Harq::<f32>::new(dci.rate_plan()).unwrap();
    dci_harq.combine(&dci_p1, &dci_rx1).unwrap();
    dci_harq.combine(&dci_p2, &dci_rx2).unwrap();
    assert_eq!(dci_harq.rounds(), 2);

    let dci_outcome = dci_scl
        .decode_crc_into(
            dci_harq.channel(),
            dci.crc_plan(),
            &mut dci_scl_ws,
            &mut dci_u_out,
        )
        .unwrap();
    assert!(dci_outcome.is_verified());
    assert_eq!(dci_outcome.report().outer_check, OuterCheckStatus::Passed);
    extract_info_bits_into(dci.code(), &dci_u_out, &mut dci_sk, &mut dci_enc_ws).unwrap();
    let mut dci_rec_payload = vec![0u8; 16];
    dci.crc_plan()
        .extract_payload_into(&dci_sk, &mut dci_rec_payload, &mut dci_crc_ws);
    assert_eq!(dci_rec_payload, dci_payload);

    // 2. Uplink PC-Polar (A=14, E=100, Puncturing -> empty shortening):
    //    Round 1 sends 24 high-noise symbols (sigma=1.8, insufficient for 14-bit payload);
    //    Round 2 sends full 100 redundancy symbols (sigma=0.50) via IR HARQ (f32 and i8).
    let ul = NrPlan::uplink(14, 100).unwrap();
    let ul_n = ul.parameters().mother_len();
    let ul_payload = seeded_bits(14, 0x554C_5041_594C);
    let mut ul_crc_ws = ul.crc_plan().workspace().unwrap();
    let mut ul_enc_ws = ul.encoder().workspace().unwrap();
    let mut ul_sk = vec![0u8; ul.parameters().coded_len()];
    let mut ul_cw = vec![0u8; ul_n];
    let mut ul_tx_full = vec![0u8; 100];
    ul.encode_bits_into(
        &ul_payload,
        &mut ul_tx_full,
        &mut ul_crc_ws,
        &mut ul_enc_ws,
        &mut ul_sk,
        &mut ul_cw,
    )
    .unwrap();

    let ul_p1 = RatePlan::new(
        ul.code(),
        ul.rate_plan().schedule().window(0..24).unwrap(),
        Shortening::new(ul_n, &[]).unwrap(),
    )
    .unwrap();
    let mut ul_tx1 = vec![0u8; 24];
    transmit_bits_into(&ul_p1, &ul_cw, &mut ul_tx1).unwrap();
    let (ul_rx1, _) = awgn_frame_llrs(
        &ul_tx1,
        master.frame(FrameAddress { link: 11, frame: 0 }),
        1.80,
    );
    let (ul_rx2, ul_flips2) = awgn_frame_llrs(
        &ul_tx_full,
        master.frame(FrameAddress { link: 11, frame: 1 }),
        0.50,
    );
    assert!(ul_flips2 > 0);

    let mut ul_llr1 = vec![0.0f32; ul_n];
    dematch_into(&ul_p1, &ul_rx1, &mut ul_llr1).unwrap();
    let ul_scl = SclDecoder::new(ul.code(), 8, Rule::MinSum, Traversal::Fast).unwrap();
    let mut ul_scl_ws = ul_scl.workspace::<f32>().unwrap();
    let mut ul_u_out = vec![0u8; ul_n];
    if ul_scl
        .decode_checked_into(&ul_llr1, Some(ul.crc_plan()), &mut ul_scl_ws, &mut ul_u_out)
        .unwrap()
        .is_some()
    {
        extract_info_bits_into(ul.code(), &ul_u_out, &mut ul_sk, &mut ul_enc_ws).unwrap();
        let mut wrong_payload = vec![0u8; 14];
        ul.crc_plan()
            .extract_payload_into(&ul_sk, &mut wrong_payload, &mut ul_crc_ws);
        assert_ne!(wrong_payload, ul_payload);
    }

    let mut ul_harq = Harq::<f32>::new(ul.rate_plan()).unwrap();
    ul_harq.combine(&ul_p1, &ul_rx1).unwrap();
    ul_harq.combine(ul.rate_plan(), &ul_rx2).unwrap();
    assert_eq!(ul_harq.rounds(), 2);

    let ul_outcome = ul_scl
        .decode_crc_into(
            ul_harq.channel(),
            ul.crc_plan(),
            &mut ul_scl_ws,
            &mut ul_u_out,
        )
        .unwrap();
    assert!(ul_outcome.is_verified());
    assert_eq!(ul_outcome.report().outer_check, OuterCheckStatus::Passed);
    extract_info_bits_into(ul.code(), &ul_u_out, &mut ul_sk, &mut ul_enc_ws).unwrap();
    let mut ul_rec_payload = vec![0u8; 14];
    ul.crc_plan()
        .extract_payload_into(&ul_sk, &mut ul_rec_payload, &mut ul_crc_ws);
    assert_eq!(ul_rec_payload, ul_payload);

    // Also verify quantized i8 HARQ combining on Uplink PC-Polar.
    let quant_i8 = UniformQuantizer::<i8>::default();
    let mut ul_rx1_i8 = vec![0i8; 24];
    let mut ul_rx2_i8 = vec![0i8; 100];
    quant_i8.quantize_into(&ul_rx1, &mut ul_rx1_i8);
    quant_i8.quantize_into(&ul_rx2, &mut ul_rx2_i8);
    let mut ul_harq_i8 = Harq::<i8>::new(ul.rate_plan()).unwrap();
    ul_harq_i8.combine(&ul_p1, &ul_rx1_i8).unwrap();
    ul_harq_i8.combine(ul.rate_plan(), &ul_rx2_i8).unwrap();
    let mut ul_scl_i8_ws = ul_scl.workspace::<i8>().unwrap();
    let ul_out_i8 = ul_scl
        .decode_crc_into(
            ul_harq_i8.channel(),
            ul.crc_plan(),
            &mut ul_scl_i8_ws,
            &mut ul_u_out,
        )
        .unwrap();
    assert!(ul_out_i8.is_verified());
    extract_info_bits_into(ul.code(), &ul_u_out, &mut ul_sk, &mut ul_enc_ws).unwrap();
    ul.crc_plan()
        .extract_payload_into(&ul_sk, &mut ul_rec_payload, &mut ul_crc_ws);
    assert_eq!(ul_rec_payload, ul_payload);
}
