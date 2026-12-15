//! Comprehensive integration acceptance suite exercised exclusively through
//! public `polar` and ecosystem APIs across feature configurations.
#![forbid(unsafe_code)]

use core::error::Error as CoreError;

use fgf::Elem;
use linear_code::code::{Code, Dimension, Encoder as LinearEncoder, Gf1, Membership, Syndrome};
use polar::code::{
    AffineCode, Constraint, PolarCode, PolarPresentation, bits_to_word_into, word_to_bits_into,
};
use polar::construction::{
    FrozenSet, ReliabilityOrder, bec_log_odds, from_frozen_mask, from_information_set,
    gaussian_approximation, polarization_weight, polarization_weight_with_beta, reed_muller,
    rm_polar,
};
use polar::crc::Crc;
use polar::decode::{
    BatchScWorkspaces, BatchSclWorkspaces, Outcome, OuterCheckStatus, Report, ScDecoder,
    SclDecoder, decode_sc_batch_into, decode_scl_batch_into,
};
#[cfg(feature = "parallel")]
use polar::decode::{decode_sc_batch_par_into, decode_scl_batch_par_into};
use polar::encode::{Encoder, SystematicEncoder, extract_info_bits_into};
use polar::error::Error;
use polar::nr::Parameters;
use polar::precode::{DEFAULT_DEPENDENCY_LIMIT, Pac, ParityChecks};
use polar::rate::{
    Harq, MAX_EVIDENCE_OBS, RatePlan, dematch_into, transmit_bits_into, transmit_word_into,
};
use ratematch::RateMatchError;
use ratematch::schedule::{Coordinate, Schedule as RateSchedule, Shortening};
use sc_engine::{Error as EngineError, PathMetric, Rule, Traversal};
use softmetric::llr::Llr;

fn bpsk_llrs<L: Llr>(codeword: &[u8], amplitude: f32) -> Vec<L> {
    codeword
        .iter()
        .map(|&bit| L::from_f32(if bit == 0 { amplitude } else { -amplitude }))
        .collect()
}

/// Constructs `G_N = F^{otimes n}` explicitly by Kronecker product (`F = [[1, 0], [1, 1]]`).
fn build_arikan_matrix(n: usize) -> Vec<Vec<u8>> {
    assert!(n.is_power_of_two());
    let mut g = vec![vec![1u8]];
    let mut cur = 1usize;
    while cur < n {
        let next_n = cur * 2;
        let mut next = vec![vec![0u8; next_n]; next_n];
        for r in 0..cur {
            for c in 0..cur {
                let v = g[r][c];
                next[r][c] = v;
                next[cur + r][c] = v;
                next[cur + r][cur + c] = v;
            }
        }
        g = next;
        cur = next_n;
    }
    g
}

/// Multiplies a row vector `v` by dense matrix `m` over `GF(2)`.
fn mat_vec_mul_gf2(v: &[u8], m: &[Vec<u8>]) -> Vec<u8> {
    let cols = if m.is_empty() { 0 } else { m[0].len() };
    let mut out = vec![0u8; cols];
    for (&bit, row) in v.iter().zip(m) {
        if bit != 0 {
            for (dst, &cell) in out.iter_mut().zip(row) {
                *dst ^= cell;
            }
        }
    }
    out
}

/// Solves `A * x = b` over `GF(2)` for a square invertible `k x k` matrix `A`.
fn solve_gf2_linear(a_in: &[Vec<u8>], b_in: &[u8]) -> Vec<u8> {
    let k = b_in.len();
    if k == 0 {
        return Vec::new();
    }
    let mut mat = a_in.to_vec();
    let mut rhs = b_in.to_vec();

    for col in 0..k {
        let pivot = (col..k)
            .find(|&r| mat[r][col] == 1)
            .expect("systematic submatrix over GF(2) must be invertible");
        if pivot != col {
            mat.swap(pivot, col);
            rhs.swap(pivot, col);
        }
        let piv_rhs = rhs[col];
        let piv_row = mat[col].clone();
        for r in 0..k {
            if r != col && mat[r][col] == 1 {
                for (dst, &src) in mat[r].iter_mut().zip(&piv_row) {
                    *dst ^= src;
                }
                rhs[r] ^= piv_rhs;
            }
        }
    }
    rhs
}

/// Independent dense `GF(2)` matrix oracle for static systematic encoding:
/// solves `u_A * (G_N)_{A, A} = m ^ (f_F * (G_N)_{F, A})` and computes `x = u * G_N`.
fn dense_gf2_systematic_oracle(constraints: &[Constraint], message: &[u8]) -> Vec<u8> {
    let n = constraints.len();
    let g = build_arikan_matrix(n);

    let mut free = Vec::new();
    let mut frozen = Vec::new();
    let mut frozen_vals = Vec::new();
    for (idx, c) in constraints.iter().enumerate() {
        match c {
            Constraint::Free => free.push(idx),
            Constraint::FrozenZero => {
                frozen.push(idx);
                frozen_vals.push(0u8);
            }
            Constraint::FrozenOne => {
                frozen.push(idx);
                frozen_vals.push(1u8);
            }
            Constraint::Causal { .. } => panic!("oracle expects static constraints"),
        }
    }

    let k = free.len();
    assert_eq!(message.len(), k);

    // Since x = u * G_N, x_A = u_A * G_{A,A} ^ f_F * G_{F,A}.
    // Solve G_{A,A}^T * u_A^T = (m ^ offset)^T over GF(2).
    let mut rhs = message.to_vec();
    for (&f_idx, &f_val) in frozen.iter().zip(&frozen_vals) {
        if f_val != 0 {
            for (col_pos, &a_col) in free.iter().enumerate() {
                rhs[col_pos] ^= g[f_idx][a_col];
            }
        }
    }

    let mut sys_mat = vec![vec![0u8; k]; k];
    for (col_pos, &a_col) in free.iter().enumerate() {
        for (row_pos, &a_row) in free.iter().enumerate() {
            sys_mat[col_pos][row_pos] = g[a_row][a_col];
        }
    }

    let u_free = solve_gf2_linear(&sys_mat, &rhs);
    let mut u = vec![0u8; n];
    for (&f_idx, &f_val) in frozen.iter().zip(&frozen_vals) {
        u[f_idx] = f_val;
    }
    for (&a_idx, &val) in free.iter().zip(&u_free) {
        u[a_idx] = val;
    }

    mat_vec_mul_gf2(&u, &g)
}

#[test]
fn all_21_error_variants_constructed_via_public_apis() {
    let code4 = PolarCode::from_constraints(
        4,
        &[
            Constraint::FrozenZero,
            Constraint::Free,
            Constraint::Free,
            Constraint::Free,
        ],
    )
    .unwrap();
    let sc_dec4 = ScDecoder::new(&code4, Rule::MinSum, Traversal::Fast).unwrap();

    // 1. Engine(_)
    let err_engine = SclDecoder::new(&code4, 0, Rule::MinSum, Traversal::Fast).unwrap_err();
    assert_eq!(
        err_engine,
        Error::Engine(EngineError::InvalidListSize { size: 0 })
    );
    assert!(err_engine.source().is_some());

    // 2. RateMatch(_)
    let err_rate_match = RatePlan::new(
        &code4,
        RateSchedule::identity(4).unwrap(),
        Shortening::new(4, &[0]).unwrap(),
    )
    .unwrap_err();
    assert_eq!(
        err_rate_match,
        Error::RateMatch(RateMatchError::ShortenedTransmitted { index: 0 })
    );
    assert!(err_rate_match.source().is_some());

    // 3. GeometryOverflow { .. }
    let err_geometry = reed_muller(1, 100).unwrap_err();
    assert_eq!(
        err_geometry,
        Error::GeometryOverflow {
            count: 1,
            factor: 100,
        }
    );

    // 4. ReserveFailed { .. }
    let err_reserve = BatchScWorkspaces::<f32>::new(&sc_dec4, isize::MAX as usize).unwrap_err();
    assert!(matches!(err_reserve, Error::ReserveFailed { .. }));

    // 5. InvalidDimension { .. }
    let err_dimension =
        PolarCode::from_constraints(3, &[Constraint::Free, Constraint::Free, Constraint::Free])
            .unwrap_err();
    assert_eq!(
        err_dimension,
        Error::InvalidDimension {
            length: 3,
            dimension: 0,
        }
    );

    // 6. InvalidBit { .. }
    let mut word2 = [Elem::<Gf1>::ZERO; 2];
    let err_bit = bits_to_word_into(&[0, 2], &mut word2).unwrap_err();
    assert_eq!(err_bit, Error::InvalidBit { index: 1, value: 2 });

    // 7. InvalidRanking { .. }
    let err_ranking = ReliabilityOrder::from_ranking(&[0, 4, 1, 2]).unwrap_err();
    assert_eq!(
        err_ranking,
        Error::InvalidRanking {
            position: 1,
            index: 4,
        }
    );

    // 8. DuplicateIndex { .. }
    let err_dup = ReliabilityOrder::from_ranking(&[0, 2, 1, 2]).unwrap_err();
    assert_eq!(err_dup, Error::DuplicateIndex { index: 2 });

    // 9. InvalidReliability { .. }
    let err_reliability = bec_log_odds(8, f64::NAN).unwrap_err();
    assert_eq!(err_reliability, Error::InvalidReliability { index: 0 });

    // 10. NonLinearConstraint { .. }
    let err_nonlinear =
        PolarCode::from_constraints(2, &[Constraint::FrozenOne, Constraint::Free]).unwrap_err();
    assert_eq!(err_nonlinear, Error::NonLinearConstraint { index: 0 });

    // 11. InvalidPrecoder { .. }
    let err_precoder = Pac::new(&[0, 1]).unwrap_err();
    assert_eq!(err_precoder, Error::InvalidPrecoder { index: 0 });

    // 12. DependencyLimit { .. }
    let frozen8 = from_frozen_mask(&[true, true, true, false, true, false, false, false]).unwrap();
    let pac_1d = Pac::new(&[1, 1]).unwrap();
    let err_dep_limit = PolarCode::from_pac(&frozen8, &pac_1d, 6).unwrap_err();
    assert_eq!(
        err_dep_limit,
        Error::DependencyLimit {
            required: 7,
            limit: 6,
        }
    );

    // 13. InvalidCrc { .. }
    let err_crc = Crc::custom(0, 1, false, 0).unwrap_err();
    assert_eq!(err_crc, Error::InvalidCrc { degree: 0 });

    // 14. NonCausalParity { .. }
    let mut mask16 = [false; 16];
    mask16[..4].fill(true);
    let frozen16 = from_frozen_mask(&mask16).unwrap();
    let mut non_causal_perm: Vec<usize> = (0..12).collect();
    non_causal_perm.swap(0, 6);
    let non_causal_plan = polar::crc::CrcPlan::new(
        Crc::crc6(),
        polar::crc::InputInterleaver::from_permutation(&non_causal_perm).unwrap(),
        polar::crc::CrcPolicy::CausalAffine,
    )
    .unwrap();
    let err_noncausal = non_causal_plan
        .to_causal_constraints(&frozen16)
        .unwrap_err();
    assert!(matches!(
        err_noncausal,
        Error::NonCausalParity {
            target: 4,
            dependency: 5,
        }
    ));

    // 15. InvalidProfile { .. }
    let err_profile = Parameters::uplink(11, 100).unwrap_err();
    assert_eq!(err_profile, Error::InvalidProfile { k: 11, e: 100 });

    // 16. InsufficientPositions { .. }
    let ord4 = ReliabilityOrder::from_ranking(&[0, 1, 2, 3]).unwrap();
    let err_insuff =
        FrozenSet::from_order_excluding(&ord4, 3, &[false, true, true, false]).unwrap_err();
    assert_eq!(
        err_insuff,
        Error::InsufficientPositions {
            required: 3,
            available: 2,
        }
    );

    // 17. IncompatibleShortening { .. }
    let err_incompat_short = RatePlan::from_static_mask(
        &[false, false, true, false],
        RateSchedule::keep(4, &[0, 1, 3]).unwrap(),
        Shortening::new(4, &[2]).unwrap(),
    )
    .unwrap_err();
    assert_eq!(
        err_incompat_short,
        Error::IncompatibleShortening { coordinate: 3 }
    );

    // 18. FillerMismatch { .. }
    let short_plan4 = RatePlan::from_static_mask(
        &[false, false, true, true],
        RateSchedule::keep(4, &[0, 1, 3]).unwrap(),
        Shortening::new(4, &[2]).unwrap(),
    )
    .unwrap();
    let mut tx3 = [0u8; 3];
    let err_filler = transmit_bits_into(&short_plan4, &[0, 0, 1, 0], &mut tx3).unwrap_err();
    assert_eq!(err_filler, Error::FillerMismatch { coordinate: 2 });

    // 19. IncompatibleRound
    let mut harq = Harq::<f32>::new(&short_plan4).unwrap();
    let diff_frozen_plan = RatePlan::from_static_mask(
        &[true, false, true, true],
        RateSchedule::keep(4, &[1, 3]).unwrap(),
        Shortening::new(4, &[2]).unwrap(),
    )
    .unwrap();
    let err_incompat_round = harq.combine(&diff_frozen_plan, &[1.0, 2.0]).unwrap_err();
    assert_eq!(err_incompat_round, Error::IncompatibleRound);

    // 20. EvidenceCapacity
    let cap_plan = RatePlan::from_static_mask(
        &[false, false, true, true],
        RateSchedule::from_indices(4, &vec![0u32; (MAX_EVIDENCE_OBS as usize) + 1]).unwrap(),
        Shortening::new(4, &[2]).unwrap(),
    )
    .unwrap();
    let cap_rx = vec![0.5f32; cap_plan.tx_len()];
    let err_ev_cap = harq.combine(&cap_plan, &cap_rx).unwrap_err();
    assert_eq!(err_ev_cap, Error::EvidenceCapacity);

    // 21. ContradictoryEvidence { .. }
    let rep_plan2 = RatePlan::unshortened(RateSchedule::from_indices(2, &[0, 0]).unwrap()).unwrap();
    let mut dm2 = [0.0f32; 2];
    let err_contra =
        dematch_into(&rep_plan2, &[f32::INFINITY, f32::NEG_INFINITY], &mut dm2).unwrap_err();
    assert_eq!(err_contra, Error::ContradictoryEvidence { coordinate: 0 });

    // Verify Display is non-empty on all 21 and `.source()` matches wrapping contract.
    for err in [&err_engine, &err_rate_match] {
        assert!(!format!("{err}").is_empty());
        assert!(err.source().is_some());
    }
    let non_wrapping = [
        &err_geometry,
        &err_reserve,
        &err_dimension,
        &err_bit,
        &err_ranking,
        &err_dup,
        &err_reliability,
        &err_nonlinear,
        &err_precoder,
        &err_dep_limit,
        &err_crc,
        &err_noncausal,
        &err_profile,
        &err_insuff,
        &err_incompat_short,
        &err_filler,
        &err_incompat_round,
        &err_ev_cap,
        &err_contra,
    ];
    for err in non_wrapping {
        assert!(!format!("{err}").is_empty());
        assert!(err.source().is_none(), "unexpected source on {err:?}");
    }
}

fn exercise_endpoint<C: PolarPresentation + Sync>(
    code: &C,
    n: usize,
    k: usize,
    msg: &[u8],
    rate_plan: &RatePlan,
) {
    assert_eq!(msg.len(), k);
    let enc = Encoder::new(code);
    let sys = SystematicEncoder::new(code).unwrap();
    let mut enc_ws = enc.workspace().unwrap();
    let mut u = vec![0u8; n];
    let mut x_non_sys = vec![0u8; n];
    let mut x_sys = vec![0u8; n];
    enc.encode_u_into(msg, &mut u).unwrap();
    enc.encode_bits_into(msg, &mut x_non_sys, &mut enc_ws)
        .unwrap();
    sys.encode_bits_into(msg, &mut x_sys, &mut enc_ws).unwrap();

    let mut msg_elems = vec![Elem::<Gf1>::ZERO; k];
    bits_to_word_into(msg, &mut msg_elems).unwrap();
    let mut word_non_sys = vec![Elem::<Gf1>::ZERO; n];
    let mut word_sys = vec![Elem::<Gf1>::ZERO; n];
    enc.encode_into(&msg_elems, &mut word_non_sys, &mut enc_ws)
        .unwrap();
    sys.encode_into(&msg_elems, &mut word_sys, &mut enc_ws)
        .unwrap();

    let mut extracted = vec![0u8; k];
    extract_info_bits_into(code, &u, &mut extracted, &mut enc_ws).unwrap();
    assert_eq!(extracted, msg);
    sys.extract_info_bits_into(&x_sys, &mut extracted).unwrap();
    assert_eq!(extracted, msg);

    // Transmit & dematch round-trip over RatePlan.
    let mut tx_bits = vec![0u8; rate_plan.tx_len()];
    let mut tx_word = vec![Elem::<Gf1>::ZERO; rate_plan.tx_len()];
    transmit_bits_into(rate_plan, &x_sys, &mut tx_bits).unwrap();
    transmit_word_into(rate_plan, &word_sys, &mut tx_word).unwrap();
    let rx_f32 = bpsk_llrs::<f32>(&tx_bits, 5.0);
    let rx_i8 = bpsk_llrs::<i8>(&tx_bits, 10.0);
    let mut dm_f32 = vec![0.0f32; n];
    let mut dm_i8 = vec![0i8; n];
    dematch_into(rate_plan, &rx_f32, &mut dm_f32).unwrap();
    dematch_into(rate_plan, &rx_i8, &mut dm_i8).unwrap();

    let mut harq = Harq::<f32>::new(rate_plan).unwrap();
    harq.combine(rate_plan, &rx_f32).unwrap();
    assert_eq!(harq.rounds(), 1);
    assert_eq!(harq.channel(), dm_f32.as_slice());

    // SC & SCL single-frame + batch decoding.
    let sc_dec = ScDecoder::new(code, Rule::MinSum, Traversal::Fast).unwrap();
    let scl_dec = SclDecoder::new(code, 2, Rule::MinSum, Traversal::Fast).unwrap();
    let mut sc_ws = sc_dec.workspace::<f32>().unwrap();
    let mut scl_ws = scl_dec.workspace::<f32>().unwrap();

    let mut u_sc = vec![0u8; n];
    let mut u_scl = vec![0u8; n];
    let r_sc = sc_dec
        .decode_into(harq.channel(), &mut sc_ws, &mut u_sc)
        .unwrap();
    let r_scl = scl_dec
        .decode_checked_into(harq.channel(), None, &mut scl_ws, &mut u_scl)
        .unwrap()
        .unwrap();
    assert!(r_sc.is_verified());
    assert_eq!(r_scl.outer_check, OuterCheckStatus::NotRequested);

    let mut u_expected = vec![0u8; n];
    let mut u_check_ws = sc_dec.workspace::<f32>().unwrap();
    let ch_sys_f32 = bpsk_llrs::<f32>(&x_sys, 6.0);
    sc_dec
        .decode_into(&ch_sys_f32, &mut u_check_ws, &mut u_expected)
        .unwrap();
    assert_eq!(u_sc, u_expected);
    assert_eq!(u_scl, u_expected);

    let mut x_rebuilt = u_scl.clone();
    sc_engine::tree::polar_transform_in_place(&mut x_rebuilt);
    assert_eq!(x_rebuilt, x_sys);
    let mut recovered_sys = vec![0u8; k];
    sys.extract_info_bits_into(&x_rebuilt, &mut recovered_sys)
        .unwrap();
    assert_eq!(recovered_sys, msg);

    let mut u_nonsys_dec = vec![0u8; n];
    sc_dec
        .decode_into(
            &bpsk_llrs::<f32>(&x_non_sys, 6.0),
            &mut sc_ws,
            &mut u_nonsys_dec,
        )
        .unwrap();
    let mut recovered_nonsys = vec![0u8; k];
    extract_info_bits_into(code, &u_nonsys_dec, &mut recovered_nonsys, &mut enc_ws).unwrap();
    assert_eq!(recovered_nonsys, msg);

    // Batch SC & SCL (empty batch and 2-frame batch, plus parallel equivalence).
    let mut b_sc_empty = BatchScWorkspaces::<f32>::new(&sc_dec, 0).unwrap();
    decode_sc_batch_into(&sc_dec, &[], &mut b_sc_empty, &mut [], &mut []);
    let mut b_scl_empty = BatchSclWorkspaces::<f32>::new(&scl_dec, 0).unwrap();
    decode_scl_batch_into(&scl_dec, &[], None, &mut b_scl_empty, &mut [], &mut []);

    let frames = 2usize;
    let mut batch_ch = Vec::with_capacity(frames * n);
    batch_ch.extend_from_slice(&ch_sys_f32);
    batch_ch.extend_from_slice(harq.channel());

    let mut b_sc_ws = BatchScWorkspaces::<f32>::new(&sc_dec, 2).unwrap();
    let mut b_scl_ws = BatchSclWorkspaces::<f32>::new(&scl_dec, 2).unwrap();
    let mut out_sc_batch = vec![9u8; frames * n];
    let mut out_scl_batch = vec![9u8; frames * n];
    let dummy_err = || Err(Error::InvalidBit { index: 0, value: 9 });
    let mut res_sc_batch = vec![dummy_err(); frames];
    let mut res_scl_batch = vec![dummy_err(); frames];
    decode_sc_batch_into(
        &sc_dec,
        &batch_ch,
        &mut b_sc_ws,
        &mut out_sc_batch,
        &mut res_sc_batch,
    );
    decode_scl_batch_into(
        &scl_dec,
        &batch_ch,
        None,
        &mut b_scl_ws,
        &mut out_scl_batch,
        &mut res_scl_batch,
    );
    assert_eq!(&out_sc_batch[..n], u_expected.as_slice());
    assert_eq!(&out_scl_batch[..n], u_expected.as_slice());

    #[cfg(feature = "parallel")]
    {
        let mut par_sc_ws = BatchScWorkspaces::<f32>::new(&sc_dec, 2).unwrap();
        let mut par_scl_ws = BatchSclWorkspaces::<f32>::new(&scl_dec, 2).unwrap();
        let mut out_sc_par = vec![9u8; frames * n];
        let mut out_scl_par = vec![9u8; frames * n];
        let mut res_sc_par = vec![dummy_err(); frames];
        let mut res_scl_par = vec![dummy_err(); frames];
        decode_sc_batch_par_into(
            &sc_dec,
            &batch_ch,
            &mut par_sc_ws,
            &mut out_sc_par,
            &mut res_sc_par,
        );
        decode_scl_batch_par_into(
            &scl_dec,
            &batch_ch,
            None,
            &mut par_scl_ws,
            &mut out_scl_par,
            &mut res_scl_par,
        );
        assert_eq!(out_sc_par, out_sc_batch);
        assert_eq!(res_sc_par, res_sc_batch);
        assert_eq!(out_scl_par, out_scl_batch);
        assert_eq!(res_scl_par, res_scl_batch);
    }
}

#[test]
fn endpoint_configs_no_std_compatible() {
    // N = 1, K = 0 (PolarCode + AffineCode + full shortening)
    let p1_k0 = PolarCode::from_constraints(1, &[Constraint::FrozenZero]).unwrap();
    assert_eq!(Code::length(&p1_k0), 1);
    assert_eq!(Dimension::dimension(&p1_k0), 0);
    assert_eq!(Syndrome::check_count(&p1_k0), 1);
    let mut chk1 = p1_k0.check_workspace().unwrap();
    assert!(p1_k0.contains_bits_into(&[0], &mut chk1).unwrap());
    assert!(!p1_k0.contains_bits_into(&[1], &mut chk1).unwrap());
    let rp_1_0_short = RatePlan::new(
        &p1_k0,
        RateSchedule::keep(1, &[]).unwrap(),
        Shortening::new(1, &[0]).unwrap(),
    )
    .unwrap();
    exercise_endpoint(&p1_k0, 1, 0, &[], &rp_1_0_short);
    let rp_1_0_unsh = RatePlan::unshortened(RateSchedule::identity(1).unwrap()).unwrap();
    exercise_endpoint(&p1_k0, 1, 0, &[], &rp_1_0_unsh);

    let a1_k0 = AffineCode::from_constraints(1, &[Constraint::FrozenOne]).unwrap();
    assert!(!a1_k0.contains_bits_into(&[0], &mut chk1).unwrap());
    assert!(a1_k0.contains_bits_into(&[1], &mut chk1).unwrap());
    let mut syn1 = [0u8; 1];
    a1_k0
        .syndrome_bits_into(&[0], &mut syn1, &mut chk1)
        .unwrap();
    assert_eq!(syn1, [1]);
    assert_eq!(
        RatePlan::new_affine(
            &a1_k0,
            RateSchedule::keep(1, &[]).unwrap(),
            Shortening::new(1, &[0]).unwrap(),
        )
        .unwrap_err(),
        Error::IncompatibleShortening { coordinate: 0 }
    );
    let rp_a1_0 = RatePlan::new_affine(
        &a1_k0,
        RateSchedule::identity(1).unwrap(),
        Shortening::new(1, &[]).unwrap(),
    )
    .unwrap();
    exercise_endpoint(&a1_k0, 1, 0, &[], &rp_a1_0);

    // N = 1, K = 1
    let p1_k1 = PolarCode::from_constraints(1, &[Constraint::Free]).unwrap();
    assert_eq!(Code::length(&p1_k1), 1);
    assert_eq!(Dimension::dimension(&p1_k1), 1);
    assert_eq!(Syndrome::check_count(&p1_k1), 0);
    let rp_1_1 = RatePlan::unshortened(RateSchedule::identity(1).unwrap()).unwrap();
    exercise_endpoint(&p1_k1, 1, 1, &[1], &rp_1_1);
    let a1_k1 = AffineCode::from_polar_code(p1_k1.clone());
    exercise_endpoint(&a1_k1, 1, 1, &[0], &rp_1_1);

    // N = 8, K = 0 (PolarCode + AffineCode with FrozenOne at index 0 -> x[1..8] == 0)
    let p8_k0 = PolarCode::from_frozen_set(&from_frozen_mask(&[true; 8]).unwrap()).unwrap();
    assert_eq!(Dimension::dimension(&p8_k0), 0);
    let mut chk8 = p8_k0.check_workspace().unwrap();
    assert!(p8_k0.contains_bits_into(&[0; 8], &mut chk8).unwrap());
    let rp_8_0_short = RatePlan::new(
        &p8_k0,
        RateSchedule::keep(8, &[0, 1]).unwrap(),
        Shortening::new(8, &[2, 3, 4, 5, 6, 7]).unwrap(),
    )
    .unwrap();
    exercise_endpoint(&p8_k0, 8, 0, &[], &rp_8_0_short);

    let mut aff8_constraints = vec![Constraint::FrozenZero; 8];
    aff8_constraints[0] = Constraint::FrozenOne;
    let a8_k0 = AffineCode::from_constraints(8, &aff8_constraints).unwrap();
    let rp_a8_0 = RatePlan::new_affine(
        &a8_k0,
        RateSchedule::keep(8, &[0]).unwrap(),
        Shortening::new(8, &[1, 2, 3, 4, 5, 6, 7]).unwrap(),
    )
    .unwrap();
    exercise_endpoint(&a8_k0, 8, 0, &[], &rp_a8_0);

    // N = 8, K = 8 (PolarCode + AffineCode)
    let p8_k8 = PolarCode::from_frozen_set(&from_frozen_mask(&[false; 8]).unwrap()).unwrap();
    assert_eq!(Dimension::dimension(&p8_k8), 8);
    assert_eq!(Syndrome::check_count(&p8_k8), 0);
    let rp_8_8 = RatePlan::unshortened(RateSchedule::identity(8).unwrap()).unwrap();
    let msg8 = [1u8, 0, 1, 1, 0, 0, 1, 0];
    exercise_endpoint(&p8_k8, 8, 8, &msg8, &rp_8_8);
    let a8_k8 = AffineCode::from_polar_code(p8_k8);
    exercise_endpoint(&a8_k8, 8, 8, &msg8, &rp_8_8);
}

#[test]
fn systematic_encoder_matches_dense_gf2_matrix_oracle() {
    // 1. Irregular masks at N = 8, 16, 32 (both PolarCode and FrozenOne AffineCode).
    let irregular_cases: Vec<(usize, Vec<usize>, Vec<usize>)> = vec![
        (8, vec![0, 3, 4, 7], vec![1, 5]),
        (8, vec![1, 2, 6], vec![0, 4]),
        (16, vec![0, 2, 5, 6, 9, 11, 12, 15], vec![1, 4, 10, 13]),
        (
            32,
            vec![0, 3, 7, 8, 11, 14, 17, 20, 23, 25, 29, 30, 31],
            vec![1, 5, 12, 19, 26],
        ),
    ];

    for (n, free_set, frozen_ones) in irregular_cases {
        let mut linear_constraints = vec![Constraint::FrozenZero; n];
        let mut affine_constraints = vec![Constraint::FrozenZero; n];
        for &idx in &free_set {
            linear_constraints[idx] = Constraint::Free;
            affine_constraints[idx] = Constraint::Free;
        }
        for &idx in &frozen_ones {
            affine_constraints[idx] = Constraint::FrozenOne;
        }

        let lin_code = PolarCode::from_constraints(n, &linear_constraints).unwrap();
        let aff_code = AffineCode::from_constraints(n, &affine_constraints).unwrap();
        let sys_lin = SystematicEncoder::new(&lin_code).unwrap();
        let sys_aff = SystematicEncoder::new(&aff_code).unwrap();
        let mut ws = sys_lin.workspace().unwrap();
        let mut chk_lin = lin_code.check_workspace().unwrap();
        let mut chk_aff = aff_code.check_workspace().unwrap();

        let k = free_set.len();
        for trial in 0..4usize {
            let msg: Vec<u8> = (0..k)
                .map(|j| u8::from(((j * 7 + trial * 3 + 1) & 2) != 0))
                .collect();

            let mut x_lin = vec![9u8; n];
            sys_lin.encode_bits_into(&msg, &mut x_lin, &mut ws).unwrap();
            let oracle_lin = dense_gf2_systematic_oracle(&linear_constraints, &msg);
            assert_eq!(x_lin, oracle_lin);
            assert!(lin_code.contains_bits_into(&x_lin, &mut chk_lin).unwrap());
            for (j, &coord) in free_set.iter().enumerate() {
                assert_eq!(x_lin[coord], msg[j]);
            }

            let mut x_aff = vec![9u8; n];
            sys_aff.encode_bits_into(&msg, &mut x_aff, &mut ws).unwrap();
            let oracle_aff = dense_gf2_systematic_oracle(&affine_constraints, &msg);
            assert_eq!(x_aff, oracle_aff);
            assert!(aff_code.contains_bits_into(&x_aff, &mut chk_aff).unwrap());
            for (j, &coord) in free_set.iter().enumerate() {
                assert_eq!(x_aff[coord], msg[j]);
            }
        }
    }

    // 2. N = 64 irregular polar code & FrozenOne affine coset via LinearEncoder trait.
    let n = 64usize;
    let mut constraints64_lin = Vec::with_capacity(n);
    let mut constraints64_aff = Vec::with_capacity(n);
    for i in 0..n {
        let is_free = i.count_ones() >= 4 || (i % 7 == 3) || i == 6 || i == 25;
        if is_free {
            constraints64_lin.push(Constraint::Free);
            constraints64_aff.push(Constraint::Free);
        } else {
            constraints64_lin.push(Constraint::FrozenZero);
            if i.is_multiple_of(5) {
                constraints64_aff.push(Constraint::FrozenOne);
            } else {
                constraints64_aff.push(Constraint::FrozenZero);
            }
        }
    }
    let code64_lin = PolarCode::from_constraints(n, &constraints64_lin).unwrap();
    let code64_aff = AffineCode::from_constraints(n, &constraints64_aff).unwrap();
    let sys64_lin = SystematicEncoder::new(&code64_lin).unwrap();
    let sys64_aff = SystematicEncoder::new(&code64_aff).unwrap();
    let mut ws64 = LinearEncoder::encoder_workspace(&sys64_lin).unwrap();
    let mut chk64 = code64_lin.membership_workspace().unwrap();
    let mut chk64_aff = code64_aff.check_workspace().unwrap();
    let k64 = Dimension::dimension(&code64_lin);

    let msg64: Vec<u8> = (0..k64)
        .map(|j| u8::from((j * 11 + 2).is_multiple_of(3)))
        .collect();
    let mut cw64_lin = vec![0u8; n];
    sys64_lin
        .encode_bits_into(&msg64, &mut cw64_lin, &mut ws64)
        .unwrap();
    assert_eq!(
        cw64_lin,
        dense_gf2_systematic_oracle(&constraints64_lin, &msg64)
    );
    assert!(
        code64_lin
            .contains_bits_into(&cw64_lin, &mut chk64)
            .unwrap()
    );

    let mut msg64_elems = vec![Elem::<Gf1>::ZERO; k64];
    bits_to_word_into(&msg64, &mut msg64_elems).unwrap();
    let mut cw64_elems = vec![Elem::<Gf1>::ZERO; n];
    LinearEncoder::encode_into(&sys64_lin, &msg64_elems, &mut cw64_elems, &mut ws64).unwrap();
    assert!(code64_lin.contains(&cw64_elems, &mut chk64).unwrap());
    let mut syn64 = vec![Elem::<Gf1>::ONE; Syndrome::check_count(&code64_lin)];
    let mut syn64_ws = code64_lin.syndrome_workspace().unwrap();
    code64_lin
        .syndrome_into(&cw64_elems, &mut syn64, &mut syn64_ws)
        .unwrap();
    assert_eq!(
        syn64,
        vec![Elem::<Gf1>::ZERO; Syndrome::check_count(&code64_lin)]
    );

    let mut cw64_round = vec![0u8; n];
    word_to_bits_into(&cw64_elems, &mut cw64_round);
    assert_eq!(cw64_round, cw64_lin);

    let mut cw64_aff = vec![0u8; n];
    sys64_aff
        .encode_bits_into(&msg64, &mut cw64_aff, &mut ws64)
        .unwrap();
    assert_eq!(
        cw64_aff,
        dense_gf2_systematic_oracle(&constraints64_aff, &msg64)
    );
    assert!(
        code64_aff
            .contains_bits_into(&cw64_aff, &mut chk64_aff)
            .unwrap()
    );
}

#[test]
fn all_five_constructions_and_orders() {
    // 1. BEC Bhattacharyya log-odds
    let bec_ord = bec_log_odds(8, 0.5).unwrap();
    assert_eq!(bec_ord.as_slice(), &[0, 1, 2, 4, 3, 5, 6, 7]);
    assert_eq!(bec_ord.rank_of(7), Some(7));
    assert_eq!(bec_log_odds(4, 0.0).unwrap().as_slice(), &[0, 1, 2, 3]);
    assert_eq!(bec_log_odds(4, 1.0).unwrap().as_slice(), &[0, 1, 2, 3]);

    // 2. Polarization weight (default & custom beta)
    let pw_ord = polarization_weight(8).unwrap();
    assert_eq!(pw_ord.as_slice(), &[0, 1, 2, 4, 3, 5, 6, 7]);
    let pw_beta2 = polarization_weight_with_beta(16, 2.0).unwrap();
    let expected16: Vec<u32> = (0..16).collect();
    assert_eq!(pw_beta2.as_slice(), expected16.as_slice());

    // 3. Gaussian approximation (standard & deep LogMean underflow regime)
    let ga_ord = gaussian_approximation(8, 2.0).unwrap();
    assert_eq!(ga_ord.as_slice(), &[0, 1, 2, 4, 3, 5, 6, 7]);
    let ga_deep = gaussian_approximation(64, 1.0e-13).unwrap();
    assert_eq!(ga_deep.as_slice()[0], 0);
    assert_eq!(ga_deep.as_slice()[63], 63);

    // 4. Reed-Muller
    let rm14 = reed_muller(1, 4).unwrap();
    assert_eq!(rm14.length(), 16);
    assert_eq!(rm14.dimension(), 5);
    assert_eq!(rm14.info_indices(), &[7, 11, 13, 14, 15]);

    // 5. RM-Polar with ReliabilityOrder tie-breaking
    let rev = ReliabilityOrder::from_ranking(&[7, 6, 5, 4, 3, 2, 1, 0]).unwrap();
    let rm_pol_nat = rm_polar(8, 3, &pw_ord).unwrap();
    let rm_pol_rev = rm_polar(8, 3, &rev).unwrap();
    assert_eq!(rm_pol_nat.info_indices(), &[5, 6, 7]);
    assert_eq!(rm_pol_rev.info_indices(), &[3, 5, 7]);

    // FrozenSet constructors & score-based ReliabilityOrder tie-breaking
    let score_asc = ReliabilityOrder::from_scores_ascending(&[1.0, 0.0, 1.0, 2.0]).unwrap();
    assert_eq!(score_asc.as_slice(), &[1, 0, 2, 3]);
    let score_desc = ReliabilityOrder::from_scores_descending(&[1.0, 2.0, 1.0, 0.0]).unwrap();
    assert_eq!(score_desc.as_slice(), &[1, 0, 2, 3]);
    let fs_info = from_information_set(8, &[7, 5, 6]).unwrap();
    assert_eq!(fs_info, rm_pol_nat);
    let fs_ga = FrozenSet::from_order(&ga_deep, 32).unwrap();
    assert_eq!(fs_ga.dimension(), 32);
    assert_eq!(fs_ga.frozen_count(), 32);

    // Full encode/decode round-trip across GA and RM-polar constructions.
    for frozen in [rm14, fs_ga] {
        let code = PolarCode::from_frozen_set(&frozen).unwrap();
        let enc = Encoder::new(&code);
        let mut enc_ws = enc.workspace().unwrap();
        let k = Dimension::dimension(&code);
        let n = Code::length(&code);
        let msg: Vec<u8> = (0..k)
            .map(|i| u8::from((i * 3 + 1).is_multiple_of(4)))
            .collect();
        let mut x = vec![0u8; n];
        let mut u_exp = vec![0u8; n];
        enc.encode_bits_into(&msg, &mut x, &mut enc_ws).unwrap();
        enc.encode_u_into(&msg, &mut u_exp).unwrap();
        let dec = ScDecoder::new(&code, Rule::Exact, Traversal::Fast).unwrap();
        let mut dec_ws = dec.workspace::<f32>().unwrap();
        let mut u_out = vec![0u8; n];
        let res = dec
            .decode_into(&bpsk_llrs::<f32>(&x, 5.0), &mut dec_ws, &mut u_out)
            .unwrap();
        assert!(res.is_verified());
        assert_eq!(u_out, u_exp);
    }
}

#[test]
fn pac_and_parity_checks_round_trip_and_limits() {
    // 1. PAC precoder: convolve_into <-> recover_v_into, inverse_taps, DependencyLimit, from_pac.
    let pac = Pac::new(&[1, 0, 1, 1, 0, 1, 1]).unwrap();
    assert_eq!(pac.degree(), 6);
    assert_eq!(pac.taps(), &[1, 0, 1, 1, 0, 1, 1]);

    let frozen16 = reed_muller(1, 4).unwrap();
    let req_deps = pac.count_affine_dependencies(&frozen16).unwrap();
    assert!(req_deps > 0);
    assert_eq!(
        PolarCode::from_pac(&frozen16, &pac, req_deps - 1).unwrap_err(),
        Error::DependencyLimit {
            required: req_deps,
            limit: req_deps - 1,
        }
    );

    let pac_code = PolarCode::from_pac(&frozen16, &pac, DEFAULT_DEPENDENCY_LIMIT).unwrap();
    assert!(!pac_code.is_static());
    assert_eq!(pac_code.pac(), Some(&pac));
    let mut v = vec![0u8; 16];
    let msg_pac = [1u8, 0, 1, 1, 0];
    for (&coord, &bit) in pac_code.free_indices().iter().zip(&msg_pac) {
        v[coord as usize] = bit;
    }
    let mut u_conv = vec![0u8; 16];
    let mut v_rec = vec![0u8; 16];
    pac.convolve_into(&v, &mut u_conv);
    pac.recover_v_into(&u_conv, &mut v_rec);
    assert_eq!(v_rec, v);

    let h_inv = pac.inverse_taps(16).unwrap();
    assert_eq!(h_inv[0], 1);

    let pac_enc = Encoder::new(&pac_code);
    let mut pac_enc_ws = pac_enc.workspace().unwrap();
    let mut pac_chk_ws = pac_code.check_workspace().unwrap();
    let mut x_pac = [0u8; 16];
    pac_enc
        .encode_bits_into(&msg_pac, &mut x_pac, &mut pac_enc_ws)
        .unwrap();
    assert!(
        pac_code
            .contains_bits_into(&x_pac, &mut pac_chk_ws)
            .unwrap()
    );
    let mut syn_pac = vec![1u8; Syndrome::check_count(&pac_code)];
    pac_code
        .syndrome_bits_into(&x_pac, &mut syn_pac, &mut pac_chk_ws)
        .unwrap();
    assert!(syn_pac.iter().all(|&b| b == 0));

    let pac_sc = ScDecoder::new(&pac_code, Rule::MinSum, Traversal::Fast).unwrap();
    let pac_scl = SclDecoder::new(&pac_code, 4, Rule::Exact, Traversal::Canonical).unwrap();
    let mut sc_ws = pac_sc.workspace::<i8>().unwrap();
    let mut scl_ws = pac_scl.workspace::<f32>().unwrap();
    let mut u_sc = [0u8; 16];
    let mut u_scl = [0u8; 16];
    pac_sc
        .decode_into(&bpsk_llrs::<i8>(&x_pac, 10.0), &mut sc_ws, &mut u_sc)
        .unwrap();
    pac_scl
        .decode_into(&bpsk_llrs::<f32>(&x_pac, 5.0), &mut scl_ws, &mut u_scl)
        .unwrap();
    assert_eq!(u_sc.as_slice(), u_conv.as_slice());
    assert_eq!(u_scl.as_slice(), u_conv.as_slice());

    let mut rec_msg = [0u8; 5];
    extract_info_bits_into(&pac_code, &u_scl, &mut rec_msg, &mut pac_enc_ws).unwrap();
    assert_eq!(rec_msg, msg_pac);

    // 2. ParityChecks: new_cyclic_5 + from_constraints + PolarCode::from_parity_checks.
    let pc = ParityChecks::new_cyclic_5(16, &[5, 7, 9, 10, 12, 13], &[11, 14, 15]).unwrap();
    let rebuilt_pc = ParityChecks::from_constraints(16, pc.constraints()).unwrap();
    assert_eq!(rebuilt_pc, pc);
    let pc_code = PolarCode::from_parity_checks(&pc).unwrap();
    assert_eq!(pc_code.pc_coords(), pc.check_coords());

    let pc_enc = Encoder::new(&pc_code);
    let mut pc_enc_ws = pc_enc.workspace().unwrap();
    let mut pc_chk_ws = pc_code.check_workspace().unwrap();
    let msg_pc = [1u8, 1, 0, 1, 0, 1];
    let mut x_pc = [0u8; 16];
    let mut u_pc = [0u8; 16];
    pc_enc
        .encode_bits_into(&msg_pc, &mut x_pc, &mut pc_enc_ws)
        .unwrap();
    pc_enc.encode_u_into(&msg_pc, &mut u_pc).unwrap();
    assert!(pc_code.contains_bits_into(&x_pc, &mut pc_chk_ws).unwrap());

    let pc_scl = SclDecoder::new(&pc_code, 4, Rule::MinSum, Traversal::Fast).unwrap();
    let mut pc_scl_ws = pc_scl.workspace::<i16>().unwrap();
    let mut u_pc_dec = [0u8; 16];
    pc_scl
        .decode_into(
            &bpsk_llrs::<i16>(&x_pc, 200.0),
            &mut pc_scl_ws,
            &mut u_pc_dec,
        )
        .unwrap();
    assert_eq!(u_pc_dec, u_pc);
    let mut rec_pc = [0u8; 6];
    extract_info_bits_into(&pc_code, &u_pc_dec, &mut rec_pc, &mut pc_enc_ws).unwrap();
    assert_eq!(rec_pc, msg_pc);
}

#[test]
fn crc_policies_post_list_and_causal_affine_with_batches() {
    // 1. CrcPolicy::PostList: rank > 0 recovery, checked miss, tentative fallback, batch.
    let crc4 = Crc::custom(4, 0b10011, false, 0).unwrap();
    let ilv = polar::crc::InputInterleaver::identity(6).unwrap();
    let post_plan = polar::crc::CrcPlan::new(crc4, ilv, polar::crc::CrcPolicy::PostList).unwrap();
    let frozen8 =
        from_frozen_mask(&[true, true, false, false, false, false, false, false]).unwrap();
    let code8 = PolarCode::from_frozen_set(&frozen8).unwrap();

    let mut crc_ws = post_plan.workspace().unwrap();
    let payload = [1u8, 0];
    let mut msg_k = [0u8; 6];
    post_plan
        .encode_into(&payload, &mut msg_k, &mut crc_ws)
        .unwrap();

    let enc = Encoder::new(&code8);
    let mut enc_ws = enc.workspace().unwrap();
    let mut x8 = [0u8; 8];
    let mut u8_exp = [0u8; 8];
    enc.encode_bits_into(&msg_k, &mut x8, &mut enc_ws).unwrap();
    enc.encode_u_into(&msg_k, &mut u8_exp).unwrap();

    let mut ch_rank_gt0 = bpsk_llrs::<f32>(&x8, 10.0);
    ch_rank_gt0[0] = if x8[0] == 0 { -2.0 } else { 2.0 };
    ch_rank_gt0[2] = if x8[2] == 0 { -2.0 } else { 2.0 };

    let scl = SclDecoder::new(&code8, 4, Rule::MinSum, Traversal::Fast).unwrap();
    let sc = ScDecoder::new(&code8, Rule::MinSum, Traversal::Fast).unwrap();
    let mut scl_ws = scl.workspace::<f32>().unwrap();
    let mut out_u = [0u8; 8];
    let rep = scl
        .decode_checked_into(&ch_rank_gt0, Some(&post_plan), &mut scl_ws, &mut out_u)
        .unwrap()
        .unwrap();
    assert_eq!(rep.outer_check, OuterCheckStatus::Passed);
    assert!(rep.selected_rank > 0);
    assert!(matches!(rep.path_metric, PathMetric::Real(_)));
    assert_eq!(out_u, u8_exp);

    let outcome_pass = scl
        .decode_crc_into(&ch_rank_gt0, &post_plan, &mut scl_ws, &mut out_u)
        .unwrap();
    assert!(outcome_pass.is_verified());

    let mut rec_k = [0u8; 6];
    let mut rec_payload = [0u8; 2];
    extract_info_bits_into(&code8, &out_u, &mut rec_k, &mut enc_ws).unwrap();
    post_plan.extract_payload_into(&rec_k, &mut rec_payload, &mut crc_ws);
    assert_eq!(rec_payload, payload);

    // All survivors fail CRC on [-10.0; 8].
    let ch_miss = [-10.0f32; 8];
    let mut sentinel = [0x5Au8; 8];
    assert_eq!(
        scl.decode_checked_into(&ch_miss, Some(&post_plan), &mut scl_ws, &mut sentinel)
            .unwrap(),
        None
    );
    assert_eq!(sentinel, [0x5Au8; 8]);
    let tent = scl
        .decode_crc_into(&ch_miss, &post_plan, &mut scl_ws, &mut out_u)
        .unwrap();
    assert!(!tent.is_verified());
    assert_eq!(
        tent,
        Outcome::Tentative(Report {
            surviving_paths: 4,
            selected_rank: 0,
            path_metric: tent.report().path_metric,
            outer_check: OuterCheckStatus::Failed,
        })
    );

    // Serial + parallel batch across mixed frames (rank0 pass, rank>0 pass, miss, EmptySupport).
    let mut batch_ch = Vec::with_capacity(4 * 8);
    batch_ch.extend_from_slice(&bpsk_llrs::<f32>(&x8, 8.0));
    batch_ch.extend_from_slice(&ch_rank_gt0);
    batch_ch.extend_from_slice(&ch_miss);
    batch_ch.extend_from_slice(&[
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::INFINITY,
        f32::INFINITY,
        f32::INFINITY,
        f32::INFINITY,
        f32::INFINITY,
        f32::INFINITY,
    ]);

    let dummy_err = || Err(Error::InvalidBit { index: 0, value: 9 });
    let mut sc_bws = BatchScWorkspaces::<f32>::new(&sc, 3).unwrap();
    let mut scl_bws = BatchSclWorkspaces::<f32>::new(&scl, 3).unwrap();
    let mut out_sc_seq = vec![0xAAu8; 4 * 8];
    let mut res_sc_seq = vec![dummy_err(); 4];
    let mut out_scl_seq = vec![0x55u8; 4 * 8];
    let mut res_scl_seq = vec![dummy_err(); 4];
    decode_sc_batch_into(
        &sc,
        &batch_ch,
        &mut sc_bws,
        &mut out_sc_seq,
        &mut res_sc_seq,
    );
    decode_scl_batch_into(
        &scl,
        &batch_ch,
        Some(&post_plan),
        &mut scl_bws,
        &mut out_scl_seq,
        &mut res_scl_seq,
    );
    assert!(res_scl_seq[0].as_ref().unwrap().is_verified());
    assert!(res_scl_seq[1].as_ref().unwrap().is_verified());
    assert!(!res_scl_seq[2].as_ref().unwrap().is_verified());
    assert!(matches!(
        res_scl_seq[3],
        Err(Error::Engine(EngineError::EmptySupport { .. }))
    ));
    assert_eq!(&out_scl_seq[24..32], &[0x55u8; 8]);
    assert!(matches!(
        res_sc_seq[3],
        Err(Error::Engine(EngineError::EmptySupport { .. }))
    ));
    assert_eq!(&out_sc_seq[24..32], &[0xAAu8; 8]);

    #[cfg(feature = "parallel")]
    {
        let mut sc_pws = BatchScWorkspaces::<f32>::new(&sc, 3).unwrap();
        let mut scl_pws = BatchSclWorkspaces::<f32>::new(&scl, 3).unwrap();
        let mut out_sc_par = vec![0xAAu8; 4 * 8];
        let mut res_sc_par = vec![dummy_err(); 4];
        let mut out_scl_par = vec![0x55u8; 4 * 8];
        let mut res_scl_par = vec![dummy_err(); 4];
        decode_sc_batch_par_into(
            &sc,
            &batch_ch,
            &mut sc_pws,
            &mut out_sc_par,
            &mut res_sc_par,
        );
        decode_scl_batch_par_into(
            &scl,
            &batch_ch,
            Some(&post_plan),
            &mut scl_pws,
            &mut out_scl_par,
            &mut res_scl_par,
        );
        assert_eq!(out_sc_par, out_sc_seq);
        assert_eq!(res_sc_par, res_sc_seq);
        assert_eq!(out_scl_par, out_scl_seq);
        assert_eq!(res_scl_par, res_scl_seq);
    }

    // 2. CrcPolicy::CausalAffine (both linear CRC-6 PolarCode and DCI AffineCode).
    let mut mask16 = [false; 16];
    mask16[..4].fill(true);
    let frozen16 = from_frozen_mask(&mask16).unwrap();
    let causal_plan = polar::crc::CrcPlan::new(
        Crc::crc6(),
        polar::crc::InputInterleaver::identity(12).unwrap(),
        polar::crc::CrcPolicy::CausalAffine,
    )
    .unwrap();
    let causal_constraints = causal_plan.to_causal_constraints(&frozen16).unwrap();
    let causal_code = PolarCode::from_constraints(16, &causal_constraints).unwrap();
    let c_enc = Encoder::new(&causal_code);
    let mut c_enc_ws = c_enc.workspace().unwrap();
    let payload6 = [1u8, 0, 1, 1, 0, 1];
    let mut c_x = [0u8; 16];
    let mut c_u = [0u8; 16];
    c_enc
        .encode_bits_into(&payload6, &mut c_x, &mut c_enc_ws)
        .unwrap();
    c_enc.encode_u_into(&payload6, &mut c_u).unwrap();

    let c_dec = SclDecoder::new(&causal_code, 4, Rule::MinSum, Traversal::Fast).unwrap();
    let mut c_ws = c_dec.workspace::<f32>().unwrap();
    let mut c_out = [0u8; 16];
    let c_outc = c_dec
        .decode_crc_into(
            &bpsk_llrs::<f32>(&c_x, 5.0),
            &causal_plan,
            &mut c_ws,
            &mut c_out,
        )
        .unwrap();
    assert!(c_outc.is_verified());
    assert_eq!(
        c_outc.report().outer_check,
        OuterCheckStatus::CausalConstrained
    );
    assert_eq!(c_out, c_u);

    let mut mask32 = [false; 32];
    mask32[..2].fill(true);
    let frozen32 = from_frozen_mask(&mask32).unwrap();
    let dci_plan = polar::crc::CrcPlan::new(
        Crc::crc24c_dci(0xBEEF),
        polar::crc::InputInterleaver::identity(30).unwrap(),
        polar::crc::CrcPolicy::CausalAffine,
    )
    .unwrap();
    let dci_constraints = dci_plan.to_causal_constraints(&frozen32).unwrap();
    let dci_code = AffineCode::from_constraints(32, &dci_constraints).unwrap();
    let dci_enc = Encoder::new(&dci_code);
    let mut dci_ews = dci_enc.workspace().unwrap();
    let mut dci_x = [0u8; 32];
    let mut dci_u = [0u8; 32];
    dci_enc
        .encode_bits_into(&payload6, &mut dci_x, &mut dci_ews)
        .unwrap();
    dci_enc.encode_u_into(&payload6, &mut dci_u).unwrap();
    let dci_dec = SclDecoder::new(&dci_code, 4, Rule::MinSum, Traversal::Fast).unwrap();
    let mut dci_ws = dci_dec.workspace::<f32>().unwrap();
    let mut dci_out = [0u8; 32];
    let dci_res = dci_dec
        .decode_crc_into(
            &bpsk_llrs::<f32>(&dci_x, 6.0),
            &dci_plan,
            &mut dci_ws,
            &mut dci_out,
        )
        .unwrap();
    assert!(dci_res.is_verified());
    assert_eq!(
        dci_res.report().outer_check,
        OuterCheckStatus::CausalConstrained
    );
    assert_eq!(dci_out, dci_u);
}

#[test]
fn rate_plan_and_harq_widening_and_incompatibility() {
    // RatePlan::new (static + dynamic causal cancellation) & RatePlan::new_affine.
    let dyn_cancel = PolarCode::from_constraints(
        2,
        &[
            Constraint::Free,
            Constraint::Causal {
                constant: false,
                dependencies: vec![0],
            },
        ],
    )
    .unwrap();
    let plan_cancel = RatePlan::new(
        &dyn_cancel,
        RateSchedule::keep(2, &[1]).unwrap(),
        Shortening::new(2, &[0]).unwrap(),
    )
    .unwrap();
    assert_eq!(plan_cancel.bound().classify(0), Coordinate::Shortened);
    assert_eq!(plan_cancel.bound().classify(1), Coordinate::Transmitted);

    let aff_static = AffineCode::from_constraints(
        4,
        &[
            Constraint::FrozenZero,
            Constraint::FrozenZero,
            Constraint::FrozenOne,
            Constraint::FrozenOne,
        ],
    )
    .unwrap();
    // u = [0, 0, 1, 1] => x = [0, 1, 0, 1], so x[2] == 0 allows shortening {2}.
    let plan_aff = RatePlan::new_affine(
        &aff_static,
        RateSchedule::keep(4, &[0, 1, 3]).unwrap(),
        Shortening::new(4, &[2]).unwrap(),
    )
    .unwrap();
    assert_eq!(plan_aff.shortened_count(), 1);
    assert_eq!(plan_aff.punctured_count(), 0);

    // Harq widening across i8, i16, f32 + IncompatibleRound at equal N and Shortening.
    let mask_a = [false, false, false, true];
    let mask_b = [true, false, false, true];
    let sched_12 = RateSchedule::keep(4, &[1, 2]).unwrap();
    let sched_2 = RateSchedule::keep(4, &[2]).unwrap();
    let sh3 = Shortening::new(4, &[3]).unwrap();

    let plan_a1 = RatePlan::from_static_mask(
        &mask_a,
        RateSchedule::keep(4, &[0, 2]).unwrap(),
        Shortening::new(4, &[3]).unwrap(),
    )
    .unwrap();
    let plan_a2 = RatePlan::from_static_mask(&mask_a, sched_2, sh3).unwrap();
    let plan_b =
        RatePlan::from_static_mask(&mask_b, sched_12, Shortening::new(4, &[3]).unwrap()).unwrap();

    let mut h8 = Harq::<i8>::new(&plan_a1).unwrap();
    h8.combine(&plan_a1, &[60, -10]).unwrap();
    h8.combine(&plan_a1, &[60, 0]).unwrap();
    assert_eq!(h8.channel(), &[63, 0, -10, <i8 as Llr>::INFINITY]);
    h8.combine(&plan_a2, &[-10]).unwrap();
    assert_eq!(h8.channel()[2], -20);
    h8.combine(&plan_a1, &[-60, 0]).unwrap();
    assert_eq!(h8.channel()[0], 60);
    assert_eq!(h8.observation_count(0), 3);
    assert_eq!(h8.observation_count(2), 4);

    // Different frozen mask at equal N and Shortening must fail with IncompatibleRound.
    assert_eq!(h8.combine(&plan_b, &[1, 2]), Err(Error::IncompatibleRound));
    assert_eq!(h8.rounds(), 4);

    // Same mask/N with different Shortening must fail with IncompatibleRound.
    let plan_unsh4 = RatePlan::from_static_mask(
        &mask_a,
        RateSchedule::keep(4, &[1, 2]).unwrap(),
        Shortening::new(4, &[]).unwrap(),
    )
    .unwrap();
    assert_eq!(
        h8.combine(&plan_unsh4, &[1, 2]),
        Err(Error::IncompatibleRound)
    );
    h8.reset();
    assert_eq!(h8.rounds(), 0);
    assert_eq!(h8.observation_count(0), 0);

    let p1 = RatePlan::unshortened(RateSchedule::identity(1).unwrap()).unwrap();
    let mut h16 = Harq::<i16>::new(&p1).unwrap();
    h16.combine(&p1, &[16_000]).unwrap();
    h16.combine(&p1, &[16_000]).unwrap();
    assert_eq!(h16.channel()[0], 16_383);
    h16.combine(&p1, &[-16_000]).unwrap();
    assert_eq!(h16.channel()[0], 16_000);

    let mut hf32 = Harq::<f32>::new(&p1).unwrap();
    hf32.combine(&p1, &[9.0e5]).unwrap();
    hf32.combine(&p1, &[9.0e5]).unwrap();
    assert_eq!(hf32.channel()[0], 1.0e6);
    hf32.combine(&p1, &[-9.0e5]).unwrap();
    assert_eq!(hf32.channel()[0], 9.0e5);

    // MAX_EVIDENCE_OBS exact capacity boundary across 64 rounds of 16_384 observations.
    let mut h_cap = Harq::<f32>::new(&p1).unwrap();
    let batch_sched = RateSchedule::from_indices(1, &[0u32; 16_384]).unwrap();
    let batch_plan = RatePlan::unshortened(batch_sched).unwrap();
    let batch_rx = vec![0.125f32; 16_384];
    for _ in 0..64 {
        h_cap.combine(&batch_plan, &batch_rx).unwrap();
    }
    assert_eq!(h_cap.observation_count(0), MAX_EVIDENCE_OBS);
    assert_eq!(h_cap.rounds(), 64);
    assert_eq!(h_cap.combine(&p1, &[1.0]), Err(Error::EvidenceCapacity));
    assert_eq!(h_cap.rounds(), 64);
}
