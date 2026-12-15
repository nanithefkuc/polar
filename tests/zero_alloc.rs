//! Steady-state allocation proofs (`A4`), counted via a thread-local
//! `GlobalAlloc` shim (`Counting`) matching `UNSAFE.md`.
//!
//! All steady-state cases execute sequentially in one `#[test]` so worker
//! scheduling cannot perturb the thread-local counter.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use fgf::Elem;
use linear_code::code::{Gf1, Membership, Syndrome};
use polar::code::{AffineCode, Constraint, PolarCode, bits_to_word_into, word_to_bits_into};
use polar::construction::{from_frozen_mask, reed_muller};
use polar::crc::{Crc, CrcPlan, CrcPolicy, InputInterleaver};
use polar::decode::{
    BatchScWorkspaces, BatchSclWorkspaces, OuterCheckStatus, ScDecoder, SclDecoder,
    decode_sc_batch_into, decode_scl_batch_into,
};
#[cfg(feature = "parallel")]
use polar::decode::{decode_sc_batch_par_into, decode_scl_batch_par_into};
use polar::encode::{Encoder, SystematicEncoder, extract_info_bits_into};
use polar::error::Error;
use polar::nr::NrPlan;
use polar::precode::{DEFAULT_DEPENDENCY_LIMIT, Pac, ParityChecks};
use polar::rate::{Harq, RatePlan, dematch_into, transmit_bits_into, transmit_word_into};
use ratematch::schedule::{Schedule as RateSchedule, Shortening};
use sc_engine::{Error as EngineError, Rule, Traversal};
use softmetric::llr::Llr;

thread_local! {
    // `const`-initialized per-thread counter avoids lazy TLS init inside the
    // global allocator hook so `try_with` never re-enters `alloc`.
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

fn alloc_count() -> usize {
    ALLOCS.with(Cell::get)
}

fn record_alloc() {
    let _ = ALLOCS.try_with(|n| n.set(n.get().wrapping_add(1)));
}

struct Counting;

// SAFETY:
// ALLOCATION CONTRACT
// SINCE: `alloc`, `alloc_zeroed`, `dealloc`, and `realloc` forward unchanged
//        layouts and pointers to `std::alloc::System`.
// THUS: allocation results and deallocation behavior satisfy `GlobalAlloc`.
// THREAD SAFETY & UNWINDING
// SINCE: `ALLOCS` is a `const`-initialized thread-local `Cell` updated with
//        `try_with` and `wrapping_add`, and `std::alloc::System` is thread-safe.
// THUS: allocator hooks never re-enter `alloc`, race, or unwind.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: `layout` satisfies the caller precondition of `GlobalAlloc::alloc`.
        // THUS: delegating `layout` to `System::alloc` is sound.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: `layout` satisfies the caller precondition of `GlobalAlloc::alloc_zeroed`.
        // THUS: delegating `layout` to `System::alloc_zeroed` is sound.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: `ptr` was allocated by `System` with this identical `layout`
        //        per the `GlobalAlloc::dealloc` precondition.
        // THUS: delegating `(ptr, layout)` to `System::dealloc` is sound.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: `ptr` and `layout` come from `System` per `GlobalAlloc::realloc`,
        //        and `new_size` is forwarded unchanged.
        // THUS: delegating `(ptr, layout, new_size)` to `System::realloc` is sound.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn assert_zero_allocs<R>(label: &str, f: impl FnOnce() -> R) -> R {
    let before = alloc_count();
    let res = f();
    let delta = alloc_count().wrapping_sub(before);
    assert_eq!(delta, 0, "{label} performed {delta} heap allocations");
    res
}

fn build_fixture_codes() -> (PolarCode, PolarCode, PolarCode, AffineCode, AffineCode) {
    // 1. Static (16, 8) PolarCode
    let mut mask_static = [true; 16];
    for idx in [6usize, 7, 10, 11, 12, 13, 14, 15] {
        mask_static[idx] = false;
    }
    let static_code = PolarCode::from_frozen_set(&from_frozen_mask(&mask_static).unwrap()).unwrap();

    // 2. PC-Polar (16, 6)
    let pc = ParityChecks::new_cyclic_5(16, &[5, 7, 9, 10, 12, 13], &[11, 14, 15]).unwrap();
    let pc_code = PolarCode::from_parity_checks(&pc).unwrap();

    // 3. PAC (16, 5)
    let frozen_pac = reed_muller(1, 4).unwrap();
    let pac = Pac::new(&[1, 0, 1, 1, 0, 1, 1]).unwrap();
    let pac_code = PolarCode::from_pac(&frozen_pac, &pac, DEFAULT_DEPENDENCY_LIMIT).unwrap();

    // 4. Static AffineCode (8, 4)
    let aff_static = AffineCode::from_constraints(
        8,
        &[
            Constraint::FrozenOne,
            Constraint::FrozenZero,
            Constraint::FrozenOne,
            Constraint::Free,
            Constraint::FrozenZero,
            Constraint::Free,
            Constraint::Free,
            Constraint::Free,
        ],
    )
    .unwrap();

    // 5. Causal AffineCode (8, 4)
    let aff_causal = AffineCode::from_constraints(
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

    (static_code, pc_code, pac_code, aff_static, aff_causal)
}

fn encoders_checks_and_extraction_never_allocate() {
    let (static_code, pc_code, pac_code, aff_static, aff_causal) = build_fixture_codes();

    // Static PolarCode: Encoder + SystematicEncoder + PolarCode checks/syndrome + extraction
    let enc_st = Encoder::new(&static_code);
    let sys_st = SystematicEncoder::new(&static_code).unwrap();
    let mut ews16 = enc_st.workspace().unwrap();
    let mut cws16 = static_code.check_workspace().unwrap();

    let msg8 = [1u8, 0, 1, 1, 0, 0, 1, 0];
    let bad_msg8 = [1u8, 2, 1, 0, 0, 0, 1, 0];
    let mut msg8_w = [Elem::<Gf1>::ZERO; 8];
    assert_zero_allocs("bits_to_word_into", || {
        bits_to_word_into(black_box(&msg8), &mut msg8_w).unwrap();
    });

    let mut x16 = [0u8; 16];
    let mut x16_sys = [0u8; 16];
    let mut u16 = [0u8; 16];
    let mut w16 = [Elem::<Gf1>::ZERO; 16];
    let mut w16_sys = [Elem::<Gf1>::ZERO; 16];
    let mut syn8 = [0u8; 8];
    let mut syn8_w = [Elem::<Gf1>::ZERO; 8];
    let mut ext8 = [0u8; 8];

    assert_zero_allocs("Encoder static encode_bits_into", || {
        enc_st
            .encode_bits_into(black_box(&msg8), &mut x16, &mut ews16)
            .unwrap();
    });
    assert_zero_allocs("Encoder static InvalidBit", || {
        assert_eq!(
            enc_st.encode_bits_into(black_box(&bad_msg8), &mut x16, &mut ews16),
            Err(Error::InvalidBit { index: 1, value: 2 })
        );
    });
    assert_zero_allocs("Encoder static encode_into", || {
        enc_st
            .encode_into(black_box(&msg8_w), &mut w16, &mut ews16)
            .unwrap();
    });
    assert_zero_allocs("Encoder static encode_u_into", || {
        enc_st.encode_u_into(black_box(&msg8), &mut u16).unwrap();
    });
    assert_zero_allocs("SystematicEncoder static encode_bits_into", || {
        sys_st
            .encode_bits_into(black_box(&msg8), &mut x16_sys, &mut ews16)
            .unwrap();
    });
    assert_zero_allocs("SystematicEncoder static encode_into", || {
        sys_st
            .encode_into(black_box(&msg8_w), &mut w16_sys, &mut ews16)
            .unwrap();
    });
    assert_zero_allocs("SystematicEncoder extract_info_bits_into", || {
        sys_st
            .extract_info_bits_into(black_box(&x16_sys), &mut ext8)
            .unwrap();
    });
    assert_eq!(ext8, msg8);
    assert_zero_allocs("extract_info_bits_into static", || {
        extract_info_bits_into(&static_code, black_box(&u16), &mut ext8, &mut ews16).unwrap();
    });
    assert_eq!(ext8, msg8);

    assert_zero_allocs("PolarCode static contains_bits_into", || {
        assert!(
            static_code
                .contains_bits_into(black_box(&x16), &mut cws16)
                .unwrap()
        );
    });
    assert_zero_allocs("PolarCode static syndrome_bits_into", || {
        static_code
            .syndrome_bits_into(black_box(&x16), &mut syn8, &mut cws16)
            .unwrap();
    });
    assert_zero_allocs("PolarCode Membership::contains", || {
        assert!(static_code.contains(black_box(&w16), &mut cws16).unwrap());
    });
    assert_zero_allocs("PolarCode Syndrome::syndrome_into", || {
        static_code
            .syndrome_into(black_box(&w16), &mut syn8_w, &mut cws16)
            .unwrap();
    });
    assert_zero_allocs("word_to_bits_into", || {
        word_to_bits_into(black_box(&w16), &mut x16);
    });

    // PC-Polar (16, 6)
    let enc_pc = Encoder::new(&pc_code);
    let msg6 = [1u8, 1, 0, 1, 0, 1];
    let mut msg6_w = [Elem::<Gf1>::ZERO; 6];
    bits_to_word_into(&msg6, &mut msg6_w).unwrap();
    let mut syn10 = [0u8; 10];
    let mut ext6 = [0u8; 6];
    assert_zero_allocs("Encoder PC-Polar encode_bits_into", || {
        enc_pc
            .encode_bits_into(black_box(&msg6), &mut x16, &mut ews16)
            .unwrap();
    });
    assert_zero_allocs("Encoder PC-Polar encode_into", || {
        enc_pc
            .encode_into(black_box(&msg6_w), &mut w16, &mut ews16)
            .unwrap();
    });
    assert_zero_allocs("Encoder PC-Polar encode_u_into", || {
        enc_pc.encode_u_into(black_box(&msg6), &mut u16).unwrap();
    });
    assert_zero_allocs("PolarCode PC-Polar contains_bits_into", || {
        assert!(
            pc_code
                .contains_bits_into(black_box(&x16), &mut cws16)
                .unwrap()
        );
    });
    assert_zero_allocs("PolarCode PC-Polar syndrome_bits_into", || {
        pc_code
            .syndrome_bits_into(black_box(&x16), &mut syn10, &mut cws16)
            .unwrap();
    });
    assert_zero_allocs("extract_info_bits_into PC-Polar", || {
        extract_info_bits_into(&pc_code, black_box(&u16), &mut ext6, &mut ews16).unwrap();
    });
    assert_eq!(ext6, msg6);

    // PAC (16, 5)
    let enc_pac = Encoder::new(&pac_code);
    let msg5 = [1u8, 0, 1, 1, 0];
    let mut msg5_w = [Elem::<Gf1>::ZERO; 5];
    bits_to_word_into(&msg5, &mut msg5_w).unwrap();
    let mut syn11 = [0u8; 11];
    let mut ext5 = [0u8; 5];
    assert_zero_allocs("Encoder PAC encode_bits_into", || {
        enc_pac
            .encode_bits_into(black_box(&msg5), &mut x16, &mut ews16)
            .unwrap();
    });
    assert_zero_allocs("Encoder PAC encode_into", || {
        enc_pac
            .encode_into(black_box(&msg5_w), &mut w16, &mut ews16)
            .unwrap();
    });
    assert_zero_allocs("Encoder PAC encode_u_into", || {
        enc_pac.encode_u_into(black_box(&msg5), &mut u16).unwrap();
    });
    assert_zero_allocs("PolarCode PAC contains_bits_into", || {
        assert!(
            pac_code
                .contains_bits_into(black_box(&x16), &mut cws16)
                .unwrap()
        );
    });
    assert_zero_allocs("PolarCode PAC syndrome_bits_into", || {
        pac_code
            .syndrome_bits_into(black_box(&x16), &mut syn11, &mut cws16)
            .unwrap();
    });
    assert_zero_allocs("extract_info_bits_into PAC", || {
        extract_info_bits_into(&pac_code, black_box(&u16), &mut ext5, &mut ews16).unwrap();
    });
    assert_eq!(ext5, msg5);

    // Static & Causal AffineCode (8, 4)
    let enc_aff_st = Encoder::new(&aff_static);
    let sys_aff_st = SystematicEncoder::new(&aff_static).unwrap();
    let enc_aff_ca = Encoder::new(&aff_causal);
    let mut ews8 = enc_aff_st.workspace().unwrap();
    let mut cws8 = aff_static.check_workspace().unwrap();
    let msg4 = [1u8, 0, 1, 0];
    let mut msg4_w = [Elem::<Gf1>::ZERO; 4];
    bits_to_word_into(&msg4, &mut msg4_w).unwrap();
    let mut x8 = [0u8; 8];
    let mut u8 = [0u8; 8];
    let mut w8 = [Elem::<Gf1>::ZERO; 8];
    let mut syn4 = [0u8; 4];
    let mut ext4 = [0u8; 4];

    assert_zero_allocs("SystematicEncoder Affine encode_bits_into", || {
        sys_aff_st
            .encode_bits_into(black_box(&msg4), &mut x8, &mut ews8)
            .unwrap();
    });
    assert_zero_allocs("AffineCode static contains_bits_into", || {
        assert!(
            aff_static
                .contains_bits_into(black_box(&x8), &mut cws8)
                .unwrap()
        );
    });
    assert_zero_allocs("Encoder Affine causal encode_bits_into", || {
        enc_aff_ca
            .encode_bits_into(black_box(&msg4), &mut x8, &mut ews8)
            .unwrap();
    });
    assert_zero_allocs("Encoder Affine causal encode_into", || {
        enc_aff_ca
            .encode_into(black_box(&msg4_w), &mut w8, &mut ews8)
            .unwrap();
    });
    assert_zero_allocs("Encoder Affine causal encode_u_into", || {
        enc_aff_ca.encode_u_into(black_box(&msg4), &mut u8).unwrap();
    });
    assert_zero_allocs("AffineCode causal contains_bits_into", || {
        assert!(
            aff_causal
                .contains_bits_into(black_box(&x8), &mut cws8)
                .unwrap()
        );
    });
    assert_zero_allocs("AffineCode causal syndrome_bits_into", || {
        aff_causal
            .syndrome_bits_into(black_box(&x8), &mut syn4, &mut cws8)
            .unwrap();
    });
    assert_zero_allocs("extract_info_bits_into Affine", || {
        extract_info_bits_into(&aff_causal, black_box(&u8), &mut ext4, &mut ews8).unwrap();
    });
    assert_eq!(ext4, msg4);
}

fn crc_nr_rate_and_harq_never_allocate() {
    // 1. CrcPlan: identity + NR downlink interleaver.
    let crc_id = CrcPlan::new(
        Crc::crc6(),
        InputInterleaver::identity(12).unwrap(),
        CrcPolicy::PostList,
    )
    .unwrap();
    let mut crc_id_ws = crc_id.workspace().unwrap();
    let payload6 = [1u8, 0, 1, 1, 0, 1];
    let mut k12 = [0u8; 12];
    let mut out6 = [0u8; 6];
    assert_zero_allocs("CrcPlan identity encode_into", || {
        crc_id
            .encode_into(black_box(&payload6), &mut k12, &mut crc_id_ws)
            .unwrap();
    });
    assert_zero_allocs("CrcPlan identity verify_interleaved hit", || {
        assert!(
            crc_id
                .verify_interleaved(black_box(&k12), &mut crc_id_ws)
                .unwrap()
        );
    });
    k12[0] ^= 1;
    assert_zero_allocs("CrcPlan identity verify_interleaved miss", || {
        assert!(
            !crc_id
                .verify_interleaved(black_box(&k12), &mut crc_id_ws)
                .unwrap()
        );
    });
    k12[0] ^= 1;
    assert_zero_allocs("CrcPlan identity extract_payload_into", || {
        crc_id.extract_payload_into(black_box(&k12), &mut out6, &mut crc_id_ws);
    });
    assert_eq!(out6, payload6);

    let crc_dl = CrcPlan::new(
        Crc::crc24c_dci(0xCAFE),
        InputInterleaver::nr_downlink(36).unwrap(),
        CrcPolicy::PostList,
    )
    .unwrap();
    let mut crc_dl_ws = crc_dl.workspace().unwrap();
    let payload12 = [1u8, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 0];
    let mut k36 = [0u8; 36];
    let mut out12 = [0u8; 12];
    assert_zero_allocs("CrcPlan nr_downlink encode_into", || {
        crc_dl
            .encode_into(black_box(&payload12), &mut k36, &mut crc_dl_ws)
            .unwrap();
    });
    assert_zero_allocs("CrcPlan nr_downlink verify_interleaved", || {
        assert!(
            crc_dl
                .verify_interleaved(black_box(&k36), &mut crc_dl_ws)
                .unwrap()
        );
    });
    assert_zero_allocs("CrcPlan nr_downlink extract_payload_into", || {
        crc_dl.extract_payload_into(black_box(&k36), &mut out12, &mut crc_dl_ws);
    });
    assert_eq!(out12, payload12);

    // 2. NrPlan::encode_bits_into (Downlink DCI + Uplink PC-Polar)
    let dci_plan = NrPlan::dci(24, 108, 0xCAFE).unwrap();
    let mut dci_crc_ws = dci_plan.crc_plan().workspace().unwrap();
    let mut dci_enc_ws = dci_plan.encoder().workspace().unwrap();
    let mut dci_sk = vec![0u8; dci_plan.parameters().coded_len()];
    let mut dci_scw = vec![0u8; dci_plan.parameters().mother_len()];
    let mut dci_tx = vec![0u8; dci_plan.parameters().tx_len()];
    let dci_payload = [1u8; 24];
    assert_zero_allocs("NrPlan::dci encode_bits_into", || {
        dci_plan
            .encode_bits_into(
                black_box(&dci_payload),
                &mut dci_tx,
                &mut dci_crc_ws,
                &mut dci_enc_ws,
                &mut dci_sk,
                &mut dci_scw,
            )
            .unwrap();
    });

    let ul_plan = NrPlan::uplink(14, 100).unwrap();
    let mut ul_crc_ws = ul_plan.crc_plan().workspace().unwrap();
    let mut ul_enc_ws = ul_plan.encoder().workspace().unwrap();
    let mut ul_sk = vec![0u8; ul_plan.parameters().coded_len()];
    let mut ul_scw = vec![0u8; ul_plan.parameters().mother_len()];
    let mut ul_tx = vec![0u8; ul_plan.parameters().tx_len()];
    let ul_payload = [0u8, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1];
    assert_zero_allocs("NrPlan::uplink encode_bits_into", || {
        ul_plan
            .encode_bits_into(
                black_box(&ul_payload),
                &mut ul_tx,
                &mut ul_crc_ws,
                &mut ul_enc_ws,
                &mut ul_sk,
                &mut ul_scw,
            )
            .unwrap();
    });

    // 3. Rate matching: transmit_bits_into, transmit_word_into, dematch_into, Harq (i8 & f32).
    let mask = [false, false, false, true];
    let rp_rep = RatePlan::from_static_mask(
        &mask,
        RateSchedule::from_indices(4, &[2, 1, 2, 2]).unwrap(),
        Shortening::new(4, &[3]).unwrap(),
    )
    .unwrap();
    let rp_other = RatePlan::from_static_mask(
        &[true, false, false, true],
        RateSchedule::keep(4, &[1, 2]).unwrap(),
        Shortening::new(4, &[3]).unwrap(),
    )
    .unwrap();

    let cw_bits = [0u8, 1, 0, 0];
    let bad_cw_bits = [0u8, 1, 0, 1];
    let mut cw_word = [Elem::<Gf1>::ZERO; 4];
    bits_to_word_into(&cw_bits, &mut cw_word).unwrap();
    let mut bad_cw_word = cw_word;
    bad_cw_word[3] = Elem::<Gf1>::ONE;

    let mut tx4 = [0u8; 4];
    let mut tx4_w = [Elem::<Gf1>::ZERO; 4];
    assert_zero_allocs("transmit_bits_into ok", || {
        transmit_bits_into(&rp_rep, black_box(&cw_bits), &mut tx4).unwrap();
    });
    assert_zero_allocs("transmit_bits_into FillerMismatch", || {
        assert_eq!(
            transmit_bits_into(&rp_rep, black_box(&bad_cw_bits), &mut tx4),
            Err(Error::FillerMismatch { coordinate: 3 })
        );
    });
    assert_zero_allocs("transmit_word_into ok", || {
        transmit_word_into(&rp_rep, black_box(&cw_word), &mut tx4_w).unwrap();
    });
    assert_zero_allocs("transmit_word_into FillerMismatch", || {
        assert_eq!(
            transmit_word_into(&rp_rep, black_box(&bad_cw_word), &mut tx4_w),
            Err(Error::FillerMismatch { coordinate: 3 })
        );
    });

    let mut dm_i8 = [0i8; 4];
    let mut dm_f32 = [0.0f32; 4];
    assert_zero_allocs("dematch_into i8 ok", || {
        dematch_into(&rp_rep, black_box(&[60i8, -7, 60, -60]), &mut dm_i8).unwrap();
    });
    assert_zero_allocs("dematch_into f32 ok", || {
        dematch_into(&rp_rep, black_box(&[4.0f32, -2.0, 3.5, -1.5]), &mut dm_f32).unwrap();
    });
    assert_zero_allocs("dematch_into ContradictoryEvidence", || {
        assert_eq!(
            dematch_into(
                &rp_rep,
                black_box(&[<i8 as Llr>::INFINITY, 5, -<i8 as Llr>::INFINITY, 1]),
                &mut dm_i8,
            ),
            Err(Error::ContradictoryEvidence { coordinate: 2 })
        );
    });

    let mut harq_i8 = Harq::<i8>::new(&rp_rep).unwrap();
    assert_zero_allocs("Harq<i8> combine ok", || {
        harq_i8
            .combine(&rp_rep, black_box(&[60i8, -7, 60, -60]))
            .unwrap();
    });
    assert_zero_allocs("Harq<i8> combine IncompatibleRound", || {
        assert_eq!(
            harq_i8.combine(&rp_other, black_box(&[5i8, 6])),
            Err(Error::IncompatibleRound)
        );
    });
    assert_zero_allocs("Harq<i8> combine +INF", || {
        harq_i8
            .combine(&rp_rep, black_box(&[<i8 as Llr>::INFINITY, 1, 2, 3]))
            .unwrap();
    });
    assert_zero_allocs("Harq<i8> combine ContradictoryEvidence", || {
        assert_eq!(
            harq_i8.combine(&rp_rep, black_box(&[-<i8 as Llr>::INFINITY, 1, 2, 3])),
            Err(Error::ContradictoryEvidence { coordinate: 2 })
        );
    });
    assert_zero_allocs("Harq<i8> reset and replay", || {
        harq_i8.reset();
        harq_i8
            .combine(&rp_rep, black_box(&[10i8, -5, 10, 10]))
            .unwrap();
    });

    let mut harq_f32 = Harq::<f32>::new(&rp_rep).unwrap();
    assert_zero_allocs("Harq<f32> combine ok", || {
        harq_f32
            .combine(&rp_rep, black_box(&[3.0f32, -1.5, 2.0, -0.5]))
            .unwrap();
    });
    assert_zero_allocs("Harq<f32> combine round 2", || {
        harq_f32
            .combine(&rp_rep, black_box(&[2.0f32, -2.5, 1.0, 1.5]))
            .unwrap();
    });
    assert_zero_allocs("Harq<f32> reset and replay", || {
        harq_f32.reset();
        harq_f32
            .combine(&rp_rep, black_box(&[1.0f32, 1.0, 1.0, 1.0]))
            .unwrap();
    });
}

fn sc_and_scl_decoders_never_allocate() {
    let (static_code, _pc_code, pac_code, _aff_static, aff_causal) = build_fixture_codes();

    // Prepare static, PAC, and Affine inputs.
    let enc_st = Encoder::new(&static_code);
    let mut ews16 = enc_st.workspace().unwrap();
    let msg8 = [1u8, 0, 1, 1, 0, 0, 1, 0];
    let mut x_st = [0u8; 16];
    enc_st
        .encode_bits_into(&msg8, &mut x_st, &mut ews16)
        .unwrap();
    let ch_st_i8: Vec<i8> = x_st
        .iter()
        .map(|&b| if b == 0 { 12i8 } else { -12i8 })
        .collect();
    let ch_st_f32: Vec<f32> = x_st
        .iter()
        .map(|&b| if b == 0 { 6.0f32 } else { -6.0f32 })
        .collect();
    let mut bad_ch_st_f32 = ch_st_f32.clone();
    bad_ch_st_f32[0] = f32::NEG_INFINITY;
    bad_ch_st_f32[1..].fill(f32::INFINITY);

    let sc_i8 = ScDecoder::new(&static_code, Rule::MinSum, Traversal::Fast).unwrap();
    let sc_f32 = ScDecoder::new(&static_code, Rule::Exact, Traversal::Canonical).unwrap();
    let mut sc_ws_i8 = sc_i8.workspace::<i8>().unwrap();
    let mut sc_ws_f32 = sc_f32.workspace::<f32>().unwrap();
    let mut out16 = [0u8; 16];

    assert_zero_allocs("ScDecoder i8 MinSum Fast", || {
        sc_i8
            .decode_into(black_box(&ch_st_i8), &mut sc_ws_i8, &mut out16)
            .unwrap();
    });
    assert_zero_allocs("ScDecoder f32 Exact Canonical", || {
        sc_f32
            .decode_into(black_box(&ch_st_f32), &mut sc_ws_f32, &mut out16)
            .unwrap();
    });
    assert_zero_allocs("ScDecoder f32 EmptySupport", || {
        assert!(matches!(
            sc_f32.decode_into(black_box(&bad_ch_st_f32), &mut sc_ws_f32, &mut out16),
            Err(Error::Engine(EngineError::EmptySupport { .. }))
        ));
    });

    // PAC SC & SCL
    let enc_pac = Encoder::new(&pac_code);
    let mut x_pac = [0u8; 16];
    enc_pac
        .encode_bits_into(&[1, 0, 1, 1, 0], &mut x_pac, &mut ews16)
        .unwrap();
    let ch_pac: Vec<f32> = x_pac
        .iter()
        .map(|&b| if b == 0 { 6.0f32 } else { -6.0f32 })
        .collect();
    let sc_pac = ScDecoder::new(&pac_code, Rule::MinSum, Traversal::Fast).unwrap();
    let mut ws_sc_pac = sc_pac.workspace::<f32>().unwrap();
    assert_zero_allocs("ScDecoder PAC", || {
        sc_pac
            .decode_into(black_box(&ch_pac), &mut ws_sc_pac, &mut out16)
            .unwrap();
    });

    // Affine SC & SCL
    let enc_aff = Encoder::new(&aff_causal);
    let mut ews8 = enc_aff.workspace().unwrap();
    let mut x_aff = [0u8; 8];
    enc_aff
        .encode_bits_into(&[0, 1, 1, 0], &mut x_aff, &mut ews8)
        .unwrap();
    let ch_aff: Vec<f32> = x_aff
        .iter()
        .map(|&b| if b == 0 { 6.0f32 } else { -6.0f32 })
        .collect();
    let sc_aff = ScDecoder::new(&aff_causal, Rule::MinSum, Traversal::Fast).unwrap();
    let scl_aff = SclDecoder::new(&aff_causal, 4, Rule::MinSum, Traversal::Fast).unwrap();
    let mut ws_sc_aff = sc_aff.workspace::<f32>().unwrap();
    let mut ws_scl_aff = scl_aff.workspace::<f32>().unwrap();
    let mut out8 = [0u8; 8];
    assert_zero_allocs("ScDecoder Affine", || {
        sc_aff
            .decode_into(black_box(&ch_aff), &mut ws_sc_aff, &mut out8)
            .unwrap();
    });
    assert_zero_allocs("SclDecoder Affine", || {
        scl_aff
            .decode_into(black_box(&ch_aff), &mut ws_scl_aff, &mut out8)
            .unwrap();
    });

    // PostList CA-SCL (N=8, K=6, A=2, CRC-4) covering decode_into, decode_checked_into,
    // decode_crc_into (both hit at rank>0 and miss Tentative), and PAC CA-SCL.
    let crc4 = Crc::custom(4, 0b10011, false, 0).unwrap();
    let crc4_plan = CrcPlan::new(
        crc4,
        InputInterleaver::identity(6).unwrap(),
        CrcPolicy::PostList,
    )
    .unwrap();
    let frozen8 =
        from_frozen_mask(&[true, true, false, false, false, false, false, false]).unwrap();
    let code8 = PolarCode::from_frozen_set(&frozen8).unwrap();
    let pac8 = PolarCode::from_pac(
        &frozen8,
        &Pac::new(&[1, 1]).unwrap(),
        DEFAULT_DEPENDENCY_LIMIT,
    )
    .unwrap();

    let mut crc4_ws = crc4_plan.workspace().unwrap();
    let mut msg_k6 = [0u8; 6];
    crc4_plan
        .encode_into(&[1, 0], &mut msg_k6, &mut crc4_ws)
        .unwrap();
    let mut x8 = [0u8; 8];
    Encoder::new(&code8)
        .encode_bits_into(&msg_k6, &mut x8, &mut ews8)
        .unwrap();

    let mut ch_hit: Vec<f32> = x8
        .iter()
        .map(|&b| if b == 0 { 10.0f32 } else { -10.0f32 })
        .collect();
    ch_hit[0] = if x8[0] == 0 { -2.0 } else { 2.0 };
    ch_hit[2] = if x8[2] == 0 { -2.0 } else { 2.0 };
    let ch_miss = [-10.0f32; 8];
    let ch_empty = [
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::INFINITY,
        f32::INFINITY,
        f32::INFINITY,
        f32::INFINITY,
        f32::INFINITY,
        f32::INFINITY,
    ];

    let scl8 = SclDecoder::new(&code8, 4, Rule::MinSum, Traversal::Fast).unwrap();
    let mut ws_scl8 = scl8.workspace::<f32>().unwrap();
    assert_zero_allocs("SclDecoder decode_into", || {
        scl8.decode_into(black_box(&ch_hit), &mut ws_scl8, &mut out8)
            .unwrap();
    });
    assert_zero_allocs("SclDecoder decode_checked_into None", || {
        scl8.decode_checked_into(black_box(&ch_hit), None, &mut ws_scl8, &mut out8)
            .unwrap()
            .unwrap();
    });
    assert_zero_allocs("SclDecoder decode_checked_into hit", || {
        let rep = scl8
            .decode_checked_into(
                black_box(&ch_hit),
                Some(&crc4_plan),
                &mut ws_scl8,
                &mut out8,
            )
            .unwrap()
            .unwrap();
        assert_eq!(rep.outer_check, OuterCheckStatus::Passed);
    });
    assert_zero_allocs("SclDecoder decode_checked_into miss", || {
        assert_eq!(
            scl8.decode_checked_into(
                black_box(&ch_miss),
                Some(&crc4_plan),
                &mut ws_scl8,
                &mut out8,
            )
            .unwrap(),
            None
        );
    });
    assert_zero_allocs("SclDecoder decode_crc_into hit", || {
        assert!(
            scl8.decode_crc_into(black_box(&ch_hit), &crc4_plan, &mut ws_scl8, &mut out8)
                .unwrap()
                .is_verified()
        );
    });
    assert_zero_allocs("SclDecoder decode_crc_into miss Tentative", || {
        assert!(
            !scl8
                .decode_crc_into(black_box(&ch_miss), &crc4_plan, &mut ws_scl8, &mut out8)
                .unwrap()
                .is_verified()
        );
    });
    assert_zero_allocs("SclDecoder EmptySupport", || {
        assert!(matches!(
            scl8.decode_crc_into(black_box(&ch_empty), &crc4_plan, &mut ws_scl8, &mut out8),
            Err(Error::Engine(EngineError::EmptySupport { .. }))
        ));
    });

    // PAC CA-SCL
    let mut x_pac8 = [0u8; 8];
    Encoder::new(&pac8)
        .encode_bits_into(&msg_k6, &mut x_pac8, &mut ews8)
        .unwrap();
    let ch_pac8: Vec<f32> = x_pac8
        .iter()
        .map(|&b| if b == 0 { 8.0f32 } else { -8.0f32 })
        .collect();
    let scl_pac8 = SclDecoder::new(&pac8, 4, Rule::MinSum, Traversal::Fast).unwrap();
    let mut ws_pac8 = scl_pac8.workspace::<f32>().unwrap();
    assert_zero_allocs("SclDecoder PAC CA-SCL decode_crc_into", || {
        assert!(
            scl_pac8
                .decode_crc_into(black_box(&ch_pac8), &crc4_plan, &mut ws_pac8, &mut out8)
                .unwrap()
                .is_verified()
        );
    });

    // CausalAffine CA-SCL
    let mut mask16_ca = [false; 16];
    mask16_ca[..4].fill(true);
    let frozen16_ca = from_frozen_mask(&mask16_ca).unwrap();
    let causal_plan = CrcPlan::new(
        Crc::crc6(),
        InputInterleaver::identity(12).unwrap(),
        CrcPolicy::CausalAffine,
    )
    .unwrap();
    let causal_code = PolarCode::from_constraints(
        16,
        &causal_plan.to_causal_constraints(&frozen16_ca).unwrap(),
    )
    .unwrap();
    let mut x_ca = [0u8; 16];
    Encoder::new(&causal_code)
        .encode_bits_into(&[1, 0, 1, 1, 0, 1], &mut x_ca, &mut ews16)
        .unwrap();
    let ch_ca: Vec<i8> = x_ca
        .iter()
        .map(|&b| if b == 0 { 10i8 } else { -10i8 })
        .collect();
    let scl_ca = SclDecoder::new(&causal_code, 4, Rule::MinSum, Traversal::Fast).unwrap();
    let mut ws_ca = scl_ca.workspace::<i8>().unwrap();
    assert_zero_allocs("SclDecoder CausalAffine i8 decode_crc_into", || {
        let res = scl_ca
            .decode_crc_into(black_box(&ch_ca), &causal_plan, &mut ws_ca, &mut out16)
            .unwrap();
        assert_eq!(
            res.report().outer_check,
            OuterCheckStatus::CausalConstrained
        );
    });
}

fn batch_decoders_never_allocate() {
    let crc4 = Crc::custom(4, 0b10011, false, 0).unwrap();
    let crc4_plan = CrcPlan::new(
        crc4,
        InputInterleaver::identity(6).unwrap(),
        CrcPolicy::PostList,
    )
    .unwrap();
    let frozen8 =
        from_frozen_mask(&[true, true, false, false, false, false, false, false]).unwrap();
    let code8 = PolarCode::from_frozen_set(&frozen8).unwrap();

    let mut crc4_ws = crc4_plan.workspace().unwrap();
    let mut ews8 = Encoder::new(&code8).workspace().unwrap();
    let mut msg_k6 = [0u8; 6];
    crc4_plan
        .encode_into(&[1, 0], &mut msg_k6, &mut crc4_ws)
        .unwrap();
    let mut x8 = [0u8; 8];
    Encoder::new(&code8)
        .encode_bits_into(&msg_k6, &mut x8, &mut ews8)
        .unwrap();

    let frames = 8usize;
    let mut channels = Vec::with_capacity(frames * 8);
    for f in 0..frames {
        match f % 4 {
            0 => {
                for &b in &x8 {
                    channels.push(if b == 0 { 8.0f32 } else { -8.0f32 });
                }
            }
            1 => {
                for (i, &b) in x8.iter().enumerate() {
                    let base = if b == 0 { 10.0f32 } else { -10.0f32 };
                    channels.push(if i == 0 || i == 2 { -0.2 * base } else { base });
                }
            }
            2 => channels.extend_from_slice(&[-10.0f32; 8]),
            _ => channels.extend_from_slice(&[
                f32::NEG_INFINITY,
                f32::INFINITY,
                f32::INFINITY,
                f32::INFINITY,
                f32::INFINITY,
                f32::INFINITY,
                f32::INFINITY,
                f32::INFINITY,
            ]),
        }
    }

    let sc_dec = ScDecoder::new(&code8, Rule::MinSum, Traversal::Fast).unwrap();
    let scl_dec = SclDecoder::new(&code8, 4, Rule::MinSum, Traversal::Fast).unwrap();
    let mut sc_ws = BatchScWorkspaces::<f32>::new(&sc_dec, 4).unwrap();
    let mut scl_ws = BatchSclWorkspaces::<f32>::new(&scl_dec, 4).unwrap();
    let mut out_sc = vec![0u8; frames * 8];
    let mut out_scl = vec![0u8; frames * 8];
    let dummy_err = || Err(Error::InvalidBit { index: 0, value: 9 });
    let mut res_sc = vec![dummy_err(); frames];
    let mut res_scl = vec![dummy_err(); frames];

    assert_zero_allocs("decode_sc_batch_into", || {
        decode_sc_batch_into(
            &sc_dec,
            black_box(&channels),
            &mut sc_ws,
            &mut out_sc,
            &mut res_sc,
        );
    });
    assert_zero_allocs("decode_scl_batch_into plain", || {
        decode_scl_batch_into(
            &scl_dec,
            black_box(&channels),
            None,
            &mut scl_ws,
            &mut out_scl,
            &mut res_scl,
        );
    });
    assert_zero_allocs("decode_scl_batch_into PostList CA-SCL", || {
        decode_scl_batch_into(
            &scl_dec,
            black_box(&channels),
            Some(&crc4_plan),
            &mut scl_ws,
            &mut out_scl,
            &mut res_scl,
        );
    });

    #[cfg(feature = "parallel")]
    {
        // Warm up the global Rayon thread pool outside the counted window so pool
        // initialization does not count against steady-state parallel execution.
        let warmup_frames = 32usize;
        let warmup_channels = vec![4.0f32; warmup_frames * 8];
        let mut warmup_ws = BatchScWorkspaces::<f32>::new(&sc_dec, warmup_frames).unwrap();
        let mut warmup_out = vec![0u8; warmup_frames * 8];
        let mut warmup_res = vec![dummy_err(); warmup_frames];
        decode_sc_batch_par_into(
            &sc_dec,
            &warmup_channels,
            &mut warmup_ws,
            &mut warmup_out,
            &mut warmup_res,
        );

        let mut par_out_sc = vec![0u8; frames * 8];
        let mut par_res_sc = vec![dummy_err(); frames];
        assert_zero_allocs("decode_sc_batch_par_into", || {
            decode_sc_batch_par_into(
                &sc_dec,
                black_box(&channels),
                &mut sc_ws,
                &mut par_out_sc,
                &mut par_res_sc,
            );
        });
        assert_eq!(par_out_sc, out_sc);
        assert_eq!(par_res_sc, res_sc);

        let mut par_out_scl = vec![0u8; frames * 8];
        let mut par_res_scl = vec![dummy_err(); frames];
        assert_zero_allocs("decode_scl_batch_par_into", || {
            decode_scl_batch_par_into(
                &scl_dec,
                black_box(&channels),
                Some(&crc4_plan),
                &mut scl_ws,
                &mut par_out_scl,
                &mut par_res_scl,
            );
        });
        assert_eq!(par_out_scl, out_scl);
        assert_eq!(par_res_scl, res_scl);
    }
}

#[test]
fn steady_state_paths_are_allocation_free() {
    // Warm up any process-wide `LazyLock` SIMD backend selection in dependencies
    // (which allocates once when `SIMD_BACKEND` is set in the environment).
    let (static_code, ..) = build_fixture_codes();
    let warm_sc_i8 = ScDecoder::new(&static_code, Rule::MinSum, Traversal::Fast).unwrap();
    let warm_sc_ex = ScDecoder::new(&static_code, Rule::Exact, Traversal::Canonical).unwrap();
    let mut warm_ws_i8 = warm_sc_i8.workspace::<i8>().unwrap();
    let mut warm_ws_ex = warm_sc_ex.workspace::<f32>().unwrap();
    let mut warm_out = [0u8; 16];
    let _ = warm_sc_i8.decode_into(&[8i8; 16], &mut warm_ws_i8, &mut warm_out);
    let _ = warm_sc_ex.decode_into(&[4.0f32; 16], &mut warm_ws_ex, &mut warm_out);

    encoders_checks_and_extraction_never_allocate();
    crc_nr_rate_and_harq_never_allocate();
    sc_and_scl_decoders_never_allocate();
    batch_decoders_never_allocate();

    // Sanity check: confirm `Counting` detects real heap allocations.
    let before = alloc_count();
    let probe = black_box(Vec::<u8>::with_capacity(64));
    assert!(alloc_count() > before);
    drop(probe);
}
