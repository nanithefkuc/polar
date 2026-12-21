//! Standalone permissive-competitor comparison harness and verification
//! gate for `polar` against `syndrome`, `polar_codec`, `comnum-fec`, and
//! pinned MIT AFF3CT v4.8.0 (`Decoder_polar_SC_fast_sys` / `Decoder_polar_SCL_fast_sys`).

#![deny(unsafe_code)]

#[allow(unsafe_code)]
pub mod aff3ct {
    use core::ffi::c_void;

    unsafe extern "C" {
        fn polar_aff3ct_mipp_lanes_f32() -> i32;
        fn polar_aff3ct_sc_new(k: i32, n: i32, frozen_ptr: *const u8) -> *mut c_void;
        fn polar_aff3ct_sc_free(handle: *mut c_void);
        fn polar_aff3ct_sc_decode_cw(
            handle: *mut c_void,
            llrs: *const f32,
            out_x: *mut u8,
            n: usize,
        );
        fn polar_aff3ct_scl_new(k: i32, n: i32, l: i32, frozen_ptr: *const u8) -> *mut c_void;
        fn polar_aff3ct_scl_free(handle: *mut c_void);
        fn polar_aff3ct_scl_decode_cw(
            handle: *mut c_void,
            llrs: *const f32,
            out_x: *mut u8,
            n: usize,
        );
    }

    pub fn mipp_lanes_f32() -> i32 {
        // SINCE `polar_aff3ct_mipp_lanes_f32` returns a compile-time constant integer,
        // THUS calling it has no memory or aliasing preconditions.
        unsafe { polar_aff3ct_mipp_lanes_f32() }
    }

    pub struct Aff3ctSc {
        handle: *mut c_void,
        n: usize,
    }

    impl Aff3ctSc {
        pub fn new(k: usize, n: usize, is_frozen: &[bool]) -> Self {
            assert_eq!(is_frozen.len(), n);
            let frozen: Vec<u8> = is_frozen.iter().map(|&f| u8::from(f)).collect();
            let k_i32 = i32::try_from(k).expect("k fits i32");
            let n_i32 = i32::try_from(n).expect("n fits i32");
            // SINCE `frozen` has length `n` and lives for the duration of the constructor call,
            // THUS reading `n` bytes from `frozen.as_ptr()` is valid and in bounds.
            let handle = unsafe { polar_aff3ct_sc_new(k_i32, n_i32, frozen.as_ptr()) };
            assert!(!handle.is_null(), "AFF3CT SC constructor failed");
            Self { handle, n }
        }

        pub fn decode_cw(&mut self, llrs: &[f32], out_x: &mut [u8]) {
            assert_eq!(llrs.len(), self.n);
            assert_eq!(out_x.len(), self.n);
            // SINCE `self.handle` is a valid uniquely owned `ScWrapper` and both slices
            // have length `self.n` with non-overlapping borrows,
            // THUS the C++ decode call reads and writes strictly in bounds.
            unsafe {
                polar_aff3ct_sc_decode_cw(self.handle, llrs.as_ptr(), out_x.as_mut_ptr(), self.n)
            };
        }
    }

    impl Drop for Aff3ctSc {
        fn drop(&mut self) {
            // SINCE `self.handle` was allocated by `polar_aff3ct_sc_new` and is freed once,
            // THUS deleting it in `Drop` is sound.
            unsafe { polar_aff3ct_sc_free(self.handle) };
        }
    }

    pub struct Aff3ctScl {
        handle: *mut c_void,
        n: usize,
    }

    impl Aff3ctScl {
        pub fn new(k: usize, n: usize, list_size: usize, is_frozen: &[bool]) -> Self {
            assert_eq!(is_frozen.len(), n);
            let frozen: Vec<u8> = is_frozen.iter().map(|&f| u8::from(f)).collect();
            let k_i32 = i32::try_from(k).expect("k fits i32");
            let n_i32 = i32::try_from(n).expect("n fits i32");
            let l_i32 = i32::try_from(list_size).expect("list_size fits i32");
            // SINCE `frozen` has length `n` and lives for the duration of the constructor call,
            // THUS reading `n` bytes from `frozen.as_ptr()` is valid and in bounds.
            let handle = unsafe { polar_aff3ct_scl_new(k_i32, n_i32, l_i32, frozen.as_ptr()) };
            assert!(!handle.is_null(), "AFF3CT SCL constructor failed");
            Self { handle, n }
        }

        pub fn decode_cw(&mut self, llrs: &[f32], out_x: &mut [u8]) {
            assert_eq!(llrs.len(), self.n);
            assert_eq!(out_x.len(), self.n);
            // SINCE `self.handle` is a valid uniquely owned `SclWrapper` and both slices
            // have length `self.n` with non-overlapping borrows,
            // THUS the C++ decode call reads and writes strictly in bounds.
            unsafe {
                polar_aff3ct_scl_decode_cw(
                    self.handle,
                    llrs.as_ptr(),
                    out_x.as_mut_ptr(),
                    self.n,
                )
            };
        }
    }

    impl Drop for Aff3ctScl {
        fn drop(&mut self) {
            // SINCE `self.handle` was allocated by `polar_aff3ct_scl_new` and is freed once,
            // THUS deleting it in `Drop` is sound.
            unsafe { polar_aff3ct_scl_free(self.handle) };
        }
    }
}

use comnum_fec::block::BlockCode;
use comnum_fec::nr::NrPolar;
use comnum_fec::polar::PolarCode as ComnumPolarCode;
use polar::code::PolarCode;
use polar::construction::from_information_set;
use polar::decode::{ScDecoder, SclDecoder};
use polar::encode::{Encoder, SystematicEncoder, extract_info_bits_into};
use polar::nr::{NrPlan, Profile};
use polar::rate::dematch_into;
use polar_codec::{DecoderPolar, EncoderPolar};
use sc_engine::tree::polar_transform_in_place;
use sc_engine::{Rule, Traversal};
use softmetric::channel::awgn_llr_into;
use softmetric::llr::Llr;
use softmetric::quantize::UniformQuantizer;
use syndrome::polar::{PolarDecoder, PolarEncoder};
use wchannel::binary::Bits;
use wchannel::observation::BiAwgn;
use wchannel::rng::{Domain, FrameAddress, Seed};

pub const FRAME_COUNT: usize = 4;
pub const BIAWGN_SIGMA: f32 = 0.50;

pub const NR_VERIFY_CASES: &[(Profile, usize, usize)] = &[
    (Profile::Downlink, 1, 25),
    (Profile::Downlink, 39, 108),
    (Profile::Downlink, 140, 512),
    (Profile::Uplink, 12, 207),
    (Profile::Uplink, 12, 208),
    (Profile::Uplink, 14, 100),
    (Profile::Uplink, 14, 300),
    (Profile::Uplink, 19, 214),
    (Profile::Uplink, 19, 215),
    (Profile::Uplink, 20, 64),
    (Profile::Uplink, 30, 45),
    (Profile::Uplink, 30, 200),
    (Profile::Uplink, 40, 600),
];

pub struct PolarGeometry {
    pub n: usize,
    pub k: usize,
    pub is_frozen: Vec<bool>,
    pub probed_positions: Vec<usize>,
    pub sorted_info_positions: Vec<usize>,
}

pub struct StaticFrame {
    pub msg_syn: Vec<u8>,
    pub msg_sorted: Vec<u8>,
    pub sys_bits: Vec<u8>,
    pub u_true: Vec<u8>,
    pub x_true: Vec<u8>,
    pub f32_llrs: Vec<f32>,
    pub f64_llrs: Vec<f64>,
    pub i8_llrs: Vec<i8>,
}

pub struct StaticBundle {
    pub geom: PolarGeometry,
    pub code: PolarCode,
    pub frames: Vec<StaticFrame>,
}

pub struct NrFrame {
    pub payload: Vec<u8>,
    pub tx_true: Vec<u8>,
    pub f32_llrs: Vec<f32>,
    pub f64_llrs: Vec<f64>,
    pub i8_llrs: Vec<i8>,
}

pub struct NrBundle {
    pub profile: Profile,
    pub payload_len: usize,
    pub tx_len: usize,
    pub plan: NrPlan,
    pub comnum: NrPolar,
    pub frames: Vec<NrFrame>,
}

#[derive(Debug)]
pub struct VerificationReport {
    pub static_geometries_verified: usize,
    pub nr_configs_verified: usize,
    pub frames_per_case: usize,
}

/// Probe `syndrome::polar::PolarEncoder` basis vectors to extract the exact
/// natural-order frozen mask and info-coordinate ordering used by `syndrome`.
pub fn probe_geometry(n: usize, k: usize) -> PolarGeometry {
    let syn_enc = PolarEncoder::new(n, k).unwrap();
    let mut is_frozen = vec![true; n];
    let mut probed_positions = Vec::with_capacity(k);
    let mut basis = vec![0u8; k];
    let mut cw = vec![0u8; n];

    for i in 0..k {
        basis.fill(0);
        basis[i] = 1;
        syn_enc.encode(&basis, &mut cw).unwrap();
        polar_transform_in_place(&mut cw);

        let mut ones = cw
            .iter()
            .enumerate()
            .filter_map(|(pos, &bit)| (bit == 1).then_some(pos));
        let pos = ones
            .next()
            .expect("syndrome basis vector must produce a non-zero transform input");
        assert!(
            ones.next().is_none(),
            "syndrome basis vector e_{i} did not map to a single transform coordinate"
        );
        assert!(
            is_frozen[pos],
            "duplicate coordinate {pos} in syndrome basis probe"
        );
        is_frozen[pos] = false;
        probed_positions.push(pos);
    }

    let sorted_info_positions: Vec<usize> = (0..n).filter(|&i| !is_frozen[i]).collect();
    assert_eq!(sorted_info_positions.len(), k);

    PolarGeometry {
        n,
        k,
        is_frozen,
        probed_positions,
        sorted_info_positions,
    }
}

fn deterministic_bits_u8(len: usize, seed: u64) -> Vec<u8> {
    let mut rng = Seed::new(seed).stream(0).rng(Domain::BitFlip);
    (0..len).map(|_| (rng.next_u64() & 1) as u8).collect()
}

fn noisy_llrs(
    bits: &[u8],
    sigma: f32,
    noise_master: Seed,
    frame_id: u64,
) -> (Vec<f32>, Vec<f64>, Vec<i8>) {
    let n = bits.len();
    let mut ch = BiAwgn::new(
        noise_master.frame(FrameAddress {
            link: 0,
            frame: frame_id,
        }),
        sigma,
    )
    .unwrap();
    let received = ch.apply(Bits::unpacked(bits)).unwrap();
    let mut f32_llrs = vec![0.0f32; n];
    awgn_llr_into(&received, ch.variance(), &mut f32_llrs);
    assert!(f32_llrs.iter().all(|v| v.is_finite()));
    let f64_llrs: Vec<f64> = f32_llrs.iter().map(|&v| f64::from(v)).collect();
    let mut i8_llrs = vec![0i8; n];
    UniformQuantizer::<i8>::default().quantize_into(&f32_llrs, &mut i8_llrs);
    (f32_llrs, f64_llrs, i8_llrs)
}

fn build_static_frame(
    geom: &PolarGeometry,
    msg_seed: u64,
    noise_master: Seed,
    noise_frame_start: &mut u64,
) -> StaticFrame {
    let n = geom.n;
    let k = geom.k;
    let msg_syn = deterministic_bits_u8(k, msg_seed);
    let mut u_true = vec![0u8; n];
    for (&pos, &bit) in geom.probed_positions.iter().zip(&msg_syn) {
        u_true[pos] = bit;
    }

    let mut x_true = u_true.clone();
    polar_transform_in_place(&mut x_true);

    let msg_sorted: Vec<u8> = geom
        .sorted_info_positions
        .iter()
        .map(|&p| u_true[p])
        .collect();
    let sys_bits: Vec<u8> = geom
        .sorted_info_positions
        .iter()
        .map(|&p| x_true[p])
        .collect();

    let (f32_llrs, f64_llrs, i8_llrs) = loop {
        let frame_id = *noise_frame_start;
        *noise_frame_start += 1;
        let llrs = noisy_llrs(&x_true, BIAWGN_SIGMA, noise_master, frame_id);
        let init_errors = llrs
            .0
            .iter()
            .zip(&x_true)
            .filter(|&(&llr, &bit)| u8::from(llr < 0.0) != bit)
            .count();
        if init_errors >= 2 {
            break llrs;
        }
    };

    StaticFrame {
        msg_syn,
        msg_sorted,
        sys_bits,
        u_true,
        x_true,
        f32_llrs,
        f64_llrs,
        i8_llrs,
    }
}

pub fn make_static_bundle(n: usize, k: usize) -> StaticBundle {
    let geom = probe_geometry(n, k);
    let frozen = from_information_set(n, &geom.sorted_info_positions).unwrap();
    let code = PolarCode::from_frozen_set(&frozen).unwrap();

    let noise_master = Seed::new(0x504F_4C41_5200_0000 + n as u64);
    let mut frame_cursor = 0u64;
    let mut frames = Vec::with_capacity(FRAME_COUNT);
    for idx in 0..FRAME_COUNT {
        frames.push(build_static_frame(
            &geom,
            0x5354_4154_0000 + ((n as u64) << 8) + idx as u64,
            noise_master,
            &mut frame_cursor,
        ));
    }

    StaticBundle { geom, code, frames }
}

fn nr_sigma(coded_len: usize, tx_len: usize) -> f32 {
    if tx_len < 100 {
        0.25
    } else if coded_len * 10 > tx_len * 4 {
        0.30
    } else {
        0.40
    }
}

pub fn make_nr_bundle(profile: Profile, payload_len: usize, tx_len: usize) -> NrBundle {
    let plan = match profile {
        Profile::Downlink => NrPlan::downlink(payload_len, tx_len).unwrap(),
        Profile::Uplink => NrPlan::uplink(payload_len, tx_len).unwrap(),
    };
    let comnum = match profile {
        Profile::Downlink => NrPolar::downlink(payload_len, tx_len),
        Profile::Uplink => NrPolar::uplink(payload_len, tx_len),
    }
    .unwrap()
    .with_list(8)
    .unwrap();

    let p = plan.parameters();
    assert_eq!(p.payload_len(), comnum.k());
    assert_eq!(p.tx_len(), comnum.n());
    assert_eq!(p.mother_len(), comnum.mother_length());

    let mut crc_ws = plan.crc_plan().workspace().unwrap();
    let mut enc_ws = plan.encoder().workspace().unwrap();
    let mut scratch_k = vec![0u8; p.coded_len()];
    let mut scratch_cw = vec![0u8; p.mother_len()];

    let sigma = nr_sigma(p.coded_len(), p.tx_len());
    let profile_tag = match profile {
        Profile::Downlink => 0x444C_0000_0000u64,
        Profile::Uplink => 0x554C_0000_0000u64,
    };
    let noise_master = Seed::new(
        0x4E52_0000_0000_0000 ^ profile_tag ^ ((payload_len as u64) << 16) ^ (tx_len as u64),
    );

    let mut frames = Vec::with_capacity(FRAME_COUNT);
    for idx in 0..FRAME_COUNT {
        let payload = match idx {
            0 => vec![0u8; payload_len],
            1 => vec![1u8; payload_len],
            _ => deterministic_bits_u8(payload_len, noise_master.value() ^ (0x100 + idx as u64)),
        };

        let mut tx_true = vec![0u8; tx_len];
        plan.encode_bits_into(
            &payload,
            &mut tx_true,
            &mut crc_ws,
            &mut enc_ws,
            &mut scratch_k,
            &mut scratch_cw,
        )
        .unwrap();

        let tx_comnum = comnum.encode_block(&payload).unwrap();
        assert_eq!(
            tx_true, tx_comnum,
            "NR TX codeword mismatch at ({profile:?}, A={payload_len}, E={tx_len}) #{idx}"
        );

        let (f32_llrs, f64_llrs, i8_llrs) = noisy_llrs(&tx_true, sigma, noise_master, idx as u64);
        frames.push(NrFrame {
            payload,
            tx_true,
            f32_llrs,
            f64_llrs,
            i8_llrs,
        });
    }

    NrBundle {
        profile,
        payload_len,
        tx_len,
        plan,
        comnum,
        frames,
    }
}

fn verify_static_geometry(n: usize, k: usize) {
    let bundle = make_static_bundle(n, k);
    let geom = &bundle.geom;
    let code = &bundle.code;

    let enc = Encoder::new(code);
    let sys = SystematicEncoder::new(code).unwrap();
    let mut enc_ws = enc.workspace().unwrap();
    let mut chk_ws = code.check_workspace().unwrap();
    let syn_enc = PolarEncoder::new(n, k).unwrap();
    let mut pc_enc = EncoderPolar::new(k, n, &geom.is_frozen);
    let comnum_enc = ComnumPolarCode::with_positions(n, &geom.sorted_info_positions, &[]).unwrap();

    let mut cw_polar = vec![0u8; n];
    let mut cw_sys = vec![0u8; n];
    let mut cw_syn = vec![0u8; n];
    let mut cw_pc = vec![0u8; n];
    let mut extracted = vec![0u8; k];

    // 1. Static encoding bit-identity across polar, syndrome, polar_codec, and comnum-fec.
    for (idx, frame) in bundle.frames.iter().enumerate() {
        enc.encode_bits_into(&frame.msg_sorted, &mut cw_polar, &mut enc_ws)
            .unwrap();
        assert_eq!(
            cw_polar, frame.x_true,
            "polar non-systematic encoder mismatch at ({n}, {k}) #{idx}"
        );
        assert!(code.contains_bits_into(&cw_polar, &mut chk_ws).unwrap());

        sys.encode_bits_into(&frame.sys_bits, &mut cw_sys, &mut enc_ws)
            .unwrap();
        assert_eq!(
            cw_sys, frame.x_true,
            "polar systematic encoder mismatch at ({n}, {k}) #{idx}"
        );
        sys.extract_info_bits_into(&cw_sys, &mut extracted).unwrap();
        assert_eq!(extracted, frame.sys_bits);

        syn_enc.encode(&frame.msg_syn, &mut cw_syn).unwrap();
        assert_eq!(
            cw_syn, cw_polar,
            "syndrome PolarEncoder mismatch at ({n}, {k}) #{idx}"
        );

        assert!(
            pc_enc.is_codeword(&cw_polar),
            "polar_codec EncoderPolar::is_codeword rejected polar codeword at ({n}, {k}) #{idx}"
        );
        pc_enc.set_sys(true);
        pc_enc.encode(&frame.sys_bits, &mut cw_pc);
        assert_eq!(
            cw_pc, cw_sys,
            "polar_codec systematic EncoderPolar mismatch at ({n}, {k}) #{idx}"
        );

        let cw_comnum = comnum_enc.encode_block(&frame.msg_sorted).unwrap();
        assert_eq!(
            cw_comnum, cw_polar,
            "comnum-fec PolarCode encoder mismatch at ({n}, {k}) #{idx}"
        );
    }

    // 2. Static SC decoding parity (`polar` vs `syndrome`).
    let sc_f32 = ScDecoder::new(code, Rule::MinSum, Traversal::Fast).unwrap();
    let sc_i8 = ScDecoder::new(code, Rule::MinSum, Traversal::Fast).unwrap();
    let sc_exact = ScDecoder::new(code, Rule::Exact, Traversal::Fast).unwrap();
    let mut ws_sc_f32 = sc_f32.workspace::<f32>().unwrap();
    let mut ws_sc_i8 = sc_i8.workspace::<i8>().unwrap();
    let mut ws_sc_exact = sc_exact.workspace::<f32>().unwrap();
    let syn_sc = PolarDecoder::new(n, k, 1, None).unwrap();
    let mut aff3ct_sc = aff3ct::Aff3ctSc::new(k, n, &geom.is_frozen);

    let mut u_out = vec![0u8; n];
    let mut u_tmp = vec![0u8; n];
    let mut msg_out = vec![0u8; k];
    let mut syn_out = vec![0u8; k];
    let mut syn_sorted = vec![0u8; k];
    let mut aff3ct_x = vec![0u8; n];

    for (idx, frame) in bundle.frames.iter().enumerate() {
        sc_f32
            .decode_into(&frame.f32_llrs, &mut ws_sc_f32, &mut u_out)
            .unwrap();
        assert_eq!(u_out, frame.u_true, "polar SC f32 failed ({n},{k}) #{idx}");
        extract_info_bits_into(code, &u_out, &mut msg_out, &mut enc_ws).unwrap();
        assert_eq!(msg_out, frame.msg_sorted);

        sc_i8
            .decode_into(&frame.i8_llrs, &mut ws_sc_i8, &mut u_out)
            .unwrap();
        assert_eq!(u_out, frame.u_true, "polar SC i8 failed ({n},{k}) #{idx}");

        sc_exact
            .decode_into(&frame.f32_llrs, &mut ws_sc_exact, &mut u_out)
            .unwrap();
        assert_eq!(
            u_out, frame.u_true,
            "polar SC Exact f32 failed ({n},{k}) #{idx}"
        );

        syn_sc.decode_sc(&frame.f32_llrs, &mut syn_out).unwrap();
        assert_eq!(
            syn_out, frame.msg_syn,
            "syndrome SC mismatch at ({n},{k}) #{idx}"
        );
        u_tmp.fill(0);
        for (&pos, &bit) in geom.probed_positions.iter().zip(&syn_out) {
            u_tmp[pos] = bit;
        }
        for (dst, &pos) in syn_sorted.iter_mut().zip(&geom.sorted_info_positions) {
            *dst = u_tmp[pos];
        }
        assert_eq!(msg_out, syn_sorted);

        aff3ct_sc.decode_cw(&frame.f32_llrs, &mut aff3ct_x);
        assert_eq!(
            aff3ct_x, frame.x_true,
            "AFF3CT SC_fast_sys mismatch at ({n},{k}) #{idx}"
        );
    }

    // 3. Static SCL parity (`L = 4, 8`: `polar` vs `syndrome`, `polar_codec`, `comnum-fec`).
    for list_size in [4usize, 8usize] {
        let scl_f32 = SclDecoder::new(code, list_size, Rule::MinSum, Traversal::Fast).unwrap();
        let scl_i8 = SclDecoder::new(code, list_size, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws_scl_f32 = scl_f32.workspace::<f32>().unwrap();
        let mut ws_scl_i8 = scl_i8.workspace::<i8>().unwrap();

        let syn_scl = PolarDecoder::new(n, k, list_size, None).unwrap();
        let mut pc_dec = DecoderPolar::new(k, n, list_size, &geom.is_frozen);
        let comnum_dec = ComnumPolarCode::with_positions(n, &geom.sorted_info_positions, &[])
            .unwrap()
            .with_list(list_size)
            .unwrap();
        let mut aff3ct_scl = aff3ct::Aff3ctScl::new(k, n, list_size, &geom.is_frozen);

        let mut pc_out = vec![0u8; k];
        for (idx, frame) in bundle.frames.iter().enumerate() {
            scl_f32
                .decode_into(&frame.f32_llrs, &mut ws_scl_f32, &mut u_out)
                .unwrap();
            assert_eq!(
                u_out, frame.u_true,
                "polar SCL L={list_size} f32 failed ({n},{k}) #{idx}"
            );
            extract_info_bits_into(code, &u_out, &mut msg_out, &mut enc_ws).unwrap();
            assert_eq!(msg_out, frame.msg_sorted);

            scl_i8
                .decode_into(&frame.i8_llrs, &mut ws_scl_i8, &mut u_out)
                .unwrap();
            assert_eq!(
                u_out, frame.u_true,
                "polar SCL L={list_size} i8 failed ({n},{k}) #{idx}"
            );

            syn_scl.decode_scl(&frame.f32_llrs, &mut syn_out).unwrap();
            assert_eq!(
                syn_out, frame.msg_syn,
                "syndrome SCL L={list_size} mismatch at ({n},{k}) #{idx}"
            );

            let _status = pc_dec.decode(&frame.f32_llrs, &mut pc_out);
            assert_eq!(
                pc_out, frame.sys_bits,
                "polar_codec SCL L={list_size} mismatch at ({n},{k}) #{idx}"
            );

            let comnum_paths = comnum_dec.decode_list(&frame.f64_llrs).unwrap();
            assert!(
                !comnum_paths.is_empty() && comnum_paths[0] == msg_out,
                "comnum-fec SCL L={list_size} mismatch at ({n},{k}) #{idx}"
            );

            aff3ct_scl.decode_cw(&frame.f32_llrs, &mut aff3ct_x);
            assert_eq!(
                aff3ct_x, frame.x_true,
                "AFF3CT SCL_fast_sys L={list_size} mismatch at ({n},{k}) #{idx}"
            );
        }
    }
}

struct NrDecodeScratch<'a, L: Llr> {
    mother_llrs: Vec<L>,
    scl_ws: polar::decode::SclWorkspace<L>,
    u_hat: Vec<u8>,
    cand_k: Vec<u8>,
    enc_ws: &'a mut polar::encode::EncodeWorkspace,
    crc_ws: &'a mut polar::crc::CrcWorkspace,
}

fn decode_nr_verify<L: Llr>(
    plan: &NrPlan,
    scl: &SclDecoder<'_, PolarCode>,
    rx_llrs: &[L],
    sc: &mut NrDecodeScratch<'_, L>,
    out_payload: &mut [u8],
) {
    dematch_into(plan.rate_plan(), rx_llrs, &mut sc.mother_llrs).unwrap();
    let outcome = scl
        .decode_crc_into(
            &sc.mother_llrs,
            plan.crc_plan(),
            &mut sc.scl_ws,
            &mut sc.u_hat,
        )
        .unwrap();
    assert!(
        outcome.is_verified(),
        "polar NR decode missed CRC at ({:?}, A={}, E={})",
        plan.parameters().profile(),
        plan.parameters().payload_len(),
        plan.parameters().tx_len()
    );
    extract_info_bits_into(plan.code(), &sc.u_hat, &mut sc.cand_k, sc.enc_ws).unwrap();
    plan.crc_plan()
        .extract_payload_into(&sc.cand_k, out_payload, sc.crc_ws);
}

fn verify_nr_config(profile: Profile, payload_len: usize, tx_len: usize) {
    let bundle = make_nr_bundle(profile, payload_len, tx_len);
    let plan = &bundle.plan;
    let p = plan.parameters();

    let scl_f32 = SclDecoder::new(plan.code(), 8, Rule::MinSum, Traversal::Fast).unwrap();
    let scl_i8 = SclDecoder::new(plan.code(), 8, Rule::MinSum, Traversal::Fast).unwrap();
    let mut enc_ws = plan.encoder().workspace().unwrap();
    let mut crc_ws = plan.crc_plan().workspace().unwrap();
    let mut chk_ws = plan.code().check_workspace().unwrap();

    let mut scratch_k = vec![0u8; p.coded_len()];
    let mut scratch_cw = vec![0u8; p.mother_len()];
    let mut tx_buf = vec![0u8; tx_len];
    let mut f32_sc = NrDecodeScratch {
        mother_llrs: vec![0.0f32; p.mother_len()],
        scl_ws: scl_f32.workspace::<f32>().unwrap(),
        u_hat: vec![0u8; p.mother_len()],
        cand_k: vec![0u8; p.coded_len()],
        enc_ws: &mut enc_ws,
        crc_ws: &mut crc_ws,
    };
    let mut i8_enc_ws = plan.encoder().workspace().unwrap();
    let mut i8_crc_ws = plan.crc_plan().workspace().unwrap();
    let mut i8_sc = NrDecodeScratch {
        mother_llrs: vec![0i8; p.mother_len()],
        scl_ws: scl_i8.workspace::<i8>().unwrap(),
        u_hat: vec![0u8; p.mother_len()],
        cand_k: vec![0u8; p.coded_len()],
        enc_ws: &mut i8_enc_ws,
        crc_ws: &mut i8_crc_ws,
    };
    let mut polar_decoded = vec![0u8; payload_len];

    for (idx, frame) in bundle.frames.iter().enumerate() {
        plan.encode_bits_into(
            &frame.payload,
            &mut tx_buf,
            f32_sc.crc_ws,
            f32_sc.enc_ws,
            &mut scratch_k,
            &mut scratch_cw,
        )
        .unwrap();
        assert!(
            plan.code()
                .contains_bits_into(&scratch_cw, &mut chk_ws)
                .unwrap()
        );
        assert_eq!(tx_buf, frame.tx_true);
        assert_eq!(
            bundle.comnum.encode_block(&frame.payload).unwrap(),
            tx_buf,
            "NR TX mismatch at ({profile:?}, A={payload_len}, E={tx_len}) #{idx}"
        );

        decode_nr_verify(
            plan,
            &scl_f32,
            &frame.f32_llrs,
            &mut f32_sc,
            &mut polar_decoded,
        );
        assert_eq!(polar_decoded, frame.payload);

        let comnum_decoded = bundle.comnum.decode_block(&frame.f64_llrs).unwrap();
        assert_eq!(
            comnum_decoded, polar_decoded,
            "NR decoded payload mismatch at ({profile:?}, A={payload_len}, E={tx_len}) #{idx}"
        );

        decode_nr_verify(
            plan,
            &scl_i8,
            &frame.i8_llrs,
            &mut i8_sc,
            &mut polar_decoded,
        );
        assert_eq!(polar_decoded, frame.payload);
    }
}

/// Verify bit-identical TX codewords and decoded payload agreement between
/// `polar` and permissive competitors (`syndrome`, `polar_codec`, `comnum-fec`)
/// across matched static polar geometries and 5G NR TS 38.212 configurations.
pub fn verify_all() -> VerificationReport {
    let static_cases = [(256usize, 128usize), (1024usize, 512usize)];
    for &(n, k) in &static_cases {
        verify_static_geometry(n, k);
    }

    for &(profile, payload_len, tx_len) in NR_VERIFY_CASES {
        verify_nr_config(profile, payload_len, tx_len);
    }

    VerificationReport {
        static_geometries_verified: static_cases.len(),
        nr_configs_verified: NR_VERIFY_CASES.len(),
        frames_per_case: FRAME_COUNT,
    }
}

#[cfg(test)]
mod tests {
    use super::{FRAME_COUNT, NR_VERIFY_CASES, verify_all};

    #[test]
    fn verify_all_matches_competitors() {
        let rep = verify_all();
        assert_eq!(rep.static_geometries_verified, 2);
        assert_eq!(rep.nr_configs_verified, NR_VERIFY_CASES.len());
        assert_eq!(rep.frames_per_case, FRAME_COUNT);
    }
}
