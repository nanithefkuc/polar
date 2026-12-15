//! Public-API Criterion benchmarks for `polar`.

#![forbid(unsafe_code)]

use std::hint::black_box;

use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, Criterion, Throughput, criterion_group, criterion_main};
use linear_code::code::{Code, Dimension};
use polar::code::PolarCode;
use polar::construction::{FrozenSet, polarization_weight};
use polar::crc::{Crc, CrcPlan, CrcPolicy, InputInterleaver};
use polar::decode::{
    BatchScWorkspaces, BatchSclWorkspaces, ScDecoder, SclDecoder, decode_sc_batch_into,
    decode_scl_batch_into,
};
use polar::encode::{Encoder, SystematicEncoder, extract_info_bits_into};
use polar::error::Error;
use polar::nr::{NrPlan, SUBBLOCK_P};
use polar::precode::{DEFAULT_DEPENDENCY_LIMIT, Pac, ParityChecks};
use polar::rate::{Harq, RatePlan, dematch_into, transmit_bits_into};
use ratematch::interleave::subblocks;
use ratematch::schedule::{Schedule, Shortening};
use sc_engine::{Rule, Traversal};
use softmetric::channel::awgn_llr_into;
use softmetric::llr::Llr;
use softmetric::quantize::UniformQuantizer;
use wchannel::binary::Bits;
use wchannel::observation::BiAwgn;
use wchannel::rng::{Domain, FrameAddress, Seed};

#[cfg(feature = "parallel")]
use polar::decode::{decode_sc_batch_par_into, decode_scl_batch_par_into};

const BIAWGN_SIGMA: f32 = 0.50;
const BATCH_FRAMES: usize = 64;

struct NoisyFrame {
    f32_llrs: Vec<f32>,
    i8_llrs: Vec<i8>,
}

fn deterministic_bits_u8(len: usize, seed: u64) -> Vec<u8> {
    let mut rng = Seed::new(seed).stream(0).rng(Domain::BitFlip);
    (0..len).map(|_| (rng.next_u64() & 1) as u8).collect()
}

fn noisy_frame(codeword: &[u8], seed: u64, frame: u64) -> NoisyFrame {
    let key = Seed::new(seed).frame(FrameAddress { link: 0, frame });
    let mut ch = BiAwgn::new(key, BIAWGN_SIGMA).unwrap();
    let received = ch.apply(Bits::unpacked(codeword)).unwrap();
    let mut f32_llrs = vec![0.0f32; codeword.len()];
    awgn_llr_into(&received, ch.variance(), &mut f32_llrs);
    let mut i8_llrs = vec![0i8; codeword.len()];
    UniformQuantizer::<i8>::default().quantize_into(&f32_llrs, &mut i8_llrs);
    NoisyFrame { f32_llrs, i8_llrs }
}

fn static_pw_code(n: usize, k: usize) -> PolarCode {
    let order = polarization_weight(n).unwrap();
    let frozen = FrozenSet::from_order(&order, k).unwrap();
    PolarCode::from_frozen_set(&frozen).unwrap()
}

fn encode_nonsys_frame(code: &PolarCode, msg_seed: u64, noise_seed: u64) -> (Vec<u8>, NoisyFrame) {
    let enc = Encoder::new(code);
    let mut enc_ws = enc.workspace().unwrap();
    let msg = deterministic_bits_u8(code.dimension(), msg_seed);
    let mut cw = vec![0u8; code.length()];
    enc.encode_bits_into(&msg, &mut cw, &mut enc_ws).unwrap();
    let frame = noisy_frame(&cw, noise_seed, 0);
    (cw, frame)
}

fn bench_sc_case<L: Llr>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    code: &PolarCode,
    rule: Rule,
    channel: &[L],
) {
    let dec = ScDecoder::new(code, rule, Traversal::Fast).unwrap();
    let mut ws = dec.workspace::<L>().unwrap();
    let mut out_u = vec![0u8; code.length()];
    dec.decode_into(channel, &mut ws, &mut out_u).unwrap();

    group.bench_function(name, |b| {
        b.iter(|| {
            let res = dec.decode_into(black_box(channel), &mut ws, &mut out_u);
            black_box(res.unwrap())
        });
    });
}

fn bench_scl_case<L: Llr>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    code: &PolarCode,
    list_size: usize,
    crc: Option<&CrcPlan>,
    channel: &[L],
) {
    let dec = SclDecoder::new(code, list_size, Rule::MinSum, Traversal::Fast).unwrap();
    let mut ws = dec.workspace::<L>().unwrap();
    let mut out_u = vec![0u8; code.length()];

    match crc {
        Some(plan) => {
            dec.decode_crc_into(channel, plan, &mut ws, &mut out_u)
                .unwrap();
            group.bench_function(name, |b| {
                b.iter(|| {
                    let res = dec.decode_crc_into(black_box(channel), plan, &mut ws, &mut out_u);
                    black_box(res.unwrap())
                });
            });
        }
        None => {
            dec.decode_into(channel, &mut ws, &mut out_u).unwrap();
            group.bench_function(name, |b| {
                b.iter(|| {
                    let res = dec.decode_into(black_box(channel), &mut ws, &mut out_u);
                    black_box(res.unwrap())
                });
            });
        }
    }
}

fn bench_nr_decode_case<L: Llr>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    plan: &NrPlan,
    rx_llrs: &[L],
) {
    let p = plan.parameters();
    let code = plan.code();
    let crc = plan.crc_plan();
    let rate = plan.rate_plan();
    let scl = SclDecoder::new(code, 8, Rule::MinSum, Traversal::Fast).unwrap();
    let mut scl_ws = scl.workspace::<L>().unwrap();
    let mut enc_ws = plan.encoder().workspace().unwrap();
    let mut crc_ws = crc.workspace().unwrap();
    let mut mother_llrs = vec![L::default(); p.mother_len()];
    let mut u_hat = vec![0u8; p.mother_len()];
    let mut cand_k = vec![0u8; p.coded_len()];
    let mut out_payload = vec![0u8; p.payload_len()];

    dematch_into(rate, rx_llrs, &mut mother_llrs).unwrap();
    scl.decode_crc_into(&mother_llrs, crc, &mut scl_ws, &mut u_hat)
        .unwrap();
    extract_info_bits_into(code, &u_hat, &mut cand_k, &mut enc_ws).unwrap();
    crc.extract_payload_into(&cand_k, &mut out_payload, &mut crc_ws);

    group.bench_function(name, |b| {
        b.iter(|| {
            dematch_into(rate, black_box(rx_llrs), &mut mother_llrs).unwrap();
            let outcome = scl.decode_crc_into(&mother_llrs, crc, &mut scl_ws, &mut u_hat);
            extract_info_bits_into(code, &u_hat, &mut cand_k, &mut enc_ws).unwrap();
            crc.extract_payload_into(&cand_k, &mut out_payload, &mut crc_ws);
            black_box(outcome.unwrap());
            black_box(&out_payload);
        });
    });
}

fn bench_dematch_case<L: Llr>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    plan: &RatePlan,
    rx: &[L],
) {
    let mut mother = vec![L::default(); plan.code_len()];
    dematch_into(plan, rx, &mut mother).unwrap();

    group.bench_function(name, |b| {
        b.iter(|| {
            dematch_into(plan, black_box(rx), &mut mother).unwrap();
            black_box(&mother);
        });
    });
}

fn bench_harq_case<L: Llr>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    round1: &RatePlan,
    rx1: &[L],
    round2: &RatePlan,
    rx2: &[L],
) {
    let mut harq = Harq::<L>::new(round1).unwrap();
    harq.combine(round1, rx1).unwrap();
    harq.combine(round2, rx2).unwrap();

    group.bench_function(name, |b| {
        b.iter(|| {
            harq.reset();
            harq.combine(round1, black_box(rx1)).unwrap();
            harq.combine(round2, black_box(rx2)).unwrap();
            black_box(harq.channel());
        });
    });
}

fn bench_encode(c: &mut Criterion) {
    for (n, k) in [(256usize, 128usize), (1024usize, 512usize)] {
        let code = static_pw_code(n, k);
        let msg = deterministic_bits_u8(k, 0x454E_4300 + n as u64);

        let enc = Encoder::new(&code);
        let mut enc_ws = enc.workspace().unwrap();
        let sys = SystematicEncoder::new(&code).unwrap();
        let mut sys_ws = sys.workspace().unwrap();
        let mut cw = vec![0u8; n];

        let mut group = c.benchmark_group(format!("encode/n{n}_k{k}"));
        group.throughput(Throughput::Elements(n as u64));

        group.bench_function("nonsystematic", |b| {
            b.iter(|| {
                enc.encode_bits_into(black_box(&msg), &mut cw, &mut enc_ws)
                    .unwrap();
                black_box(&cw);
            });
        });

        group.bench_function("systematic", |b| {
            b.iter(|| {
                sys.encode_bits_into(black_box(&msg), &mut cw, &mut sys_ws)
                    .unwrap();
                black_box(&cw);
            });
        });

        group.finish();
    }
}

fn bench_sc_decode(c: &mut Criterion) {
    for (n, k) in [(256usize, 128usize), (1024usize, 512usize)] {
        let code = static_pw_code(n, k);
        let (_, frame) = encode_nonsys_frame(&code, 0x5343_4D00 + n as u64, 0x5343_4E00 + n as u64);

        let mut group = c.benchmark_group(format!("sc_decode/n{n}_k{k}"));
        group.throughput(Throughput::Elements(n as u64));

        bench_sc_case(
            &mut group,
            "minsum_i8_fast",
            &code,
            Rule::MinSum,
            &frame.i8_llrs,
        );
        bench_sc_case(
            &mut group,
            "minsum_f32_fast",
            &code,
            Rule::MinSum,
            &frame.f32_llrs,
        );
        bench_sc_case(
            &mut group,
            "exact_f32_fast",
            &code,
            Rule::Exact,
            &frame.f32_llrs,
        );

        group.finish();
    }
}

fn bench_scl_precoded_decode(c: &mut Criterion) {
    // Static SCL (L = 4, 8) and PostList CA-SCL (L = 8, CRC-16-CCITT) at (256, 128).
    let n = 256usize;
    let k = 128usize;
    let order = polarization_weight(n).unwrap();
    let frozen = FrozenSet::from_order(&order, k).unwrap();
    let static_code = PolarCode::from_frozen_set(&frozen).unwrap();
    let (_, static_frame) = encode_nonsys_frame(&static_code, 0x5343_4C01, 0x5343_4C02);

    let crc_plan = CrcPlan::new(
        Crc::crc16_ccitt(),
        InputInterleaver::identity(k).unwrap(),
        CrcPolicy::PostList,
    )
    .unwrap();
    let mut crc_ws = crc_plan.workspace().unwrap();
    let ca_payload = deterministic_bits_u8(crc_plan.payload_len(), 0x4341_5343_0001);
    let mut ca_msg_k = vec![0u8; k];
    crc_plan
        .encode_into(&ca_payload, &mut ca_msg_k, &mut crc_ws)
        .unwrap();
    let ca_enc = Encoder::new(&static_code);
    let mut ca_enc_ws = ca_enc.workspace().unwrap();
    let mut ca_cw = vec![0u8; n];
    ca_enc
        .encode_bits_into(&ca_msg_k, &mut ca_cw, &mut ca_enc_ws)
        .unwrap();
    let ca_frame = noisy_frame(&ca_cw, 0x4341_5343_0002, 0);

    // PC-Polar (N=256, K=128) with 3 cyclic-5 parity checks.
    let info_coords: Vec<usize> = frozen.info_indices().iter().map(|&i| i as usize).collect();
    let has_prior_lane = |p: usize| info_coords.iter().any(|&j| j < p && j % 5 == p % 5);
    let pc_coords: Vec<usize> = (0..n)
        .rev()
        .filter(|&p| frozen.is_frozen(p) && has_prior_lane(p))
        .take(3)
        .collect();
    assert_eq!(pc_coords.len(), 3);
    let pc_checks = ParityChecks::new_cyclic_5(n, &info_coords, &pc_coords).unwrap();
    let pc_code = PolarCode::from_parity_checks(&pc_checks).unwrap();
    assert!(!pc_code.is_static());
    let (_, pc_frame) = encode_nonsys_frame(&pc_code, 0x5043_504F_0001, 0x5043_504F_0002);

    let mut group = c.benchmark_group("scl_decode/n256_k128");
    group.throughput(Throughput::Elements(n as u64));

    for list_size in [4usize, 8usize] {
        bench_scl_case(
            &mut group,
            &format!("static_l{list_size}_i8_fast"),
            &static_code,
            list_size,
            None,
            &static_frame.i8_llrs,
        );
        bench_scl_case(
            &mut group,
            &format!("static_l{list_size}_f32_fast"),
            &static_code,
            list_size,
            None,
            &static_frame.f32_llrs,
        );
    }

    bench_scl_case(
        &mut group,
        "ca_scl_crc16_l8_i8_fast",
        &static_code,
        8,
        Some(&crc_plan),
        &ca_frame.i8_llrs,
    );
    bench_scl_case(
        &mut group,
        "ca_scl_crc16_l8_f32_fast",
        &static_code,
        8,
        Some(&crc_plan),
        &ca_frame.f32_llrs,
    );
    bench_scl_case(
        &mut group,
        "pc_polar_l8_i8_fast",
        &pc_code,
        8,
        None,
        &pc_frame.i8_llrs,
    );
    bench_scl_case(
        &mut group,
        "pc_polar_l8_f32_fast",
        &pc_code,
        8,
        None,
        &pc_frame.f32_llrs,
    );
    group.finish();

    // PAC (N=128, K=64) with Arikan (133)_8 polynomial.
    let pac_n = 128usize;
    let pac_k = 64usize;
    let pac_order = polarization_weight(pac_n).unwrap();
    let pac_frozen = FrozenSet::from_order(&pac_order, pac_k).unwrap();
    let pac = Pac::new(&[1, 0, 1, 1, 0, 1, 1]).unwrap();
    let pac_code = PolarCode::from_pac(&pac_frozen, &pac, DEFAULT_DEPENDENCY_LIMIT).unwrap();
    let (_, pac_frame) = encode_nonsys_frame(&pac_code, 0x5041_4300_0001, 0x5041_4300_0002);

    let mut pac_group = c.benchmark_group("pac_decode/n128_k64");
    pac_group.throughput(Throughput::Elements(pac_n as u64));
    bench_scl_case(
        &mut pac_group,
        "pac_133_l8_i8_fast",
        &pac_code,
        8,
        None,
        &pac_frame.i8_llrs,
    );
    bench_scl_case(
        &mut pac_group,
        "pac_133_l8_f32_fast",
        &pac_code,
        8,
        None,
        &pac_frame.f32_llrs,
    );
    pac_group.finish();
}

fn bench_nr_pipelines(c: &mut Criterion) {
    let cases = [
        ("dci_a39_e108", NrPlan::dci(39, 108, 0xCAFE).unwrap()),
        ("uplink_pc_a14_e208", NrPlan::uplink(14, 208).unwrap()),
        ("uplink_crc11_a48_e256", NrPlan::uplink(48, 256).unwrap()),
        (
            "uplink_crc11_a359_e1088",
            NrPlan::uplink(359, 1088).unwrap(),
        ),
    ];

    for (idx, (name, plan)) in cases.iter().enumerate() {
        let p = plan.parameters();
        let payload = deterministic_bits_u8(p.payload_len(), 0x4E52_0000 + idx as u64);
        let mut crc_ws = plan.crc_plan().workspace().unwrap();
        let mut enc_ws = plan.encoder().workspace().unwrap();
        let mut scratch_k = vec![0u8; p.coded_len()];
        let mut scratch_cw = vec![0u8; p.mother_len()];
        let mut tx = vec![0u8; p.tx_len()];
        plan.encode_bits_into(
            &payload,
            &mut tx,
            &mut crc_ws,
            &mut enc_ws,
            &mut scratch_k,
            &mut scratch_cw,
        )
        .unwrap();
        let rx_frame = noisy_frame(&tx, 0x4E52_1000 + idx as u64, 0);

        let mut group = c.benchmark_group(format!("nr/{name}"));
        group.throughput(Throughput::Elements(p.tx_len() as u64));

        group.bench_function("encode", |b| {
            b.iter(|| {
                plan.encode_bits_into(
                    black_box(&payload),
                    &mut tx,
                    &mut crc_ws,
                    &mut enc_ws,
                    &mut scratch_k,
                    &mut scratch_cw,
                )
                .unwrap();
                black_box(&tx);
            });
        });

        bench_nr_decode_case(&mut group, "decode_l8_f32", plan, &rx_frame.f32_llrs);
        bench_nr_decode_case(&mut group, "decode_l8_i8", plan, &rx_frame.i8_llrs);

        group.finish();
    }
}

fn bench_rate_and_harq(c: &mut Criterion) {
    let n = 512usize;
    let e = 256usize;
    let code = static_pw_code(n, 192);
    let sub = subblocks(n, &SUBBLOCK_P).unwrap();
    let sched1 = sub
        .then(&Schedule::circular(n, 0, e, &[]).unwrap())
        .unwrap();
    let sched2 = sub
        .then(&Schedule::circular(n, e, e, &[]).unwrap())
        .unwrap();
    let round1 = RatePlan::new(&code, sched1, Shortening::new(n, &[]).unwrap()).unwrap();
    let round2 = RatePlan::new(&code, sched2, Shortening::new(n, &[]).unwrap()).unwrap();

    let (cw, _) = encode_nonsys_frame(&code, 0x4841_5251_0001, 0x4841_5251_0002);
    let mut tx1 = vec![0u8; e];
    let mut tx2 = vec![0u8; e];
    transmit_bits_into(&round1, &cw, &mut tx1).unwrap();
    transmit_bits_into(&round2, &cw, &mut tx2).unwrap();
    let rx1 = noisy_frame(&tx1, 0x4841_5251_0003, 0);
    let rx2 = noisy_frame(&tx2, 0x4841_5251_0004, 1);

    let mut group = c.benchmark_group("rate/n512_e256");
    group.throughput(Throughput::Elements(e as u64));
    bench_dematch_case(&mut group, "dematch_f32", &round1, &rx1.f32_llrs);
    bench_dematch_case(&mut group, "dematch_i8", &round1, &rx1.i8_llrs);

    group.throughput(Throughput::Elements((2 * e) as u64));
    bench_harq_case(
        &mut group,
        "harq_2round_f32",
        &round1,
        &rx1.f32_llrs,
        &round2,
        &rx2.f32_llrs,
    );
    bench_harq_case(
        &mut group,
        "harq_2round_i8",
        &round1,
        &rx1.i8_llrs,
        &round2,
        &rx2.i8_llrs,
    );
    group.finish();
}

fn bench_batch(c: &mut Criterion) {
    let n = 256usize;
    let k = 128usize;
    let code = static_pw_code(n, k);
    let enc = Encoder::new(&code);
    let mut enc_ws = enc.workspace().unwrap();
    let mut cw = vec![0u8; n];
    let mut flat_i8 = Vec::with_capacity(BATCH_FRAMES * n);

    for frame_id in 0..BATCH_FRAMES {
        let msg = deterministic_bits_u8(k, 0x4241_5400 + frame_id as u64);
        enc.encode_bits_into(&msg, &mut cw, &mut enc_ws).unwrap();
        let noisy = noisy_frame(&cw, 0x4241_54FF, frame_id as u64);
        flat_i8.extend_from_slice(&noisy.i8_llrs);
    }

    let sc_dec = ScDecoder::new(&code, Rule::MinSum, Traversal::Fast).unwrap();
    let mut sc_ws_seq = BatchScWorkspaces::<i8>::new(&sc_dec, 1).unwrap();
    let scl_dec = SclDecoder::new(&code, 4, Rule::MinSum, Traversal::Fast).unwrap();
    let mut scl_ws_seq = BatchSclWorkspaces::<i8>::new(&scl_dec, 1).unwrap();

    let mut out_u = vec![0u8; BATCH_FRAMES * n];
    let dummy = Error::InvalidBit { index: 0, value: 9 };
    let mut results = vec![Err(dummy.clone()); BATCH_FRAMES];

    decode_sc_batch_into(&sc_dec, &flat_i8, &mut sc_ws_seq, &mut out_u, &mut results);
    assert!(results.iter().all(Result::is_ok));
    decode_scl_batch_into(
        &scl_dec,
        &flat_i8,
        None,
        &mut scl_ws_seq,
        &mut out_u,
        &mut results,
    );
    assert!(results.iter().all(Result::is_ok));

    let mut group = c.benchmark_group("batch64/n256_k128");
    group.throughput(Throughput::Elements((BATCH_FRAMES * n) as u64));

    group.bench_function("sc_i8_serial", |b| {
        b.iter(|| {
            decode_sc_batch_into(
                &sc_dec,
                black_box(&flat_i8),
                &mut sc_ws_seq,
                &mut out_u,
                &mut results,
            );
            black_box(&out_u);
        });
    });

    #[cfg(feature = "parallel")]
    {
        let workers = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);
        let mut sc_ws_par = BatchScWorkspaces::<i8>::new(&sc_dec, workers).unwrap();
        let mut out_par = vec![0u8; BATCH_FRAMES * n];
        let mut res_par = vec![Err(dummy.clone()); BATCH_FRAMES];
        decode_sc_batch_par_into(
            &sc_dec,
            &flat_i8,
            &mut sc_ws_par,
            &mut out_par,
            &mut res_par,
        );
        assert!(res_par.iter().all(Result::is_ok));

        group.bench_function("sc_i8_parallel", |b| {
            b.iter(|| {
                decode_sc_batch_par_into(
                    &sc_dec,
                    black_box(&flat_i8),
                    &mut sc_ws_par,
                    &mut out_par,
                    &mut res_par,
                );
                black_box(&out_par);
            });
        });
    }

    group.bench_function("scl_l4_i8_serial", |b| {
        b.iter(|| {
            decode_scl_batch_into(
                &scl_dec,
                black_box(&flat_i8),
                None,
                &mut scl_ws_seq,
                &mut out_u,
                &mut results,
            );
            black_box(&out_u);
        });
    });

    #[cfg(feature = "parallel")]
    {
        let workers = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);
        let mut scl_ws_par = BatchSclWorkspaces::<i8>::new(&scl_dec, workers).unwrap();
        let mut out_par = vec![0u8; BATCH_FRAMES * n];
        let mut res_par = vec![Err(dummy); BATCH_FRAMES];
        decode_scl_batch_par_into(
            &scl_dec,
            &flat_i8,
            None,
            &mut scl_ws_par,
            &mut out_par,
            &mut res_par,
        );
        assert!(res_par.iter().all(Result::is_ok));

        group.bench_function("scl_l4_i8_parallel", |b| {
            b.iter(|| {
                decode_scl_batch_par_into(
                    &scl_dec,
                    black_box(&flat_i8),
                    None,
                    &mut scl_ws_par,
                    &mut out_par,
                    &mut res_par,
                );
                black_box(&out_par);
            });
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_encode,
    bench_sc_decode,
    bench_scl_precoded_decode,
    bench_nr_pipelines,
    bench_rate_and_harq,
    bench_batch
);
criterion_main!(benches);
