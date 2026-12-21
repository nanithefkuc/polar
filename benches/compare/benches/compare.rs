//! Criterion permissive-competitor comparison benchmarks for `polar`.

#![forbid(unsafe_code)]

use std::hint::black_box;
use std::time::Duration;

use comnum_fec::block::BlockCode;
use comnum_fec::polar::PolarCode as ComnumPolarCode;
use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, Criterion, Throughput, criterion_group, criterion_main};
use polar::decode::{ScDecoder, SclDecoder};
use polar::encode::{Encoder, SystematicEncoder, extract_info_bits_into};
use polar::nr::Profile;
use polar::rate::dematch_into;
use polar_codec::{DecoderPolar, EncoderPolar};
use polar_compare::{
    FRAME_COUNT, NrBundle, NrFrame, StaticBundle, StaticFrame, aff3ct, make_nr_bundle,
    make_static_bundle, verify_all,
};
use sc_engine::{Rule, Traversal};
use softmetric::llr::Llr;
use syndrome::polar::{PolarDecoder, PolarEncoder};

fn bench_polar_sc_case<L: Llr, F: Fn(&StaticFrame) -> &[L]>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    bundle: &StaticBundle,
    get_llrs: F,
) {
    let dec = ScDecoder::new(&bundle.code, Rule::MinSum, Traversal::Fast).unwrap();
    let mut ws = dec.workspace::<L>().unwrap();
    let mut out_u = vec![0u8; bundle.geom.n];
    let mut idx = 0usize;
    group.bench_function(name, |b| {
        b.iter(|| {
            let ch = get_llrs(&bundle.frames[idx]);
            idx = (idx + 1) % FRAME_COUNT;
            black_box(dec.decode_into(black_box(ch), &mut ws, &mut out_u).unwrap())
        });
    });
}

fn bench_polar_scl_case<L: Llr, F: Fn(&StaticFrame) -> &[L]>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    bundle: &StaticBundle,
    list_size: usize,
    get_llrs: F,
) {
    let dec = SclDecoder::new(&bundle.code, list_size, Rule::MinSum, Traversal::Fast).unwrap();
    let mut ws = dec.workspace::<L>().unwrap();
    let mut out_u = vec![0u8; bundle.geom.n];
    let mut idx = 0usize;
    group.bench_function(name, |b| {
        b.iter(|| {
            let ch = get_llrs(&bundle.frames[idx]);
            idx = (idx + 1) % FRAME_COUNT;
            black_box(dec.decode_into(black_box(ch), &mut ws, &mut out_u).unwrap())
        });
    });
}

fn bench_polar_nr_decode<L: Llr, F: Fn(&NrFrame) -> &[L]>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    bundle: &NrBundle,
    get_llrs: F,
) {
    let plan = &bundle.plan;
    let p = plan.parameters();
    let scl = SclDecoder::new(plan.code(), 8, Rule::MinSum, Traversal::Fast).unwrap();
    let mut ws = scl.workspace::<L>().unwrap();
    let mut enc_ws = plan.encoder().workspace().unwrap();
    let mut crc_ws = plan.crc_plan().workspace().unwrap();
    let mut mother = vec![L::default(); p.mother_len()];
    let mut u_hat = vec![0u8; p.mother_len()];
    let mut cand_k = vec![0u8; p.coded_len()];
    let mut out_payload = vec![0u8; bundle.payload_len];
    let mut idx = 0usize;
    group.bench_function(name, |b| {
        b.iter(|| {
            let rx = get_llrs(&bundle.frames[idx]);
            idx = (idx + 1) % FRAME_COUNT;
            dematch_into(plan.rate_plan(), black_box(rx), &mut mother).unwrap();
            let outcome = scl
                .decode_crc_into(&mother, plan.crc_plan(), &mut ws, &mut u_hat)
                .unwrap();
            extract_info_bits_into(plan.code(), &u_hat, &mut cand_k, &mut enc_ws).unwrap();
            plan.crc_plan()
                .extract_payload_into(&cand_k, &mut out_payload, &mut crc_ws);
            black_box(outcome);
            black_box(&out_payload);
        });
    });
}

fn bench_static_encode(c: &mut Criterion) {
    for (n, k) in [(256usize, 128usize), (1024usize, 512usize)] {
        let bundle = make_static_bundle(n, k);
        let mut group = c.benchmark_group(format!("static_encode/n{n}_k{k}"));
        group.throughput(Throughput::Elements(n as u64));

        let enc = Encoder::new(&bundle.code);
        let mut enc_ws = enc.workspace().unwrap();
        let mut cw = vec![0u8; n];
        let mut idx = 0usize;
        group.bench_function("polar_nonsys", |b| {
            b.iter(|| {
                let msg = &bundle.frames[idx].msg_sorted;
                idx = (idx + 1) % FRAME_COUNT;
                enc.encode_bits_into(black_box(msg), &mut cw, &mut enc_ws)
                    .unwrap();
                black_box(&cw);
            });
        });

        let sys = SystematicEncoder::new(&bundle.code).unwrap();
        let mut sys_ws = sys.workspace().unwrap();
        idx = 0;
        group.bench_function("polar_sys", |b| {
            b.iter(|| {
                let sys_bits = &bundle.frames[idx].sys_bits;
                idx = (idx + 1) % FRAME_COUNT;
                sys.encode_bits_into(black_box(sys_bits), &mut cw, &mut sys_ws)
                    .unwrap();
                black_box(&cw);
            });
        });

        let syn_enc = PolarEncoder::new(n, k).unwrap();
        idx = 0;
        group.bench_function("syndrome", |b| {
            b.iter(|| {
                let msg = &bundle.frames[idx].msg_syn;
                idx = (idx + 1) % FRAME_COUNT;
                syn_enc.encode(black_box(msg), black_box(&mut cw)).unwrap();
                black_box(&cw);
            });
        });

        let mut pc_enc = EncoderPolar::new(k, n, &bundle.geom.is_frozen);
        pc_enc.set_sys(true);
        idx = 0;
        group.bench_function("polar_codec_sys", |b| {
            b.iter(|| {
                let sys_bits = &bundle.frames[idx].sys_bits;
                idx = (idx + 1) % FRAME_COUNT;
                pc_enc.encode(black_box(sys_bits), black_box(&mut cw));
                black_box(&cw);
            });
        });

        group.finish();
    }
}

fn bench_static_sc(c: &mut Criterion) {
    for (n, k) in [(256usize, 128usize), (1024usize, 512usize)] {
        let bundle = make_static_bundle(n, k);
        let mut group = c.benchmark_group(format!("static_sc/n{n}_k{k}"));
        group.throughput(Throughput::Elements(n as u64));

        bench_polar_sc_case(&mut group, "polar_fast_i8", &bundle, |f| &f.i8_llrs);
        bench_polar_sc_case(&mut group, "polar_fast_f32", &bundle, |f| &f.f32_llrs);

        let dec_syn = PolarDecoder::new(n, k, 1, None).unwrap();
        let mut out_syn = vec![0u8; k];
        let mut idx = 0usize;
        group.bench_function("syndrome_f32", |b| {
            b.iter(|| {
                let ch = &bundle.frames[idx].f32_llrs;
                idx = (idx + 1) % FRAME_COUNT;
                dec_syn
                    .decode_sc(black_box(ch), black_box(&mut out_syn))
                    .unwrap();
                black_box(&out_syn);
            });
        });

        let mut dec_aff3ct = aff3ct::Aff3ctSc::new(k, n, &bundle.geom.is_frozen);
        let mut out_aff3ct = vec![0u8; n];
        idx = 0;
        group.bench_function("aff3ct_sc_fast_sys", |b| {
            b.iter(|| {
                let ch = &bundle.frames[idx].f32_llrs;
                idx = (idx + 1) % FRAME_COUNT;
                dec_aff3ct.decode_cw(black_box(ch), black_box(&mut out_aff3ct));
            });
        });

        group.finish();
    }
}

fn bench_static_scl(c: &mut Criterion) {
    for (n, k) in [(256usize, 128usize), (1024usize, 512usize)] {
        let bundle = make_static_bundle(n, k);
        for list_size in [4usize, 8usize] {
            let mut group = c.benchmark_group(format!("static_scl_l{list_size}/n{n}_k{k}"));
            group.throughput(Throughput::Elements(n as u64));

            bench_polar_scl_case(&mut group, "polar_fast_i8", &bundle, list_size, |f| &f.i8_llrs);
            bench_polar_scl_case(&mut group, "polar_fast_f32", &bundle, list_size, |f| &f.f32_llrs);

            let dec_syn = PolarDecoder::new(n, k, list_size, None).unwrap();
            let mut out_syn = vec![0u8; k];
            let mut idx = 0usize;
            group.bench_function("syndrome_f32", |b| {
                b.iter(|| {
                    let ch = &bundle.frames[idx].f32_llrs;
                    idx = (idx + 1) % FRAME_COUNT;
                    dec_syn
                        .decode_scl(black_box(ch), black_box(&mut out_syn))
                        .unwrap();
                    black_box(&out_syn);
                });
            });

            let mut dec_pc = DecoderPolar::new(k, n, list_size, &bundle.geom.is_frozen);
            let mut out_pc = vec![0u8; k];
            idx = 0;
            group.bench_function("polar_codec_f32", |b| {
                b.iter(|| {
                    let ch = &bundle.frames[idx].f32_llrs;
                    idx = (idx + 1) % FRAME_COUNT;
                    black_box(dec_pc.decode(black_box(ch), black_box(&mut out_pc)))
                });
            });

            let dec_comnum =
                ComnumPolarCode::with_positions(n, &bundle.geom.sorted_info_positions, &[])
                    .unwrap()
                    .with_list(list_size)
                    .unwrap();
            idx = 0;
            group.bench_function("comnum_fec_f64", |b| {
                b.iter(|| {
                    let ch = &bundle.frames[idx].f64_llrs;
                    idx = (idx + 1) % FRAME_COUNT;
                    black_box(dec_comnum.decode_list(black_box(ch)).unwrap())
                });
            });

            let mut dec_aff3ct =
                aff3ct::Aff3ctScl::new(k, n, list_size, &bundle.geom.is_frozen);
            let mut out_aff3ct = vec![0u8; n];
            idx = 0;
            group.bench_function("aff3ct_scl_fast_sys", |b| {
                b.iter(|| {
                    let ch = &bundle.frames[idx].f32_llrs;
                    idx = (idx + 1) % FRAME_COUNT;
                    dec_aff3ct.decode_cw(black_box(ch), black_box(&mut out_aff3ct));
                });
            });

            group.finish();
        }
    }
}

fn bench_nr_competitors(c: &mut Criterion) {
    let cases = [
        ("downlink_a39_e108", Profile::Downlink, 39usize, 108usize),
        ("uplink_pc_a14_e208", Profile::Uplink, 14usize, 208usize),
        ("uplink_crc11_a30_e200", Profile::Uplink, 30usize, 200usize),
    ];

    for (name, profile, payload_len, tx_len) in cases {
        let bundle = make_nr_bundle(profile, payload_len, tx_len);
        let plan = &bundle.plan;
        let p = plan.parameters();

        let mut enc_group = c.benchmark_group(format!("nr_encode/{name}"));
        enc_group.throughput(Throughput::Elements(tx_len as u64));

        let mut crc_ws = plan.crc_plan().workspace().unwrap();
        let mut enc_ws = plan.encoder().workspace().unwrap();
        let mut scratch_k = vec![0u8; p.coded_len()];
        let mut scratch_cw = vec![0u8; p.mother_len()];
        let mut tx = vec![0u8; tx_len];
        let mut idx = 0usize;
        enc_group.bench_function("polar", |b| {
            b.iter(|| {
                let payload = &bundle.frames[idx].payload;
                idx = (idx + 1) % FRAME_COUNT;
                plan.encode_bits_into(
                    black_box(payload),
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

        idx = 0;
        enc_group.bench_function("comnum_fec", |b| {
            b.iter(|| {
                let payload = &bundle.frames[idx].payload;
                idx = (idx + 1) % FRAME_COUNT;
                black_box(bundle.comnum.encode_block(black_box(payload)).unwrap())
            });
        });
        enc_group.finish();

        let mut dec_group = c.benchmark_group(format!("nr_decode_l8/{name}"));
        dec_group.throughput(Throughput::Elements(tx_len as u64));

        bench_polar_nr_decode(&mut dec_group, "polar_i8", &bundle, |f| &f.i8_llrs);
        bench_polar_nr_decode(&mut dec_group, "polar_f32", &bundle, |f| &f.f32_llrs);

        idx = 0;
        dec_group.bench_function("comnum_fec_f64", |b| {
            b.iter(|| {
                let rx = &bundle.frames[idx].f64_llrs;
                idx = (idx + 1) % FRAME_COUNT;
                black_box(bundle.comnum.decode_block(black_box(rx)).unwrap())
            });
        });
        dec_group.finish();
    }
}

fn configured_criterion() -> Criterion {
    let report = verify_all();
    assert_eq!(report.static_geometries_verified, 2);
    assert_eq!(report.nr_configs_verified, 13);
    eprintln!(
        "polar-compare: verified all; AFF3CT MIPP f32 lanes = {}",
        aff3ct::mipp_lanes_f32()
    );
    Criterion::default()
        .sample_size(20)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_millis(1500))
        .configure_from_args()
}

criterion_group! {
    name = benches;
    config = configured_criterion();
    targets =
        bench_static_encode,
        bench_static_sc,
        bench_static_scl,
        bench_nr_competitors
}
criterion_main!(benches);
