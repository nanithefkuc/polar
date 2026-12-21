# Benchmarks

## How to Read These Results
- Host order: `Golden Cove / Willow Cove` (`-` means not measured).
- Direction: lower `ns/op` is better; higher `Melem/s` and speedup ratios are better.
- Geometry & byte accounting: static polar throughput counts all `N` mother codeword elements (`N` in `{128, 256, 1024}`); rate-matching and 5G NR throughput counts `E` transmitted channel elements (`harq_2round` counts `2 * E` combined channel elements); batch throughput counts `64 * N` elements across 64 frames.
- Marked cells (`*`) have round-to-round spread `(max - min) / median > 5%`; exact spreads appear in [Unstable Cells](#unstable-cells).

## Hosts & Provenance
| Host | Microarchitecture | Native Tier | Online CPUs | OS | Rust | Revision |
| --- | --- | --- | --- | --- | --- | --- |
| Intel Core i7-12700K | Golden Cove | V3+GFNI (AVX2, GFNI) | 19 (`20` logical, 1 SMT sibling offline) | Linux 7.2.6 (CachyOS) | `rustc 1.100.1` | `0.1.0` (Wave 4) |
| Intel Core i5-1135G7 | Willow Cove | V4 (AVX-512) | 4 (`8` logical, SMT offline) | Linux 7.2.7 (Arch Linux) | `rustc 1.100.1` | `0.1.0` (Wave 4) |

## Competitor Comparison (Native Best Tier)
Permissive competitors (`MIT` / `Apache-2.0`) measured in-process in `benches/compare` (excluded from published crate and root CI) with bit-exact agreement verified via `verify_all()` before timing:
- `AFF3CT v4.8.0` (`0b10f5cc8931c4b8deacdeade303a6bc522260bf`, `MIPP` `9582f844b2b111829d3aa52f97ebd1efcec66ac7`, compiled `-O3 -march=native`: `MIPP f32 lanes = 8` on Golden Cove, `16` on Willow Cove).
- `syndrome` `0.6.1` (`f32`), `polar_codec` `0.2.4` (`f32`), `comnum-fec` `0.3.1` (`f64`).

### Static Polar Encode & SC Decode
| Operation | Shape | `polar` (`ns/op`) | `polar` (`Melem/s`) | `AFF3CT` `f32` (`ns/op`) | `syndrome` (`ns/op`) | `polar_codec` (`ns/op`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Encode (non-systematic) | N=256, K=128 | 183 / 384 | 1400 / 666 | - | 939 / 1840 | - |
| Encode (systematic) | N=256, K=128 | 294 / 524 | 870 / 488 | - | - | 1640 / 3380 |
| SC decode (`Fast`, `i8`) | N=256, K=128 | 604 / 1250 | 424 / 205 | - | - | - |
| SC decode (`Fast`, `f32`) | N=256, K=128 | 742* / 1610 | 345* / 159 | 489 / 892 | 2780* / 5060 | - |
| Encode (non-systematic) | N=1024, K=512 | 717 / 1590 | 1430 / 646 | - | 3660 / 7390 | - |
| Encode (systematic) | N=1024, K=512 | 1190 / 2260 | 860 / 453 | - | - | 6490 / 13500 |
| SC decode (`Fast`, `i8`) | N=1024, K=512 | 2710 / 5450 | 378 / 188 | - | - | - |
| SC decode (`Fast`, `f32`) | N=1024, K=512 | 2550 / 5390 | 401 / 190 | 1870 / 3510 | 11500 / 20800 | - |

### Static SCL Decode (`Fast` Traversal)
| Shape | `polar` `i8` (`ns/op`) | `polar` `f32` (`ns/op`) | `AFF3CT` `f32` (`ns/op`) | `polar_codec` `f32` (`ns/op`) | `comnum-fec` `f64` (`ns/op`) | `syndrome` `f32` (`ns/op`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| N=256, K=128, L=4 | 6080 / 12400 | 6530 / 13200 | 5740 / 9670 | 8210 / 18500* | 43500 / 82200 | 85700 / 156000 |
| N=1024, K=512, L=4 | 19300 / 40000 | 20200 / 40900 | 19300 / 32800 | 37600 / 74800* | 195000 / 360000 | 358000 / 655000 |
| N=256, K=128, L=8 | 12900 / 27000 | 12300 / 24600 | 11700 / 18100 | 19800 / 38400* | 96300 / 177000 | 189000 / 347000 |
| N=1024, K=512, L=8 | 56400 / 99400 | 61000 / 103000 | 45200 / 70600 | 93500 / 164000 | 393000 / 737000 | 789000 / 1460000 |

### 5G NR TS 38.212 End-to-End Pipelines (`L = 8` Decode)
| Operation | Configuration | `polar` `i8` (`ns/op`) | `polar` `f32` (`ns/op`) | `comnum-fec` (`ns/op`) |
| --- | --- | ---: | ---: | ---: |
| Encode | Downlink DCI (`A=39, E=108`) | - | 181* / 394 | 861 / 1190 |
| Decode + dematch + CRC | Downlink DCI (`A=39, E=108`) | 23100 / 45300 | 23600 / 45900 | 41500 / 80000 |
| Encode | Uplink PC-Polar (`A=14, E=208`) | - | 435 / 815* | 3790 / 6110 |
| Decode + dematch + CRC | Uplink PC-Polar (`A=14, E=208`) | 5300 / 10300 | 5860 / 11300 | 30800 / 60700 |
| Encode | Uplink CA-Polar (`A=30, E=200`) | - | 323 / 555 | 1230 / 1940 |
| Decode + dematch + CRC | Uplink CA-Polar (`A=30, E=200`) | 6640 / 12900 | 6940 / 13600 | 53500 / 106000 |

## Wave 4 Paired Interleaved Before/After (`benches/codec.rs`)
Interleaved 3-round medians (`r1: base -> opt`, `r2: opt -> base`, `r3: base -> opt`) inside a single locked session per host (`setarch -R`, `RAYON_NUM_THREADS=1`). Baseline uses `sc-engine` / `softmetric` / `ratematch` `0.1.0`, `linear-code` `0.2.0`, `fgf` `4.5.0`; candidate uses `sc-engine` / `softmetric` / `ratematch` `0.1.1`, `linear-code` `0.2.1`, `fgf` `4.5.1` plus `polar#2` and `polar#3`.

| Operation | Shape / Config | Base (`ns/op`) | Opt (`ns/op`) | Gain (`base/opt`) |
| --- | --- | ---: | ---: | ---: |
| Non-systematic encode | N=256, K=128 | 206 / 374 | 212 / 372 | 0.97x / 1.00x |
| Systematic encode | N=256, K=128 | 1730 / 2920 | 293 / 542 | 5.91x / 5.38x |
| Non-systematic encode | N=1024, K=512 | 854* / 1400 | 801 / 1670* | 1.07x / 0.84x |
| Systematic encode | N=1024, K=512 | 7330 / 12300 | 1150 / 2200* | 6.39x / 5.58x |
| SC decode (`MinSum, i8, Fast`) | N=256, K=128 | 904 / 2040 | 558 / 1180 | 1.62x / 1.72x |
| SC decode (`MinSum, f32, Fast`) | N=256, K=128 | 856* / 1660 | 708 / 1540 | 1.21x / 1.08x |
| SC decode (`Exact, f32, Fast`) | N=256, K=128 | 32100 / 64200 | 19400 / 34600 | 1.66x / 1.86x |
| SC decode (`MinSum, i8, Fast`) | N=1024, K=512 | 3660 / 6790 | 2360 / 4910 | 1.55x / 1.38x |
| SC decode (`MinSum, f32, Fast`) | N=1024, K=512 | 2810 / 5820 | 2440 / 5110 | 1.15x / 1.14x |
| SC decode (`Exact, f32, Fast`) | N=1024, K=512 | 171000 / 333000 | 79000 / 136000 | 2.17x / 2.46x |
| Static SCL (`L=4, i8, Fast`) | N=256, K=128 | 10100 / 19900 | 6370 / 13100 | 1.58x / 1.51x |
| Static SCL (`L=4, f32, Fast`) | N=256, K=128 | 6550 / 13900 | 6570 / 13500 | 1.00x / 1.03x |
| Static SCL (`L=8, i8, Fast`) | N=256, K=128 | 20200 / 38600 | 12400 / 24300 | 1.63x / 1.59x |
| Static SCL (`L=8, f32, Fast`) | N=256, K=128 | 12500 / 25700 | 12600 / 25200 | 0.99x / 1.02x |
| CA-SCL (`CRC-16-CCITT, L=8, i8`) | N=256, K=128 | 11700 / 22800 | 11100 / 22000 | 1.05x / 1.04x |
| CA-SCL (`CRC-16-CCITT, L=8, f32`) | N=256, K=128 | 11700 / 24500 | 12000 / 23900 | 0.98x / 1.03x |
| PC-Polar (`3x cyclic-5, L=8, i8`) | N=256, K=128 | 14700 / 28800 | 14300 / 28200 | 1.03x / 1.02x |
| PC-Polar (`3x cyclic-5, L=8, f32`) | N=256, K=128 | 15000 / 30800 | 15200 / 30400 | 0.98x / 1.01x |
| PAC (`(133)_8, L=8, i8`) | N=128, K=64 | 26600 / 54500 | 21500 / 44900 | 1.24x / 1.22x |
| PAC (`(133)_8, L=8, f32`) | N=128, K=64 | 21800 / 45800 | 22300 / 46000 | 0.98x / 0.99x |
| NR DCI encode | A=39, E=108 | 263 / 479 | 194* / 402 | 1.36x / 1.19x |
| NR DCI decode (`L=8, i8`) | A=39, E=108 | 22300 / 44900 | 22700 / 44300 | 0.98x / 1.01x |
| NR DCI decode (`L=8, f32`) | A=39, E=108 | 22300 / 44500 | 23000 / 45300 | 0.97x / 0.98x |
| NR Uplink PC encode | A=14, E=208 | 502 / 840 | 453 / 900* | 1.11x / 0.93x |
| NR Uplink PC decode (`L=8, i8`) | A=14, E=208 | 6580 / 12100 | 5300 / 10400 | 1.24x / 1.17x |
| NR Uplink PC decode (`L=8, f32`) | A=14, E=208 | 6560 / 12800 | 5760 / 11100 | 1.14x / 1.15x |
| NR Uplink CRC-11 encode | A=48, E=256 | 363 / 677 | 325 / 588 | 1.12x / 1.15x |
| NR Uplink CRC-11 decode (`L=8, i8`) | A=48, E=256 | 10500 / 19900 | 8940 / 17300 | 1.18x / 1.15x |
| NR Uplink CRC-11 decode (`L=8, f32`) | A=48, E=256 | 10400 / 20900 | 9620 / 19100 | 1.08x / 1.10x |
| NR Uplink CRC-11 encode | A=359, E=1088 | 1690 / 2710 | 1290* / 2520 | 1.32x / 1.08x |
| NR Uplink CRC-11 decode (`L=8, i8`) | A=359, E=1088 | 50800 / 95500 | 37100 / 73000 | 1.37x / 1.31x |
| NR Uplink CRC-11 decode (`L=8, f32`) | A=359, E=1088 | 39100 / 78000 | 38600 / 75700 | 1.01x / 1.03x |
| Rate dematch (`i8`) | N=512, E=256 | 1640 / 2690 | 207 / 352* | 7.91x / 7.65x |
| Rate dematch (`f32`) | N=512, E=256 | 1750 / 2760 | 209 / 330 | 8.36x / 8.36x |
| HARQ 2-round combine (`i8`) | N=512, E=256 | 4130 / 7620 | 3790 / 7310 | 1.09x / 1.04x |
| HARQ 2-round combine (`f32`) | N=512, E=256 | 4620 / 8150 | 4190 / 7870 | 1.10x / 1.04x |

## Crate-Specific Self-Baselines (Native SIMD vs `SIMD_BACKEND=scalar`)
No direct permissive competitor found for precoded `PAC` decoding, causal `PC-Polar`, standalone `CA-SCL` on custom frozen sets, natural-order sub-block rate dematching, or 2-round `HARQ` combining; each decode and rate cell compares native runtime dispatch (`V3+GFNI` / `V4`) against `SIMD_BACKEND=scalar` (`benches/codec.rs`).

| Operation | Shape / Config | Native (`ns/op`) | Scalar (`ns/op`) | Speedup (`x`) | Native (`Melem/s`) |
| --- | --- | ---: | ---: | ---: | ---: |
| Non-systematic encode | N=256, K=128 | 212 / 372 | - | - | 1210 / 688 |
| Systematic encode | N=256, K=128 | 293 / 542 | - | - | 873 / 472 |
| Non-systematic encode | N=1024, K=512 | 801 / 1670* | - | - | 1280 / 612* |
| Systematic encode | N=1024, K=512 | 1150 / 2200* | - | - | 893 / 466* |
| SC decode (`MinSum, i8, Fast`) | N=256, K=128 | 558 / 1180 | 545 / 1110 | 0.98 / 0.94 | 459 / 217 |
| SC decode (`MinSum, f32, Fast`) | N=256, K=128 | 708 / 1540 | 814 / 1470 | 1.15 / 0.96 | 362 / 167 |
| SC decode (`Exact, f32, Fast`) | N=256, K=128 | 19400 / 34600 | 32000 / 63500 | 1.65 / 1.83 | 13.2 / 7.39 |
| SC decode (`MinSum, i8, Fast`) | N=1024, K=512 | 2360 / 4910 | 2700 / 5240 | 1.15 / 1.07 | 434 / 208 |
| SC decode (`MinSum, f32, Fast`) | N=1024, K=512 | 2440 / 5110 | 3150 / 5750 | 1.29 / 1.13 | 420 / 200 |
| SC decode (`Exact, f32, Fast`) | N=1024, K=512 | 79000 / 136000 | 174000 / 318000 | 2.20 / 2.35 | 13.0 / 7.55 |
| Static SCL (`L=4, i8, Fast`) | N=256, K=128 | 6370 / 13100 | 6310 / 12900 | 0.99 / 0.99 | 40.2 / 19.5 |
| Static SCL (`L=4, f32, Fast`) | N=256, K=128 | 6570 / 13500 | 6770 / 13600 | 1.03 / 1.01 | 39.0 / 19.0 |
| Static SCL (`L=8, i8, Fast`) | N=256, K=128 | 12400 / 24300 | 12300 / 23900 | 1.00 / 0.98 | 20.7 / 10.6 |
| Static SCL (`L=8, f32, Fast`) | N=256, K=128 | 12600 / 25200 | 13700 / 25400 | 1.09 / 1.01 | 20.3 / 10.1 |
| CA-SCL (`CRC-16-CCITT, L=8, i8`) | N=256, K=128 | 11100 / 22000 | 11000 / 21500 | 0.99 / 0.98 | 23.1 / 11.6 |
| CA-SCL (`CRC-16-CCITT, L=8, f32`) | N=256, K=128 | 12000 / 23900 | 12700 / 24000 | 1.06 / 1.00 | 21.4 / 10.7 |
| PC-Polar (`3x cyclic-5, L=8, i8`) | N=256, K=128 | 14300 / 28200 | 14200 / 27700 | 0.99 / 0.98 | 17.9 / 9.07 |
| PC-Polar (`3x cyclic-5, L=8, f32`) | N=256, K=128 | 15200 / 30400 | 16000 / 30500 | 1.05 / 1.00 | 16.8 / 8.43 |
| PAC (`(133)_8, L=8, i8`) | N=128, K=64 | 21500 / 44900 | 21500 / 44400 | 1.00 / 0.99 | 5.95 / 2.85 |
| PAC (`(133)_8, L=8, f32`) | N=128, K=64 | 22300 / 46000 | 22600 / 45500 | 1.01 / 0.99 | 5.73 / 2.78 |
| NR DCI encode | A=39, E=108 | 194* / 402 | - | - | 557* / 269 |
| NR DCI decode (`L=8, i8`) | A=39, E=108 | 22700 / 44300 | 23000 / 44000 | 1.01 / 0.99 | 4.75 / 2.44 |
| NR DCI decode (`L=8, f32`) | A=39, E=108 | 23000 / 45300 | 22700 / 44300 | 0.99 / 0.98 | 4.70 / 2.39 |
| NR Uplink PC encode | A=14, E=208 | 453 / 900* | - | - | 459 / 231* |
| NR Uplink PC decode (`L=8, i8`) | A=14, E=208 | 5300 / 10400 | 5380 / 10300 | 1.01 / 1.00 | 39.3 / 20.1 |
| NR Uplink PC decode (`L=8, f32`) | A=14, E=208 | 5760 / 11100 | 5690 / 10900 | 0.99 / 0.98 | 36.1 / 18.7 |
| NR Uplink CRC-11 encode | A=48, E=256 | 325 / 588 | - | - | 789 / 435 |
| NR Uplink CRC-11 decode (`L=8, i8`) | A=48, E=256 | 8940 / 17300 | 8920 / 17000 | 1.00 / 0.99 | 28.6 / 14.8 |
| NR Uplink CRC-11 decode (`L=8, f32`) | A=48, E=256 | 9620 / 19100 | 10200 / 19000 | 1.07 / 1.00 | 26.6 / 13.4 |
| NR Uplink CRC-11 encode | A=359, E=1088 | 1290* / 2520 | - | - | 845* / 432 |
| NR Uplink CRC-11 decode (`L=8, i8`) | A=359, E=1088 | 37100 / 73000 | 39700 / 76100 | 1.07 / 1.04 | 29.3 / 14.9 |
| NR Uplink CRC-11 decode (`L=8, f32`) | A=359, E=1088 | 38600 / 75700 | 44200 / 81300 | 1.14 / 1.07 | 28.2 / 14.4 |
| Rate dematch (`i8`) | N=512, E=256 | 207 / 352* | 207 / 347 | 1.00 / 0.99 | 1230 / 728* |
| Rate dematch (`f32`) | N=512, E=256 | 209 / 330 | 209 / 332 | 1.00 / 1.00 | 1220 / 775 |
| HARQ 2-round combine (`i8`) | N=512, E=256 | 3790 / 7310 | 3800 / 7320 | 1.00 / 1.00 | 135 / 70.0 |
| HARQ 2-round combine (`f32`) | N=512, E=256 | 4190 / 7870 | 4200 / 7860 | 1.00 / 1.00 | 122 / 65.1 |

## Parallel Batch Scaling (64-Frame Batch, Paired Interleaved)
Measured on `N=256, K=128` (`MinSum, i8, Fast`) unpinned across all online OS logical CPUs (`19` on Golden Cove; `4` on Willow Cove) with ASLR disabled (`setarch -R`).

| Decoder | Base Serial (`ns/op`) | Opt Serial (`ns/op`) | Base Parallel (`ns/op`) | Opt Parallel (`ns/op`) | Opt Par/Ser (`x`) | Base/Opt Par (`x`) | Opt Parallel (`Melem/s`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `decode_sc_batch[_par]_into` | 65900 / 112000 | 40100 / 63600 | 22400 / 47000 | 16800 / 29300 | 2.38 / 2.17 | 1.33 / 1.60 | 973 / 559 |
| `decode_scl_batch[_par]_into` (`L=4`) | 668000 / 940000 | 581000 / 855000 | 134000 / 375000 | 119000 / 329000 | 4.88 / 2.60 | 1.12 / 1.14 | 137 / 49.8 |

On Golden Cove (`19` online CPUs), capping `rayon::join` concurrency below the surrounding pool's thread count caused idle threads to wake and steal across barriers (`29500 ns` SC / `136000 ns` SCL when capped to `6`/`10` inside a 19-thread pool, vs `12200 ns` SC / `102000 ns` SCL when the pool itself is sized to `6`/`10` threads via `RAYON_NUM_THREADS`). Using all `avail` pool workers once above the serial cost threshold avoids that barrier penalty inside arbitrary caller pools while eliminating Rayon overhead on tiny batches.

## Unstable Cells
Cells with round-to-round spread `(max - min) / median > 5.0%` across the 3 rounds:

| Suite | Benchmark | Host | Spread (`%`) | Round Medians (`ns/op`) |
| --- | --- | --- | ---: | --- |
| `codec-opt` | `nr/dci_a39_e108/encode` | Golden Cove | 11.59 | 215.7, 193.2, 194.0 |
| `codec-opt` | `nr/uplink_crc11_a359_e1088/encode` | Golden Cove | 6.43 | 1367.6, 1288.1, 1284.8 |
| `codec-base` | `encode/n1024_k512/nonsystematic` | Golden Cove | 10.57 | 886.1, 795.9, 853.6 |
| `codec-base` | `sc_decode/n256_k128/minsum_f32_fast` | Golden Cove | 13.94 | 796.6, 856.1, 915.9 |
| `compare` | `nr_encode/downlink_a39_e108/polar` | Golden Cove | 5.30 | 180.5, 179.4, 189.0 |
| `compare` | `static_sc/n256_k128/polar_fast_f32` | Golden Cove | 9.80 | 813.4, 741.6, 740.8 |
| `compare` | `static_sc/n256_k128/syndrome_f32` | Golden Cove | 6.61 | 2766.6, 2776.5, 2950.1 |
| `codec-opt` | `encode/n1024_k512/nonsystematic` | Willow Cove | 9.30 | 1691.1, 1672.4, 1535.6 |
| `codec-opt` | `encode/n1024_k512/systematic` | Willow Cove | 6.40 | 2209.9, 2199.5, 2069.2 |
| `codec-opt` | `nr/uplink_pc_a14_e208/encode` | Willow Cove | 5.59 | 900.0, 862.2, 912.6 |
| `codec-opt` | `rate/n512_e256/dematch_i8` | Willow Cove | 9.32 | 351.6, 319.2, 352.0 |
| `compare` | `nr_encode/uplink_pc_a14_e208/polar` | Willow Cove | 11.36 | 815.3, 890.6, 798.0 |
| `compare` | `static_scl_l4/n1024_k512/polar_codec_f32` | Willow Cove | 5.20 | 75419.0, 74776.0, 71530.0 |
| `compare` | `static_scl_l4/n256_k128/polar_codec_f32` | Willow Cove | 12.62 | 17410.0, 19739.0, 18456.0 |
| `compare` | `static_scl_l8/n256_k128/polar_codec_f32` | Willow Cove | 27.03 | 38388.0, 38027.0, 48402.0 |

## Caveats & Measurement Details
- Single-threaded suites (`codec`, `scalar`, `compare`) ran pinned to a single isolated CPU core with `RAYON_NUM_THREADS=1` and ASLR disabled (`setarch -R`).
- Parallel batch scaling (`batch64`) ran unpinned across all online logical CPUs with ASLR disabled (`setarch -R`).
- Criterion configuration: `0.50 s` warmup, `1.50 s` measurement window, `20` samples per measurement, aggregated as medians over 3 rounds per host (`bench` profile with `lto = "thin"`, `codegen-units = 1`).
- `polar` `sc_decode` / `scl_decode` delegate tree kernels to `sc-engine = "0.1.1"`; `dematch_into` and `Harq::combine` dispatch widening and LLR combination through `softmetric = "0.1.1"` and `ratematch = "0.1.1"`. On short block lengths, fixed overhead of pruning traversal, path sorting (`L = 4, 8`), and workspace indexing limits whole-frame `SIMD` vs `SIMD_BACKEND=scalar` delta relative to standalone vector kernel microbenchmarks.
- Non-systematic `N=1024, K=512` encode on Willow Cove showed higher spread (`9.30%`) and a modest regression (`1400 -> 1670 ns/op`, `compare` `1590 ns/op`) relative to baseline (`sc-engine 0.1.0`), while Golden Cove improved slightly (`854 -> 801 ns/op`).
- `benches/compare` ran `verify_all()` before timing on each round, confirming bit-identical encoding and decoded outputs across all tested static (including `AFF3CT v4.8.0`) and 5G NR configurations.
