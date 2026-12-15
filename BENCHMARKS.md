# Benchmarks

## How to Read These Results
- Host order: `Golden Cove / Willow Cove` (`-` means not measured).
- Direction: lower `ns/op` is better; higher `Melem/s` and speedup ratios are better.
- Geometry & byte accounting: static polar throughput counts all `N` mother codeword elements (`N` in `{128, 256, 1024}`); rate-matching and 5G NR throughput counts `E` transmitted channel elements (`harq_2round` counts `2 * E` combined channel elements); batch throughput counts `64 * N` elements across 64 frames.
- Marked cells (`*`) have round-to-round spread `(max - min) / median > 5%`; exact spreads appear in [Unstable Cells](#unstable-cells).

## Hosts & Provenance
| Host | Microarchitecture | Native Tier | OS | Rust | Revision |
| --- | --- | --- | --- | --- | --- |
| Intel Core i7-12700K | Golden Cove | V3+GFNI (AVX2, GFNI) | Linux 7.2.6 (CachyOS) | `rustc 1.100.1` | `0.1.0` |
| Intel Core i5-1135G7 | Willow Cove | V4 (AVX-512) | Linux 7.2.7 (Arch Linux) | `rustc 1.100.1` | `0.1.0` |

## Competitor Comparison (Native Best Tier)
Permissive competitors (`MIT` / `Apache-2.0`) measured in-process in `benches/compare` with bit-exact agreement verified via `verify_all()` before timing:
- `syndrome` `0.6.1` (`f32`), `polar_codec` `0.2.4` (`f32`), `comnum-fec` `0.3.1` (`f64`).

### Static Polar Encode & SC Decode
| Operation | Shape | `polar` (`ns/op`) | `polar` (`Melem/s`) | `syndrome` (`ns/op`) | `polar_codec` (`ns/op`) |
| --- | --- | ---: | ---: | ---: | ---: |
| Encode (non-systematic) | N=256, K=128 | 184 / 383 | 1390 / 669 | 929 / 1830 | - |
| Encode (systematic) | N=256, K=128 | 1730 / 2900* | 148 / 88.2* | - | 1620 / 3380 |
| SC decode (`Fast`, `i8`) | N=256, K=128 | 941 / 2110 | 272 / 121 | - | - |
| SC decode (`Fast`, `f32`) | N=256, K=128 | 840 / 1710 | 305 / 150 | 2850 / 5070* | - |
| Encode (non-systematic) | N=1024, K=512 | 707 / 1410* | 1450 / 727* | 3650 / 7360 | - |
| Encode (systematic) | N=1024, K=512 | 7270 / 12400 | 141 / 82.4 | - | 6610 / 13500 |
| SC decode (`Fast`, `i8`) | N=1024, K=512 | 3630 / 7160 | 282 / 143 | - | - |
| SC decode (`Fast`, `f32`) | N=1024, K=512 | 2960 / 6040 | 346 / 170 | 11400 / 21200 | - |

### Static SCL Decode (`Fast` Traversal)
| Shape | `polar` `i8` (`ns/op`) | `polar` `f32` (`ns/op`) | `polar_codec` `f32` (`ns/op`) | `comnum-fec` `f64` (`ns/op`) | `syndrome` `f32` (`ns/op`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| N=256, K=128, L=4 | 6930 / 13900 | 6450 / 13600 | 8270 / 17400 | 42400 / 82800 | 85900 / 155000 |
| N=1024, K=512, L=4 | 24200 / 48200 | 19800 / 41000 | 37500 / 72100 | 193000 / 361000 | 358000 / 643000 |
| N=256, K=128, L=8 | 12600 / 24700 | 11900 / 24700 | 20000 / 37800 | 94500 / 178000 | 189000 / 343000 |
| N=1024, K=512, L=8 | 70000 / 122000 | 58900 / 101000 | 94000 / 167000 | 387000 / 739000 | 787000 / 1430000 |

### 5G NR TS 38.212 End-to-End Pipelines (`L = 8` Decode)
| Operation | Configuration | `polar` `i8` (`ns/op`) | `polar` `f32` (`ns/op`) | `comnum-fec` (`ns/op`) |
| --- | --- | ---: | ---: | ---: |
| Encode | Downlink DCI (`A=39, E=108`) | - | 246 / 453* | 647 / 1220 |
| Decode + dematch + CRC | Downlink DCI (`A=39, E=108`) | 22800 / 44300 | 23100 / 44600 | 40900 / 78700 |
| Encode | Uplink PC-Polar (`A=14, E=208`) | - | 461 / 830 | 3510 / 6110 |
| Decode + dematch + CRC | Uplink PC-Polar (`A=14, E=208`) | 6270 / 12000 | 6640 / 12800 | 30800 / 60200 |
| Encode | Uplink CA-Polar (`A=30, E=200`) | - | 325 / 598* | 988 / 1940 |
| Decode + dematch + CRC | Uplink CA-Polar (`A=30, E=200`) | 7610 / 14400 | 7700 / 15200 | 53700 / 104000 |

## Crate-Specific Self-Baselines (Native SIMD vs `SIMD_BACKEND=scalar`)
No direct permissive competitor found for precoded `PAC` decoding, causal `PC-Polar`, standalone `CA-SCL` on custom frozen sets, natural-order sub-block rate dematching, or 2-round `HARQ` combining; each decode and rate cell compares native runtime dispatch (`V3+GFNI` / `V4`) against `SIMD_BACKEND=scalar` (`benches/codec.rs`).

| Operation | Shape / Config | Native (`ns/op`) | Scalar (`ns/op`) | Speedup (`x`) | Native (`Melem/s`) |
| --- | --- | ---: | ---: | ---: | ---: |
| Non-systematic encode | N=256, K=128 | 211 / 362* | - | - | 1210 / 708* |
| Systematic encode | N=256, K=128 | 1730 / 2930 | - | - | 148 / 87.3 |
| Non-systematic encode | N=1024, K=512 | 872 / 1320* | - | - | 1170 / 775* |
| Systematic encode | N=1024, K=512 | 7270 / 12300 | - | - | 141 / 83.4 |
| SC decode (`MinSum, i8, Fast`) | N=256, K=128 | 903 / 2030 | 970 / 1930 | 1.07 / 0.950 | 284 / 126 |
| SC decode (`MinSum, f32, Fast`) | N=256, K=128 | 800 / 1660 | 891 / 1700 | 1.11 / 1.03 | 320 / 154 |
| SC decode (`Exact, f32, Fast`) | N=256, K=128 | 32200 / 63900 | 32200 / 63800 | 1.00 / 0.998 | 7.96 / 4.00 |
| SC decode (`MinSum, i8, Fast`) | N=1024, K=512 | 3650 / 6750 | 3790 / 7600 | 1.04 / 1.13 | 280 / 152 |
| SC decode (`MinSum, f32, Fast`) | N=1024, K=512 | 2810 / 5800 | 3580 / 6940 | 1.28 / 1.20 | 365 / 177 |
| SC decode (`Exact, f32, Fast`) | N=1024, K=512 | 172000 / 332000 | 172000 / 331000 | 0.999 / 0.998 | 5.96 / 3.09 |
| Static SCL (`L=4, i8, Fast`) | N=256, K=128 | 10100 / 19800 | 10100 / 19800 | 1.00 / 0.999 | 25.4 / 12.9 |
| Static SCL (`L=4, f32, Fast`) | N=256, K=128 | 6570 / 14000 | 6910 / 13800 | 1.05 / 0.986 | 39.0 / 18.3 |
| Static SCL (`L=8, i8, Fast`) | N=256, K=128 | 20100 / 38600 | 20300 / 38800 | 1.01 / 1.01 | 12.7 / 6.64 |
| Static SCL (`L=8, f32, Fast`) | N=256, K=128 | 12500 / 25800 | 13600 / 25500 | 1.09 / 0.989 | 20.5 / 9.91 |
| CA-SCL (`CRC-16-CCITT, L=8, i8`) | N=256, K=128 | 11600 / 22700 | 12000 / 23200 | 1.04 / 1.02 | 22.1 / 11.3 |
| CA-SCL (`CRC-16-CCITT, L=8, f32`) | N=256, K=128 | 11800 / 24500 | 12700 / 24200 | 1.08 / 0.986 | 21.8 / 10.4 |
| PC-Polar (`3x cyclic-5, L=8, i8`) | N=256, K=128 | 14700 / 28800 | 15200 / 29500 | 1.03 / 1.02 | 17.4 / 8.88 |
| PC-Polar (`3x cyclic-5, L=8, f32`) | N=256, K=128 | 15000 / 30700 | 15800 / 30400 | 1.05 / 0.990 | 17.0 / 8.34 |
| PAC (`(133)_8, L=8, i8`) | N=128, K=64 | 26600 / 54300 | 26700 / 54400 | 1.00 / 1.00 | 4.82 / 2.36 |
| PAC (`(133)_8, L=8, f32`) | N=128, K=64 | 21800 / 45800 | 21900 / 44700 | 1.01 / 0.977 | 5.87 / 2.80 |
| NR DCI encode | A=39, E=108 | 251 / 475 | - | - | 430 / 228 |
| NR DCI decode (`L=8, i8`) | A=39, E=108 | 22300 / 44900 | 22600 / 44900 | 1.01 / 1.00 | 4.83 / 2.41 |
| NR DCI decode (`L=8, f32`) | A=39, E=108 | 22300 / 44600 | 22500 / 45000 | 1.01 / 1.01 | 4.84 / 2.42 |
| NR Uplink PC encode | A=14, E=208 | 468 / 823* | - | - | 444 / 253* |
| NR Uplink PC decode (`L=8, i8`) | A=14, E=208 | 6590 / 12100 | 6890 / 12500 | 1.05 / 1.03 | 31.6 / 17.2 |
| NR Uplink PC decode (`L=8, f32`) | A=14, E=208 | 6550 / 12800 | 6790 / 12700 | 1.04 / 0.994 | 31.8 / 16.2 |
| NR Uplink CRC-11 encode | A=48, E=256 | 342 / 662* | - | - | 749 / 386* |
| NR Uplink CRC-11 decode (`L=8, i8`) | A=48, E=256 | 10600 / 19900 | 10900 / 20400 | 1.03 / 1.02 | 24.2 / 12.9 |
| NR Uplink CRC-11 decode (`L=8, f32`) | A=48, E=256 | 10400 / 20800 | 11100 / 20700 | 1.06 / 0.993 | 24.6 / 12.3 |
| NR Uplink CRC-11 encode | A=359, E=1088 | 1640 / 2670 | - | - | 663 / 408 |
| NR Uplink CRC-11 decode (`L=8, i8`) | A=359, E=1088 | 50800 / 95200 | 54300 / 101000 | 1.07 / 1.06 | 21.4 / 11.4 |
| NR Uplink CRC-11 decode (`L=8, f32`) | A=359, E=1088 | 39000 / 77700 | 44900 / 82600 | 1.15 / 1.06 | 27.9 / 14.0 |
| Rate dematch (`i8`) | N=512, E=256 | 1640 / 2680 | 1640 / 2680 | 1.00 / 1.00 | 156 / 95.5 |
| Rate dematch (`f32`) | N=512, E=256 | 1750 / 2760 | 1750 / 2760 | 0.998 / 1.00 | 146 / 92.6 |
| HARQ 2-round combine (`i8`) | N=512, E=256 | 4130 / 7780* | 4130 / 7450 | 1.00 / 0.958 | 124 / 65.8* |
| HARQ 2-round combine (`f32`) | N=512, E=256 | 4620 / 8170 | 4620 / 8160 | 1.00 / 0.999 | 111 / 62.7 |

## Parallel Batch Scaling (64-Frame Batch)
Measured on `N=256, K=128` (`MinSum, i8, Fast`) under `--no-pin` across all available OS logical CPUs (`20` on Golden Cove; `8` on Willow Cove).

| Decoder | Serial (`ns/op`) | Parallel (`ns/op`) | Speedup (`x`) | Parallel (`Melem/s`) |
| --- | ---: | ---: | ---: | ---: |
| `decode_sc_batch[_par]_into` | 65800 / 115000 | 22600 / 46500 | 2.92 / 2.48 | 726 / 353 |
| `decode_scl_batch[_par]_into` (`L=4`) | 672000 / 947000 | 135000 / 359000 | 4.99 / 2.63 | 122 / 45.6 |

## Unstable Cells
Cells with round-to-round spread `(max - min) / median > 5.0%` across the 3 rounds:

| Suite | Benchmark | Host | Spread (`%`) | Round Medians (`ns/op`) |
| --- | --- | --- | ---: | --- |
| `compare` | `static_encode/n256_k128/polar_sys` | Golden Cove | 5.24 | 1650, 1730, 1740 |
| `compare` | `static_encode/n1024_k512/polar_nonsys` | Golden Cove | 15.1 | 811, 704, 707 |
| `compare` | `static_sc/n256_k128/syndrome_f32` | Golden Cove | 12.0 | 2850, 2740, 3080 |
| `compare` | `nr_encode/downlink_a39_e108/polar` | Golden Cove | 42.8 | 246, 335, 230 |
| `compare` | `nr_encode/uplink_crc11_a30_e200/polar` | Willow Cove | 8.81 | 650, 598, 597 |
| `codec` | `encode/n256_k128/nonsystematic` | Golden Cove | 28.5 | 270, 209, 211 |
| `codec` | `encode/n1024_k512/nonsystematic` | Golden Cove | 11.0 | 948, 872, 852 |
| `codec` | `nr/uplink_pc_a14_e208/encode` | Golden Cove | 11.0 | 468, 451, 502 |
| `codec` | `nr/uplink_crc11_a48_e256/encode` | Golden Cove | 10.2 | 339, 342, 374 |
| `codec` | `nr/uplink_pc_a14_e208/encode` | Willow Cove | 8.07 | 820, 823, 886 |
| `codec` | `rate/n512_e256/harq_2round_i8` | Willow Cove | 5.04 | 7480, 7780, 7880 |

## Caveats & Measurement Details
- Single-threaded suites (`codec`, `scalar`, `compare`) ran pinned to a single isolated CPU core with `RAYON_NUM_THREADS=1` and ASLR disabled (`setarch -R`).
- Parallel batch scaling (`batch64`) ran unpinned across all available logical CPUs with ASLR disabled (`setarch -R`).
- Criterion configuration: `0.50 s` warmup, `1.50 s` measurement window, `20` samples per measurement, aggregated as medians over 3 rounds per host (`bench` profile with `lto = "thin"`, `codegen-units = 1`).
- `polar` `sc_decode` / `scl_decode` delegate tree kernels to `sc-engine = "0.1.0"`; `dematch_into` and `Harq::combine` dispatch widening and LLR combination through `softmetric = "0.1.0"` and `ratematch = "0.1.0"`. On short block lengths, fixed overhead of pruning traversal, path sorting (`L = 4, 8`), and workspace indexing limits whole-frame `SIMD` vs `SIMD_BACKEND=scalar` delta relative to standalone vector kernel microbenchmarks.
- Sub-microsecond non-systematic and NR encode calls show higher relative round-to-round spread due to short per-iteration duration.
- `benches/compare` ran `verify_all()` before timing on each round, confirming bit-identical encoding and decoded outputs across all tested static and 5G NR configurations.
