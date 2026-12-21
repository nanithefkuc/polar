# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-12-21

### Added

- Initial `polar` (`polar-codes`) Layer-4 crate for natural-order static and
  causal-affine polar-family codes (`#![no_std]` + `alloc`,
  `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`, MSRV `1.93`, edition
  `2024`).
- `polar::error`: crate-wide `#[non_exhaustive]` `Error` taxonomy forwarding
  `sc-engine` and `ratematch` errors alongside polar geometry, ranking,
  precoding, CRC causality, NR profile, shortening, filler, and HARQ evidence
  conditions.
- `polar::code`: matrix-free `PolarCode` (implementing `linear_code` traits
  `Code`, `Dimension`, `Membership`, `Syndrome`) and `AffineCode`, causal
  `Constraint` plans, reusable `CheckWorkspace`, and strict bit/word helpers.
- `polar::construction`: deterministic `#![no_std]` reliability constructions
  including log-odds BEC Bhattacharyya recursion, polarization weight (PW),
  self-dual quadrature Gaussian approximation (GA), Reed–Muller, RM-polar, and
  explicit mask/set constructors.
- `polar::precode`: compact convolutional PAC precoders with bounded affine
  decoder expansion, 5-bit cyclic PC-Polar constraints, and arbitrary causal
  parity-check subcodes.
- `polar::crc`: non-reflected MSB-first systematic CRC attachment/verification,
  input interleavers, post-list CA-SCL selection, and opt-in causal dynamic
  CRC policy validation.
- `polar::encode`: non-systematic `Encoder`, universal recursive `O(N log N)`
  static `SystematicEncoder`, reusable `EncodeWorkspace`, and coordinate-aware
  `extract_info_bits_into`.
- `polar::decode`: single-path SC (`ScDecoder`) and list SCL (`SclDecoder`)
  decoders supporting plain, CA-SCL, PC-Polar, and PAC modes, `Outcome<R>` /
  `Report`, and transactional serial/prepared parallel batch helpers.
- `polar::rate`: `RatePlan` with Boolean-lattice shortening certification and
  incapable punctured subchannel propagation, zero-alloc single-shot dematching,
  and widened persistent `Harq` combining.
- `polar::nr`: 3GPP TS 38.212 Release-18 uplink/downlink/DCI single-block
  configurations, verified master tables (`Q_1024`, `PI_IL_MAX`, `SUBBLOCK_P`),
  and end-to-end rate-matched pipelines.

### Changed

- Updated runtime dependencies to crates.io SemVer caret floors: `fgf = "4.5.0"`,
  `softmetric = "0.1.1"`, `ratematch = "0.1.1"`, `linear-code = "0.2.1"`, and
  `sc-engine = "0.1.1"` (replacing the git-tagged `sc-engine` dependency).
- Added the Arıkan/Vangala two-transform systematic encoding fast path in
  `SystematicEncoder` for homogeneous (`FrozenZero`) monotone information sets,
  retaining the universal Plotkin recursive solver with pure-subtree pruning for
  non-monotone frozen sets and static affine (`FrozenOne`) constraints.
- Switched CRC evaluation to precomputed left-aligned byte lookup tables
  (`crc24c`/`crc24c_dci`, `crc11`, `crc6`, `crc16_ccitt`, `crc8`, and cached
  tables in `CrcPlan` for custom polynomials).
- Added a single-pass `dematch_into` fast path for injective (`E <= N`, fibre
  length `<= 1`) schedules while preserving shortening-vs-received checks and
  transactional `E > N` contradiction handling.
- Added a `u64` shift-register recurrence in `Pac` for effective degree `< 64`,
  keeping the general slice loop for degree `>= 64`.
- Refined `decode_sc_batch_par_into` / `decode_scl_batch_par_into` worker
  partitioning by `(N, L, batch_len, worker_count)` to avoid spawning Rayon
  work below the serial cost threshold.
- Added excluded MIT `AFF3CT v4.8.0` (`Decoder_polar_SC_fast_sys` /
  `Decoder_polar_SCL_fast_sys`) comparison harness in `benches/compare`.
