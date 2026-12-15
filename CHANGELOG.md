# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - Unreleased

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
