# AGENTS.md — `polar` (`polar-codes`)

Crate-local authority for `polar` (Layer 4: natural-order static and
causal-affine binary polar codes covering CA-Polar, PC-Polar, PAC, and 5G NR
single-block profiles).

## Toolchain, Package & Commands

- Registry package: `polar-codes` (`[lib] name = "polar"`).
- MSRV: Rust `1.93`, edition `2024`, `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`.
- Dependencies (`U4`): SemVer caret floors `fgf = "4.5.0"`, `softmetric = "0.1.1"`, `ratematch = "0.1.1"`, `linear-code = "0.2.1"` (`default-features = false`, no `matrix`/`gfm`), `sc-engine = "0.1.1"` (`default-features = false`), optional `rayon = "1.12.0"` (`parallel`). No `rand`, `libm`, `archmage`, `simdispatch`, `gfm`, `reliability-engine`, or upstream `internals`.
- Features:
  - `default = ["std", "simd"]`
  - `std` — forwards `std` across dependencies.
  - `simd` — implies `std`, forwards `simd` across dependencies.
  - `simd512` — implies `simd`, forwards `simd512` across dependencies.
  - `parallel` — implies `std`, enables `dep:rayon` for prepared parallel batch decoding.
- Validation: `just validate` (`lint`, `doc`, `features`, `examples`, `coverage` at `>= 95%` lines across all dispatchable tiers). Individual gates: `cross`, `api`, `package`, `publish-dry`.

## Closed Public Module Set (`A1`, `A2`)

Every stable item has one canonical export path; no duplicate root re-exports:

| Module | Canonical Owned Surface |
| --- | --- |
| `polar::error` | `Error` (`#[non_exhaustive]`) |
| `polar::code` | `PolarCode`, `AffineCode`, `Constraint`, `CheckWorkspace`, sealed `PolarPresentation`, `bits_to_word_into`, `word_to_bits_into` |
| `polar::construction` | `ReliabilityOrder`, `FrozenSet`, `bec_log_odds`, `polarization_weight`, `polarization_weight_with_beta`, `gaussian_approximation`, `reed_muller`, `rm_polar`, `from_information_set`, `from_frozen_mask` |
| `polar::precode` | `Pac`, `ParityChecks`, `DEFAULT_DEPENDENCY_LIMIT` |
| `polar::crc` | `Crc`, `CrcPlan`, `CrcWorkspace`, `InputInterleaver`, `CrcPolicy` |
| `polar::encode` | `Encoder<'c, C = PolarCode>`, `SystematicEncoder<'c, C = PolarCode>`, `EncodeWorkspace`, `extract_info_bits_into` |
| `polar::decode` | `Outcome<R>`, `Report`, `OuterCheckStatus`, `ScDecoder<'c, C = PolarCode>`, `ScWorkspace<L>`, `SclDecoder<'c, C = PolarCode>`, `SclWorkspace<L>`, `BatchScWorkspaces<L>`, `BatchSclWorkspaces<L>`, `decode_sc_batch_into`, `decode_scl_batch_into`, *(parallel)* `decode_sc_batch_par_into`, `decode_scl_batch_par_into` |
| `polar::rate` | `RatePlan`, `Harq<L>`, `MAX_EVIDENCE_OBS`, `transmit_bits_into`, `transmit_word_into`, `dematch_into` |
| `polar::nr` | `Profile`, `RateMode`, `Parameters`, `NrPlan`, `Q_1024`, `PI_IL_MAX`, `SUBBLOCK_P`, `mother_length`, `rate_mode` |

## Error Classification (`A3`)

| Class | Conditions | Mechanism |
| --- | --- | --- |
| `E1` | `L: softmetric::llr::Llr`, `Gf1`, linear vs affine code separation | Trait bounds / compile-time checks |
| `E3` | Wrong word/message/observation/output/syndrome/batch lengths; incompatible workspace geometry/rule/plan; OOB coordinate queries | Contextual `#[track_caller]` panic before mutating caller outputs |
| `E4` | Engine/ratematch errors; geometry overflow; fallible reservation failure; invalid length/dimension/bit/ranking/duplicate/reliability; non-linear constraint in `PolarCode`; invalid precoder/dependency limit; invalid CRC or non-causal dynamic CRC; invalid NR profile or insufficient positions; incompatible shortening, filler mismatch, HARQ incompatibility/capacity/contradiction | `Result<_, error::Error>` |
| Normal | Endpoints `N = 1`, `K = 0`, `K = N`; empty batch; legal repetition/puncturing; CA-SCL CRC miss (`Ok(None)` in checked mode, `Outcome::Tentative` in best-effort mode) | Valid object / `Ok(..)` |

Every `Error` variant must be constructed by library code.

## Crate-Local Invariants

- **Natural order without bit reversal:** Transform `G_N = F^{⊗ n}` (`F = [[1, 0], [1, 1]]`, `G_N^2 = I_N`) operates strictly in natural index order.
- **Static systematic encoding:** Uses the Arıkan/Vangala two-transform fast path for homogeneous (`FrozenZero`) monotone (upward-closed) information sets and falls back to the universal $O(N \log N)$ Plotkin recursive solver with pure-subtree pruning for non-monotone frozen masks and static affine (`FrozenOne`) constraints; systematic encoding is restricted to static codes.
- **Linear vs affine separation:** `PolarCode` accepts homogeneous constraints only and implements `linear_code` traits (`Code`, `Dimension`, `Membership`, `Syndrome`); `AffineCode` holds nonzero constants without claiming subspace linearity.
- **No matrix-backed erasure claims (`X1`, `X9`):** `polar` stays matrix-free (no `gfm`, no `ErasureDecoder`), leaving algebraic erasure solving to callers that materialize matrices externally.
- **5G NR TS 38.212 invariants:** `Q_1024`, `PI_IL_MAX`, `SUBBLOCK_P` are natural-order tables; DCI `prefix_ones` prepends `r` one-bits to input before RNTI tail masking; PC-Polar rotates before each coordinate with no feedback at PC indices and searches $w_{\min}$ over the $K$ most reliable positions (`highest reliability` tie-break).
- **Zero-alloc steady state (`A4`):** Encode, check, dematch, HARQ, SC, SCL, CA-SCL, serial batch, and prepared parallel batch execution paths are proven allocation-free in `tests/zero_alloc.rs`. `src/lib.rs` and every `mod.rs` hold declarations/docs/re-exports only.
