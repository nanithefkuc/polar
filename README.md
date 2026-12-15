> [!WARNING]
> This library was made with the help of AI. Audit the code yourself, or with
> your own agent before using.

# polar — Polar, CA-Polar, PC-Polar, PAC & 5G NR Polar Codes

Layer-4 polar-family codec (`polar-codes`, library crate `polar`) built over
natural-order binary Arıkan transforms `G_N = F^{⊗ n}` (`F = [[1, 0], [1, 1]]`)
without implicit bit-reversal.

`polar` composes successive-cancellation and list decoding from
[`sc-engine`](https://github.com/nanithefkuc/sc-engine), finite-field primitives
from [`fgf`](https://crates.io/crates/fgf), linear-code contracts from
[`linear-code`](https://crates.io/crates/linear-code), likelihoods and
evidence accumulators from [`softmetric`](https://crates.io/crates/softmetric),
and coordinate rate-matching schedules from
[`ratematch`](https://crates.io/crates/ratematch).

The crate builds under `#![no_std]` with `alloc`, enforces
`#![forbid(unsafe_code)]`, and enables `#![warn(missing_docs)]`.

## Features

`default = ["std", "simd"]`

| Feature | Default | Effect |
| --- | --- | --- |
| `std` | Yes | Enables `std` across dependencies |
| `simd` | Yes | Implies `std`; forwards runtime-dispatched SIMD kernels to dependencies |
| `simd512` | No | Implies `simd`; forwards opt-in AVX-512 support to dependencies |
| `parallel` | No | Implies `std`; enables prepared Rayon parallel batch decoding |

## Modules

Every stable item has one canonical export path across a closed 9-module
surface:

| Module | Contents |
| --- | --- |
| `polar::error` | `Error` (`#[non_exhaustive]`) |
| `polar::code` | `PolarCode`, `AffineCode`, `Constraint`, `CheckWorkspace`, sealed `PolarPresentation`, `bits_to_word_into`, `word_to_bits_into` |
| `polar::construction` | `ReliabilityOrder`, `FrozenSet`, `bec_log_odds`, `polarization_weight`, `polarization_weight_with_beta`, `gaussian_approximation`, `reed_muller`, `rm_polar`, `from_information_set`, `from_frozen_mask` |
| `polar::precode` | `Pac`, `ParityChecks`, `DEFAULT_DEPENDENCY_LIMIT` |
| `polar::crc` | `Crc`, `CrcPlan`, `CrcWorkspace`, `InputInterleaver`, `CrcPolicy` |
| `polar::encode` | `Encoder<'c, C = PolarCode>`, `SystematicEncoder<'c, C = PolarCode>`, `EncodeWorkspace`, `extract_info_bits_into` |
| `polar::decode` | `Outcome<R>`, `Report`, `OuterCheckStatus`, `ScDecoder<'c, C = PolarCode>`, `ScWorkspace<L>`, `SclDecoder<'c, C = PolarCode>`, `SclWorkspace<L>`, batch workspaces and functions |
| `polar::rate` | `RatePlan`, `Harq<L>`, `MAX_EVIDENCE_OBS`, `transmit_bits_into`, `transmit_word_into`, `dematch_into` |
| `polar::nr` | `Profile`, `RateMode`, `Parameters`, `NrPlan`, `Q_1024`, `PI_IL_MAX`, `SUBBLOCK_P`, `mother_length`, `rate_mode` |

## Benchmarks

See [`BENCHMARKS.md`](BENCHMARKS.md) for benchmark surfaces and measurement
methodology.

## License

MIT; see [`LICENSE`](LICENSE).
