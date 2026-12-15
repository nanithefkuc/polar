//! Crate-wide error taxonomy for `polar`.
//!
//! Fallible construction, parameter validation, precoding, CRC preparation,
//! encoding/decoding preparation, rate matching, and HARQ combining return
//! [`Error`]. Structural misuse (wrong caller slice lengths, out-of-range
//! runtime coordinates, or incompatible prepared workspaces) panics with context
//! per the ecosystem `A3` contract.

use core::fmt;

/// Checked error returned by `polar` operations.
///
/// The enum is `#[non_exhaustive]`; match with a wildcard arm.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// Engine configuration, tree compilation, or hard-support error forwarded from `sc-engine`.
    Engine(sc_engine::Error),
    /// Coordinate schedule or shortening binding error forwarded from `ratematch`.
    RateMatch(ratematch::RateMatchError),
    /// Checked geometry, buffer capacity, or layout calculation overflowed representable bounds.
    GeometryOverflow {
        /// Primary item count.
        count: usize,
        /// Multiplicative factor or element width.
        factor: usize,
    },
    /// Fallible exact heap reservation failed.
    ReserveFailed {
        /// Requested reservation size in bytes.
        bytes: usize,
    },
    /// Code length or requested dimension is invalid for this polar construction.
    InvalidDimension {
        /// Mother block length `N` (or `0` if invalid).
        length: usize,
        /// Requested or supplied information dimension `K`.
        dimension: usize,
    },
    /// An unpacked binary byte was neither `0` nor `1`.
    InvalidBit {
        /// Coordinate index containing the invalid byte.
        index: usize,
        /// Rejected byte value (`>= 2`).
        value: u8,
    },
    /// An imported reliability ranking entry was out of bounds.
    InvalidRanking {
        /// Ranking position containing the invalid coordinate.
        position: usize,
        /// Out-of-bounds coordinate value.
        index: usize,
    },
    /// A ranking, information set, or constraint coordinate was duplicated.
    DuplicateIndex {
        /// Repeated coordinate index.
        index: usize,
    },
    /// A reliability construction parameter or imported reliability value was invalid.
    InvalidReliability {
        /// Offending entry index (or `0` for scalar constructor parameter).
        index: usize,
    },
    /// A nonzero static or affine constant was passed where a homogeneous linear subspace is required.
    NonLinearConstraint {
        /// Transform-input coordinate carrying the nonzero constant.
        index: usize,
    },
    /// A convolutional PAC precoder tap vector was empty, had `g[0] != 1`, or contained non-binary bytes.
    InvalidPrecoder {
        /// Offending tap coordinate index.
        index: usize,
    },
    /// Expanded causal affine dependency count exceeded the configured preparation budget.
    DependencyLimit {
        /// Required total expanded dependency entries.
        required: usize,
        /// Configured dependency budget limit.
        limit: usize,
    },
    /// A CRC polynomial degree or generator polynomial specification was invalid.
    InvalidCrc {
        /// Supplied CRC polynomial degree `r`.
        degree: usize,
    },
    /// Requested direct causal CRC compilation referenced a future free coordinate.
    NonCausalParity {
        /// Constrained CRC parity coordinate.
        target: usize,
        /// Non-causal dependency coordinate `>= target`.
        dependency: usize,
    },
    /// A 5G NR polar profile parameter combination was invalid or out of single-block bounds.
    InvalidProfile {
        /// Payload or coded bit count `k`.
        k: usize,
        /// Rate-matched transmission length `e`.
        e: usize,
    },
    /// Pre-freezing left fewer eligible coordinates than required by information plus PC bits.
    InsufficientPositions {
        /// Required count `K + n_PC`.
        required: usize,
        /// Remaining eligible non-frozen coordinates.
        available: usize,
    },
    /// Shortening coordinates could not be certified to remain identically zero for all messages.
    IncompatibleShortening {
        /// Offending free or nonzero-offset coordinate witnessing non-zero shortening.
        coordinate: usize,
    },
    /// A mother codeword violated its certified zero-shortening filler constraint at transmit.
    FillerMismatch {
        /// Shortened coordinate holding a non-zero symbol.
        coordinate: usize,
    },
    /// An incoming HARQ schedule was incompatible with the combiner's mother code or shortening set.
    IncompatibleRound,
    /// Accumulating another HARQ round would exceed per-coordinate or round counters.
    EvidenceCapacity,
    /// Incoming or accumulated evidence produced contradictory hard certainties.
    ContradictoryEvidence {
        /// Smallest mother coordinate with contradictory `±INFINITY` evidence.
        coordinate: usize,
    },
}

impl From<sc_engine::Error> for Error {
    #[inline]
    fn from(err: sc_engine::Error) -> Self {
        Self::Engine(err)
    }
}

impl From<ratematch::RateMatchError> for Error {
    #[inline]
    fn from(err: ratematch::RateMatchError) -> Self {
        Self::RateMatch(err)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Engine(err) => write!(f, "sc-engine error: {err}"),
            Self::RateMatch(err) => write!(f, "rate-match error: {err}"),
            Self::GeometryOverflow { count, factor } => {
                write!(
                    f,
                    "geometry {count} * {factor} overflows representable capacity"
                )
            }
            Self::ReserveFailed { bytes } => {
                write!(f, "failed to reserve {bytes} bytes")
            }
            Self::InvalidDimension { length, dimension } => {
                write!(f, "invalid polar dimension {dimension} for length {length}")
            }
            Self::InvalidBit { index, value } => {
                write!(
                    f,
                    "invalid binary byte {value} at coordinate {index}: expected 0 or 1"
                )
            }
            Self::InvalidRanking { position, index } => {
                write!(
                    f,
                    "ranking index {index} at position {position} is out of bounds"
                )
            }
            Self::DuplicateIndex { index } => {
                write!(f, "duplicate coordinate index {index}")
            }
            Self::InvalidReliability { index } => {
                write!(f, "invalid reliability parameter or value at index {index}")
            }
            Self::NonLinearConstraint { index } => {
                write!(
                    f,
                    "nonzero constraint constant at coordinate {index} is affine, not linear"
                )
            }
            Self::InvalidPrecoder { index } => {
                write!(f, "invalid PAC precoder tap at index {index}")
            }
            Self::DependencyLimit { required, limit } => {
                write!(
                    f,
                    "expanded causal dependency count {required} exceeds limit {limit}"
                )
            }
            Self::InvalidCrc { degree } => {
                write!(f, "invalid CRC specification for degree {degree}")
            }
            Self::NonCausalParity { target, dependency } => {
                write!(
                    f,
                    "causal CRC parity at {target} depends on non-causal coordinate {dependency}"
                )
            }
            Self::InvalidProfile { k, e } => {
                write!(f, "invalid NR polar profile for k={k}, e={e}")
            }
            Self::InsufficientPositions {
                required,
                available,
            } => {
                write!(
                    f,
                    "insufficient eligible positions: need {required}, have {available}"
                )
            }
            Self::IncompatibleShortening { coordinate } => {
                write!(
                    f,
                    "shortening is not guaranteed zero due to coordinate {coordinate}"
                )
            }
            Self::FillerMismatch { coordinate } => {
                write!(
                    f,
                    "shortened coordinate {coordinate} is nonzero in transmitted codeword"
                )
            }
            Self::IncompatibleRound => {
                write!(f, "HARQ round is incompatible with combiner mother code")
            }
            Self::EvidenceCapacity => {
                write!(f, "HARQ observation or round capacity exceeded")
            }
            Self::ContradictoryEvidence { coordinate } => {
                write!(
                    f,
                    "contradictory hard certainty at mother coordinate {coordinate}"
                )
            }
        }
    }
}

impl core::error::Error for Error {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Engine(err) => Some(err),
            Self::RateMatch(err) => Some(err),
            _ => None,
        }
    }
}
