use sc_engine::{DecodeReport, PathMetric};

/// Outer parity or CRC verification status recorded in a [`Report`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OuterCheckStatus {
    /// No outer CRC check was requested (`ScDecoder` or plain `SclDecoder`).
    NotRequested,
    /// Post-list outer CRC check succeeded on the selected list candidate (`CA-SCL`).
    Passed,
    /// Post-list outer CRC check failed on every surviving list candidate (`CA-SCL` fallback).
    Failed,
    /// CRC equations were compiled into causal dynamic constraints inside the polar code.
    CausalConstrained,
}

/// Per-frame decoding metadata returned inside an [`Outcome`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Report {
    /// Number of surviving feasible paths at the end of decoding (`1` for SC).
    pub surviving_paths: usize,
    /// Zero-based rank (in ascending path-metric order) of the committed candidate.
    pub selected_rank: usize,
    /// Path metric of the committed decision.
    pub path_metric: PathMetric,
    /// Outer check verification outcome for this decode.
    pub outer_check: OuterCheckStatus,
}

impl Report {
    #[inline]
    pub(crate) const fn from_engine(report: DecodeReport, outer_check: OuterCheckStatus) -> Self {
        Self {
            surviving_paths: report.surviving_paths,
            selected_rank: report.selected_rank,
            path_metric: report.path_metric,
            outer_check,
        }
    }
}

/// Verified or best-effort tentative decoding result wrapping report metadata `R`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome<R> {
    /// Decoding satisfied all inner constraints and any requested outer check.
    Verified(R),
    /// Inner list decoding succeeded, but post-list CRC failed on all candidates and
    /// the rank-0 best-metric fallback was committed.
    Tentative(R),
}

impl<R> Outcome<R> {
    /// Returns `true` when this outcome is [`Outcome::Verified`].
    #[inline]
    #[must_use]
    pub const fn is_verified(&self) -> bool {
        matches!(self, Self::Verified(_))
    }

    /// Borrows the inner report value `R`.
    #[inline]
    #[must_use]
    pub const fn report(&self) -> &R {
        match self {
            Self::Verified(report) | Self::Tentative(report) => report,
        }
    }

    /// Consumes this outcome and returns the inner report value `R`.
    #[inline]
    #[must_use]
    pub fn into_inner(self) -> R {
        match self {
            Self::Verified(report) | Self::Tentative(report) => report,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;

    #[test]
    fn outcome_report_and_status_helpers() {
        let eng = DecodeReport {
            surviving_paths: 4,
            selected_rank: 2,
            path_metric: PathMetric::Integer(7),
        };
        let rep = Report::from_engine(eng, OuterCheckStatus::Passed);
        assert_eq!(rep.surviving_paths, 4);
        assert_eq!(rep.selected_rank, 2);
        assert_eq!(rep.path_metric, PathMetric::Integer(7));
        assert_eq!(rep.outer_check, OuterCheckStatus::Passed);
        assert!(!format!("{rep:?}").is_empty());

        let v = Outcome::Verified(rep);
        assert!(v.is_verified());
        assert_eq!(v.report(), &rep);
        assert_eq!(v.into_inner(), rep);

        let t_rep = Report::from_engine(
            DecodeReport {
                surviving_paths: 4,
                selected_rank: 0,
                path_metric: PathMetric::Real(1.25),
            },
            OuterCheckStatus::Failed,
        );
        let t = Outcome::Tentative(t_rep);
        assert!(!t.is_verified());
        assert_eq!(t.report(), &t_rep);
        assert_eq!(t.into_inner(), t_rep);

        assert_ne!(
            OuterCheckStatus::NotRequested,
            OuterCheckStatus::CausalConstrained
        );
        assert_ne!(v, Outcome::Tentative(rep));
    }
}
