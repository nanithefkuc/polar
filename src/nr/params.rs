//! 3GPP TS 38.212 parameter validation, mother block length selection, and
//! rate-matching mode classification for 5G NR single-block polar codes.

use crate::crc::Crc;
use crate::error::Error;

/// Link direction profile governing 5G NR mother-length bounds and interleavers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    /// Downlink broadcast or control channel (PBCH / PDCCH / DCI, `n_max = 9`).
    Downlink,
    /// Uplink control information (PUCCH / PUSCH UCI, `n_max = 10`).
    Uplink,
}

/// 5G NR polar rate-matching regime selected from `(N, K, E)` per TS 38.212 §5.4.1.2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RateMode {
    /// Circular repetition (`E >= N`).
    Repetition,
    /// Prefix puncturing (`E < N` and `16 * K <= 7 * E`).
    Puncturing,
    /// Suffix shortening (`E < N` and `16 * K > 7 * E`).
    Shortening,
}

/// Computes the 3GPP TS 38.212 §5.3.1 mother polar block length `N = 2^n`.
///
/// Enforces `n_min = 5` (`N >= 32`) and `n_max = 9` for [`Profile::Downlink`]
/// (`N <= 512`) or `n_max = 10` for [`Profile::Uplink`] (`N <= 1024`).
///
/// # Errors
///
/// Returns [`Error::InvalidProfile`] if `k == 0`, `e == 0`, `k > 1024`, or
/// `e > 8192`.
pub fn mother_length(profile: Profile, k: usize, e: usize) -> Result<usize, Error> {
    let Some(k_u16) = u16::try_from(k).ok().filter(|&v| (1..=1024).contains(&v)) else {
        return Err(Error::InvalidProfile { k, e });
    };
    let Some(e_u16) = u16::try_from(e).ok().filter(|&v| (1..=8192).contains(&v)) else {
        return Err(Error::InvalidProfile { k, e });
    };

    let n_max: u32 = match profile {
        Profile::Downlink => 9,
        Profile::Uplink => 10,
    };

    let k_u128 = u128::from(k_u16);
    let e_u128 = u128::from(e_u16);
    let ce = u32::from(e_u16.next_power_of_two()).trailing_zeros();
    let n1 = if ce >= 1
        && 8u128 * e_u128 <= 9u128 * (1u128 << (ce - 1))
        && 16u128 * k_u128 < 9u128 * e_u128
    {
        ce - 1
    } else {
        ce
    };
    let n2 = (u32::from(k_u16) * 8).next_power_of_two().trailing_zeros();
    let n = n1.min(n2).min(n_max).max(5);
    Ok(1usize << n)
}

/// Selects the TS 38.212 §5.4.1.2 rate-matching regime from `(n, k, e)`.
///
/// # Errors
///
/// - Returns [`Error::InvalidDimension`] if `n` is not a power of two in `32..=1024`.
/// - Returns [`Error::InvalidProfile`] if `k == 0`, `e == 0`, `k > n`, or `k > e`.
pub fn rate_mode(n: usize, k: usize, e: usize) -> Result<RateMode, Error> {
    if !(32..=1024).contains(&n) || !n.is_power_of_two() {
        return Err(Error::InvalidDimension {
            length: n,
            dimension: k,
        });
    }
    if k == 0 || e == 0 || k > n || k > e {
        return Err(Error::InvalidProfile { k, e });
    }
    if e >= n {
        Ok(RateMode::Repetition)
    } else if 16 * k <= 7 * e {
        Ok(RateMode::Puncturing)
    } else {
        Ok(RateMode::Shortening)
    }
}

/// Validated 3GPP TS 38.212 single-block polar code parameter bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Parameters {
    profile: Profile,
    payload_len: usize,
    coded_len: usize,
    tx_len: usize,
    mother_len: usize,
    rate_mode: RateMode,
    crc: Crc,
    uses_input_interleaver: bool,
    uses_triangular_interleaver: bool,
    pc_count: usize,
    pc_wm_count: usize,
    rnti: Option<u16>,
}

struct ProfileSpec {
    profile: Profile,
    payload_len: usize,
    coded_len: usize,
    tx_len: usize,
    crc: Crc,
    uses_input_interleaver: bool,
    uses_triangular_interleaver: bool,
    pc_count: usize,
    pc_wm_count: usize,
    rnti: Option<u16>,
}

fn finalize_parameters(spec: ProfileSpec) -> Result<Parameters, Error> {
    let needed = spec.coded_len + spec.pc_count;
    if spec.tx_len < needed {
        return Err(Error::InvalidProfile {
            k: spec.payload_len,
            e: spec.tx_len,
        });
    }
    let mother_len = mother_length(spec.profile, spec.coded_len, spec.tx_len)?;
    if needed > mother_len {
        return Err(Error::InvalidProfile {
            k: spec.payload_len,
            e: spec.tx_len,
        });
    }
    let mode = rate_mode(mother_len, spec.coded_len, spec.tx_len)?;
    Ok(Parameters {
        profile: spec.profile,
        payload_len: spec.payload_len,
        coded_len: spec.coded_len,
        tx_len: spec.tx_len,
        mother_len,
        rate_mode: mode,
        crc: spec.crc,
        uses_input_interleaver: spec.uses_input_interleaver,
        uses_triangular_interleaver: spec.uses_triangular_interleaver,
        pc_count: spec.pc_count,
        pc_wm_count: spec.pc_wm_count,
        rnti: spec.rnti,
    })
}

fn build_downlink(
    payload_len: usize,
    tx_len: usize,
    rnti: Option<u16>,
) -> Result<Parameters, Error> {
    if payload_len == 0 || payload_len > 140 || tx_len > 8192 {
        return Err(Error::InvalidProfile {
            k: payload_len,
            e: tx_len,
        });
    }
    let crc = match rnti {
        Some(id) => Crc::crc24c_dci(id),
        None => Crc::crc24c(),
    };
    finalize_parameters(ProfileSpec {
        profile: Profile::Downlink,
        payload_len,
        coded_len: payload_len + 24,
        tx_len,
        crc,
        uses_input_interleaver: true,
        uses_triangular_interleaver: false,
        pc_count: 0,
        pc_wm_count: 0,
        rnti,
    })
}

impl Parameters {
    /// Constructs ordinary single-block TS 38.212 §7.1/§7.3 downlink parameters
    /// (unprefixed `CRC-24C`, `I_IL = true`, `I_BIL = false`, `n_max = 9`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidProfile`] if `payload_len == 0`,
    /// `payload_len > 140`, `tx_len > 8192`, or `tx_len < payload_len + 24`.
    pub fn downlink(payload_len: usize, tx_len: usize) -> Result<Self, Error> {
        build_downlink(payload_len, tx_len, None)
    }

    /// Constructs single-block TS 38.212 §7.3.2 DCI downlink parameters
    /// (`CRC-24C` with 24-bit all-ones prefix and trailing 16-bit `rnti` mask,
    /// `I_IL = true`, `I_BIL = false`, `n_max = 9`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidProfile`] if `payload_len == 0`,
    /// `payload_len > 140`, `tx_len > 8192`, or `tx_len < payload_len + 24`.
    pub fn dci(payload_len: usize, tx_len: usize, rnti: u16) -> Result<Self, Error> {
        build_downlink(payload_len, tx_len, Some(rnti))
    }

    /// Constructs single-block TS 38.212 §6.3.1.2–§6.3.1.4 uplink UCI parameters
    /// (`CRC-6` + `3` PC bits for `12..=19`, `CRC-11` for `20..=1012`,
    /// `I_IL = false`, `I_BIL = true`, `n_max = 10`).
    ///
    /// Rejects short-block sizes (`payload_len < 12`) and dual-code-block
    /// segmentation regimes (`payload_len >= 1013` or `payload_len >= 360 && tx_len >= 1088`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidProfile`] if any single-block bound or rate-match
    /// capacity constraint is violated.
    pub fn uplink(payload_len: usize, tx_len: usize) -> Result<Self, Error> {
        if !(12..1013).contains(&payload_len)
            || (payload_len >= 360 && tx_len >= 1088)
            || tx_len > 8192
        {
            return Err(Error::InvalidProfile {
                k: payload_len,
                e: tx_len,
            });
        }
        let (crc, pc_count) = if payload_len <= 19 {
            (Crc::crc6(), 3)
        } else {
            (Crc::crc11(), 0)
        };
        let coded_len = payload_len + crc.degree();
        let pc_wm_count = usize::from(pc_count > 0 && tx_len > coded_len + 189);
        finalize_parameters(ProfileSpec {
            profile: Profile::Uplink,
            payload_len,
            coded_len,
            tx_len,
            crc,
            uses_input_interleaver: false,
            uses_triangular_interleaver: true,
            pc_count,
            pc_wm_count,
            rnti: None,
        })
    }

    /// Link direction profile.
    #[inline]
    #[must_use]
    pub const fn profile(&self) -> Profile {
        self.profile
    }

    /// Uncoded payload bit count `A`.
    #[inline]
    #[must_use]
    pub const fn payload_len(&self) -> usize {
        self.payload_len
    }

    /// CRC-coded outer bit count `K = A + L`.
    #[inline]
    #[must_use]
    pub const fn coded_len(&self) -> usize {
        self.coded_len
    }

    /// Rate-matched transmitted bit count `E`.
    #[inline]
    #[must_use]
    pub const fn tx_len(&self) -> usize {
        self.tx_len
    }

    /// Mother polar codeword length `N = 2^n`.
    #[inline]
    #[must_use]
    pub const fn mother_len(&self) -> usize {
        self.mother_len
    }

    /// Selected rate-matching regime.
    #[inline]
    #[must_use]
    pub const fn rate_mode(&self) -> RateMode {
        self.rate_mode
    }

    /// Outer CRC polynomial and DCI masking specification.
    #[inline]
    #[must_use]
    pub const fn crc(&self) -> Crc {
        self.crc
    }

    /// Returns `true` when TS 38.212 §5.3.1.1 input interleaving (`I_IL`) is enabled.
    #[inline]
    #[must_use]
    pub const fn uses_input_interleaver(&self) -> bool {
        self.uses_input_interleaver
    }

    /// Returns `true` when TS 38.212 §5.4.1.3 triangular interleaving (`I_BIL`) is enabled.
    #[inline]
    #[must_use]
    pub const fn uses_triangular_interleaver(&self) -> bool {
        self.uses_triangular_interleaver
    }

    /// Total parity-check bit count `n_PC`.
    #[inline]
    #[must_use]
    pub const fn pc_count(&self) -> usize {
        self.pc_count
    }

    /// Minimum-row-weight parity-check bit count `n_PC^wm`.
    #[inline]
    #[must_use]
    pub const fn pc_wm_count(&self) -> usize {
        self.pc_wm_count
    }

    /// Returns `true` if constructed via [`Parameters::dci`].
    #[inline]
    #[must_use]
    pub const fn is_dci(&self) -> bool {
        self.rnti.is_some()
    }

    /// Returns the 16-bit DCI RNTI mask when [`Parameters::is_dci`] is `true`.
    #[inline]
    #[must_use]
    pub const fn rnti(&self) -> Option<u16> {
        self.rnti
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mother_length_and_rate_mode_boundaries() {
        assert_eq!(mother_length(Profile::Downlink, 1, 1), Ok(32));
        assert_eq!(mother_length(Profile::Uplink, 1024, 8192), Ok(1024));
        assert_eq!(mother_length(Profile::Downlink, 1024, 8192), Ok(512));

        // n1 = ce - 1 boundary at e = 72 (ce = 7, 8 * 72 == 9 * 64):
        // 16 * 40 < 9 * 72 (640 < 648) -> n1 = 6; 16 * 41 >= 648 -> n1 = 7;
        // e = 73 exceeds 9 * 64 / 8 -> n1 = 7 even at k = 40.
        assert_eq!(mother_length(Profile::Uplink, 40, 72), Ok(64));
        assert_eq!(mother_length(Profile::Uplink, 41, 72), Ok(128));
        assert_eq!(mother_length(Profile::Uplink, 40, 73), Ok(128));

        assert_eq!(
            mother_length(Profile::Downlink, 0, 64),
            Err(Error::InvalidProfile { k: 0, e: 64 })
        );
        assert_eq!(
            mother_length(Profile::Downlink, 32, 0),
            Err(Error::InvalidProfile { k: 32, e: 0 })
        );
        assert_eq!(
            mother_length(Profile::Uplink, 1025, 1025),
            Err(Error::InvalidProfile { k: 1025, e: 1025 })
        );
        assert_eq!(
            mother_length(Profile::Uplink, 100, 8193),
            Err(Error::InvalidProfile { k: 100, e: 8193 })
        );

        assert_eq!(rate_mode(64, 28, 64), Ok(RateMode::Repetition));
        assert_eq!(rate_mode(64, 28, 128), Ok(RateMode::Repetition));
        assert_eq!(rate_mode(64, 21, 48), Ok(RateMode::Puncturing)); // 16*21 == 7*48 == 336
        assert_eq!(rate_mode(64, 22, 48), Ok(RateMode::Shortening)); // 16*22 > 7*48

        assert_eq!(
            rate_mode(16, 8, 16),
            Err(Error::InvalidDimension {
                length: 16,
                dimension: 8,
            })
        );
        assert_eq!(
            rate_mode(2048, 8, 16),
            Err(Error::InvalidDimension {
                length: 2048,
                dimension: 8,
            })
        );
        assert_eq!(
            rate_mode(48, 8, 16),
            Err(Error::InvalidDimension {
                length: 48,
                dimension: 8,
            })
        );
        assert_eq!(
            rate_mode(64, 0, 32),
            Err(Error::InvalidProfile { k: 0, e: 32 })
        );
        assert_eq!(
            rate_mode(64, 10, 9),
            Err(Error::InvalidProfile { k: 10, e: 9 })
        );
        assert_eq!(
            rate_mode(64, 65, 65),
            Err(Error::InvalidProfile { k: 65, e: 65 })
        );
    }

    #[test]
    fn downlink_and_dci_bounds_and_distinction() {
        assert_eq!(
            Parameters::downlink(0, 64),
            Err(Error::InvalidProfile { k: 0, e: 64 })
        );
        assert_eq!(
            Parameters::downlink(141, 200),
            Err(Error::InvalidProfile { k: 141, e: 200 })
        );
        assert_eq!(
            Parameters::dci(141, 200, 0x1234),
            Err(Error::InvalidProfile { k: 141, e: 200 })
        );
        assert_eq!(
            Parameters::downlink(1, 24),
            Err(Error::InvalidProfile { k: 1, e: 24 })
        );
        assert_eq!(
            Parameters::downlink(140, 8193),
            Err(Error::InvalidProfile { k: 140, e: 8193 })
        );

        let dl_min = Parameters::downlink(1, 25).unwrap();
        assert_eq!(dl_min.profile(), Profile::Downlink);
        assert_eq!(dl_min.payload_len(), 1);
        assert_eq!(dl_min.coded_len(), 25);
        assert_eq!(dl_min.tx_len(), 25);
        assert_eq!(dl_min.mother_len(), 32);
        assert_eq!(dl_min.rate_mode(), RateMode::Shortening);
        assert_eq!(dl_min.crc(), Crc::crc24c());
        assert!(dl_min.uses_input_interleaver());
        assert!(!dl_min.uses_triangular_interleaver());
        assert_eq!(dl_min.pc_count(), 0);
        assert_eq!(dl_min.pc_wm_count(), 0);
        assert!(!dl_min.is_dci());
        assert_eq!(dl_min.rnti(), None);

        let dl_max = Parameters::downlink(140, 8192).unwrap();
        assert_eq!(dl_max.coded_len(), 164);
        assert_eq!(dl_max.mother_len(), 512);
        assert_eq!(dl_max.rate_mode(), RateMode::Repetition);

        // DCI with rnti = 0 must remain distinct from ordinary downlink.
        let dl_plain = Parameters::downlink(20, 108).unwrap();
        let dci_zero = Parameters::dci(20, 108, 0).unwrap();
        let dci_rnti = Parameters::dci(20, 108, 0xBEEF).unwrap();
        assert!(!dl_plain.is_dci());
        assert_eq!(dl_plain.rnti(), None);
        assert!(dci_zero.is_dci());
        assert_eq!(dci_zero.rnti(), Some(0));
        assert_eq!(dci_zero.crc(), Crc::crc24c_dci(0));
        assert_ne!(dci_zero.crc(), dl_plain.crc());
        assert!(dci_rnti.is_dci());
        assert_eq!(dci_rnti.rnti(), Some(0xBEEF));
        assert_eq!(dci_rnti.crc(), Crc::crc24c_dci(0xBEEF));
    }

    #[test]
    fn uplink_single_block_segmentation_and_pc_thresholds() {
        assert_eq!(
            Parameters::uplink(11, 100),
            Err(Error::InvalidProfile { k: 11, e: 100 })
        );
        assert_eq!(
            Parameters::uplink(12, 20),
            Err(Error::InvalidProfile { k: 12, e: 20 })
        );
        assert_eq!(
            Parameters::uplink(20, 30),
            Err(Error::InvalidProfile { k: 20, e: 30 })
        );
        assert_eq!(
            Parameters::uplink(360, 1088),
            Err(Error::InvalidProfile { k: 360, e: 1088 })
        );
        assert_eq!(
            Parameters::uplink(1013, 1087),
            Err(Error::InvalidProfile { k: 1013, e: 1087 })
        );
        assert_eq!(
            Parameters::uplink(359, 8193),
            Err(Error::InvalidProfile { k: 359, e: 8193 })
        );

        // A = 12: K = 18, n_PC = 3, E = 207 -> n_PC^wm = 0; E = 208 -> n_PC^wm = 1.
        let u12_min = Parameters::uplink(12, 21).unwrap();
        assert_eq!(u12_min.coded_len(), 18);
        assert_eq!(u12_min.pc_count(), 3);
        assert_eq!(u12_min.pc_wm_count(), 0);
        assert_eq!(u12_min.crc(), Crc::crc6());
        assert!(!u12_min.uses_input_interleaver());
        assert!(u12_min.uses_triangular_interleaver());

        let u12_207 = Parameters::uplink(12, 207).unwrap();
        assert_eq!(u12_207.pc_count(), 3);
        assert_eq!(u12_207.pc_wm_count(), 0);

        let u12_208 = Parameters::uplink(12, 208).unwrap();
        assert_eq!(u12_208.pc_count(), 3);
        assert_eq!(u12_208.pc_wm_count(), 1);
        assert_eq!(u12_208.mother_len(), 256);
        assert_eq!(u12_208.rate_mode(), RateMode::Puncturing);

        // A = 19 still uses CRC-6 + 3 PC bits; A = 20 switches to CRC-11 without PC bits.
        let u19 = Parameters::uplink(19, 214).unwrap();
        assert_eq!(u19.crc(), Crc::crc6());
        assert_eq!(u19.coded_len(), 25);
        assert_eq!(u19.pc_count(), 3);
        assert_eq!(u19.pc_wm_count(), 0);
        let u19_wm = Parameters::uplink(19, 215).unwrap();
        assert_eq!(u19_wm.pc_wm_count(), 1);

        let u20 = Parameters::uplink(20, 31).unwrap();
        assert_eq!(u20.crc(), Crc::crc11());
        assert_eq!(u20.coded_len(), 31);
        assert_eq!(u20.pc_count(), 0);
        assert_eq!(u20.pc_wm_count(), 0);

        // Segmentation thresholds: (359, 1088), (360, 1087), (1012, 1087) are valid.
        let u359 = Parameters::uplink(359, 1088).unwrap();
        assert_eq!(u359.mother_len(), 1024);
        assert_eq!(u359.rate_mode(), RateMode::Repetition);
        let u359_max_e = Parameters::uplink(359, 8192).unwrap();
        assert_eq!(u359_max_e.tx_len(), 8192);

        let u360 = Parameters::uplink(360, 1087).unwrap();
        assert_eq!(u360.coded_len(), 371);
        assert_eq!(u360.mother_len(), 1024);

        let u1012 = Parameters::uplink(1012, 1087).unwrap();
        assert_eq!(u1012.coded_len(), 1023);
        assert_eq!(u1012.mother_len(), 1024);
        assert_eq!(u1012.rate_mode(), RateMode::Repetition);
    }
}
