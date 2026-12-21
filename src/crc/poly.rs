//! Non-reflected MSB-first cyclic redundancy check (CRC) polynomials and operations.

use crate::error::Error;

/// Builds a 256-entry MSB-first byte lookup table for a degree-`r` (`1..=32`)
/// CRC generator with left-aligned feedback mask `poly_aligned = feedback_mask << (32 - r)`.
pub(crate) const fn build_crc_table(degree: u8, feedback_mask: u32) -> [u32; 256] {
    let shift = 32 - degree as u32;
    let poly_aligned = feedback_mask << shift;
    let mut table = [0u32; 256];
    let mut byte = 0usize;
    while byte < 256 {
        let mut val = (byte as u32) << 24;
        let mut bit = 0u32;
        while bit < 8 {
            let msb = val & 0x8000_0000;
            val <<= 1;
            if msb != 0 {
                val ^= poly_aligned;
            }
            bit += 1;
        }
        table[byte] = val;
        byte += 1;
    }
    table
}

const CRC24C_TABLE: [u32; 256] = build_crc_table(24, 0x00B2_B117);
const CRC11_TABLE: [u32; 256] = build_crc_table(11, 0x621);
const CRC6_TABLE: [u32; 256] = build_crc_table(6, 0x21);
const CRC16_CCITT_TABLE: [u32; 256] = build_crc_table(16, 0x1021);
const CRC8_TABLE: [u32; 256] = build_crc_table(8, 0x07);

#[inline]
const fn static_prefix_init_aligned(degree: u8, feedback_mask: u32) -> u32 {
    let shift = 32 - degree as u32;
    let poly_aligned = feedback_mask << shift;
    let mut reg = 0u32;
    let mut i = 0u8;
    while i < degree {
        let top = (reg >> 31) ^ 1;
        reg <<= 1;
        if top != 0 {
            reg ^= poly_aligned;
        }
        i += 1;
    }
    reg
}

const CRC24C_PREFIX_INIT_ALIGNED: u32 = static_prefix_init_aligned(24, 0x00B2_B117);

/// Packs 8 canonical unpacked MSB-first binary bytes (`0 | 1`) into one `u8`.
///
/// Caller verifies `(w & 0xFEFE_FEFE_FEFE_FEFE) == 0` where `w = u64::from_be_bytes(chunk)`.
#[inline]
const fn pack_8_bits_msb(w: u64) -> u8 {
    // Byte k (from MSB) contributes bit (7 - k) with zero inter-byte carries.
    (w.wrapping_mul(0x0102_0408_1020_4080u64) >> 56) as u8
}

#[inline]
fn find_invalid_bit_in_chunk(chunk: &[u8], base: usize) -> Error {
    for (offset, &bit) in chunk.iter().enumerate() {
        if bit > 1 {
            return Error::InvalidBit {
                index: base + offset,
                value: bit,
            };
        }
    }
    unreachable!("chunk failed binary mask check")
}

/// Non-reflected MSB-first binary CRC specification of degree `r` in `1..=32`.
///
/// For input bit vector `a[0..A]` and optional `r`-bit all-ones prefix
/// (`a' = 1^r || a` when `prefix_ones` is `true`, otherwise `a' = a`),
/// computes the systematic remainder `p(D) = D^r a'(D) mod g(D)` in `GF(2)[D]`
/// and applies `xor_mask` to the `r`-bit parity tail (`p_0` at bit `r - 1` down
/// to `p_{r - 1}` at bit `0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Crc {
    degree: u8,
    feedback_mask: u32,
    prefix_ones: bool,
    xor_mask: u32,
}

impl Crc {
    /// Constructs a custom non-reflected MSB-first CRC of degree `degree` (`1..=32`).
    ///
    /// `full_poly` must include both the leading `D^degree` bit (`1 << degree`)
    /// and the constant term `1`, with no bits set above `degree`. `xor_mask` is
    /// masked to the low `degree` bits.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCrc`] if `degree == 0`, `degree > 32`,
    /// `(full_poly >> degree) != 1`, or `(full_poly & 1) != 1`.
    pub const fn custom(
        degree: usize,
        full_poly: u64,
        prefix_ones: bool,
        xor_mask: u32,
    ) -> Result<Self, Error> {
        if degree == 0 || degree > 32 {
            return Err(Error::InvalidCrc { degree });
        }
        if (full_poly >> degree) != 1 || (full_poly & 1) != 1 {
            return Err(Error::InvalidCrc { degree });
        }
        let mask_r = ((1u64 << degree) - 1) as u32;
        let feedback_mask = (full_poly & (mask_r as u64)) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let deg_u8 = degree as u8;
        Ok(Self {
            degree: deg_u8,
            feedback_mask,
            prefix_ones,
            xor_mask: xor_mask & mask_r,
        })
    }

    /// 3GPP TS 38.212 §5.1 24-bit CRC-24C (`0x1B2_B117`) without prefix ones or tail mask.
    #[inline]
    #[must_use]
    pub const fn crc24c() -> Self {
        Self {
            degree: 24,
            feedback_mask: 0x00B2_B117,
            prefix_ones: false,
            xor_mask: 0,
        }
    }

    /// 3GPP TS 38.212 §7.3.2 DCI CRC-24C (`0x1B2_B117`) with 24-bit all-ones
    /// prefix and 16-bit RNTI masking on the trailing 16 parity bits.
    #[inline]
    #[must_use]
    pub const fn crc24c_dci(rnti: u16) -> Self {
        Self {
            degree: 24,
            feedback_mask: 0x00B2_B117,
            prefix_ones: true,
            xor_mask: rnti as u32,
        }
    }

    /// 3GPP TS 38.212 §5.1 11-bit CRC-11 (`0xE21`) for uplink polar codes.
    #[inline]
    #[must_use]
    pub const fn crc11() -> Self {
        Self {
            degree: 11,
            feedback_mask: 0x621,
            prefix_ones: false,
            xor_mask: 0,
        }
    }

    /// 3GPP TS 38.212 §5.1 6-bit CRC-6 (`0x61`) for short uplink polar codes.
    #[inline]
    #[must_use]
    pub const fn crc6() -> Self {
        Self {
            degree: 6,
            feedback_mask: 0x21,
            prefix_ones: false,
            xor_mask: 0,
        }
    }

    /// Standard 16-bit CRC-16-CCITT (`0x1_1021`) with zero initial state and zero mask.
    #[inline]
    #[must_use]
    pub const fn crc16_ccitt() -> Self {
        Self {
            degree: 16,
            feedback_mask: 0x1021,
            prefix_ones: false,
            xor_mask: 0,
        }
    }

    /// Standard 8-bit CRC-8 (`0x107`) with zero initial state and zero mask.
    #[inline]
    #[must_use]
    pub const fn crc8() -> Self {
        Self {
            degree: 8,
            feedback_mask: 0x07,
            prefix_ones: false,
            xor_mask: 0,
        }
    }

    /// Returns the CRC degree `r` (`1..=32`).
    #[inline]
    #[must_use]
    pub const fn degree(&self) -> usize {
        self.degree as usize
    }

    /// Returns the full generator polynomial including the leading `1 << degree()` bit.
    #[inline]
    #[must_use]
    pub const fn polynomial(&self) -> u64 {
        (1u64 << self.degree) | (self.feedback_mask as u64)
    }

    /// Returns `true` if `degree()` leading `1` bits are prepended before division.
    #[inline]
    #[must_use]
    pub const fn prefix_ones(&self) -> bool {
        self.prefix_ones
    }

    /// Returns the `degree()`-bit output XOR mask applied to the final CRC parity.
    #[inline]
    #[must_use]
    pub const fn xor_mask(&self) -> u32 {
        self.xor_mask
    }

    #[inline]
    pub(crate) const fn mask_r(&self) -> u32 {
        ((1u64 << self.degree) - 1) as u32
    }

    #[inline]
    pub(crate) const fn feedback_mask(&self) -> u32 {
        self.feedback_mask
    }

    #[inline]
    pub(crate) fn static_table(&self) -> Option<&'static [u32; 256]> {
        match (self.degree, self.feedback_mask) {
            (24, 0x00B2_B117) => Some(&CRC24C_TABLE),
            (11, 0x621) => Some(&CRC11_TABLE),
            (6, 0x21) => Some(&CRC6_TABLE),
            (16, 0x1021) => Some(&CRC16_CCITT_TABLE),
            (8, 0x07) => Some(&CRC8_TABLE),
            _ => None,
        }
    }

    #[inline]
    fn shift_align(&self) -> u32 {
        32 - u32::from(self.degree)
    }

    #[inline]
    fn initial_reg_aligned(&self) -> u32 {
        if !self.prefix_ones {
            return 0;
        }
        if self.degree == 24 && self.feedback_mask == 0x00B2_B117 {
            return CRC24C_PREFIX_INIT_ALIGNED;
        }
        static_prefix_init_aligned(self.degree, self.feedback_mask)
    }

    pub(crate) fn compute_all_zero_with_table(
        &self,
        payload_len: usize,
        table: &[u32; 256],
    ) -> u32 {
        let shift = self.shift_align();
        let poly_aligned = self.feedback_mask << shift;
        let mut reg = self.initial_reg_aligned();
        let full_bytes = payload_len / 8;
        for _ in 0..full_bytes {
            let idx = (reg >> 24) as usize;
            reg = (reg << 8) ^ table[idx];
        }
        for _ in 0..(payload_len % 8) {
            let msb = reg & 0x8000_0000;
            reg <<= 1;
            if msb != 0 {
                reg ^= poly_aligned;
            }
        }
        (reg >> shift) ^ self.xor_mask
    }

    pub(crate) fn compute_with_table(
        &self,
        msg_bits: &[u8],
        table: &[u32; 256],
    ) -> Result<u32, Error> {
        let shift = self.shift_align();
        let poly_aligned = self.feedback_mask << shift;
        let mut reg = self.initial_reg_aligned();

        let (chunks, remainder) = msg_bits.as_chunks::<8>();
        let mut base = 0usize;
        for &raw in chunks {
            let w = u64::from_be_bytes(raw);
            if (w & 0xFEFE_FEFE_FEFE_FEFEu64) != 0 {
                return Err(find_invalid_bit_in_chunk(&raw, base));
            }
            let byte = pack_8_bits_msb(w);
            let idx = (((reg >> 24) as u8) ^ byte) as usize;
            reg = (reg << 8) ^ table[idx];
            base += 8;
        }

        for (offset, &bit) in remainder.iter().enumerate() {
            if bit > 1 {
                return Err(Error::InvalidBit {
                    index: base + offset,
                    value: bit,
                });
            }
            let top = ((reg >> 31) ^ u32::from(bit)) != 0;
            reg <<= 1;
            if top {
                reg ^= poly_aligned;
            }
        }
        Ok((reg >> shift) ^ self.xor_mask)
    }

    #[inline]
    pub(crate) fn append_with_table_into(
        &self,
        msg_bits: &[u8],
        out_k_bits: &mut [u8],
        table: &[u32; 256],
    ) -> Result<(), Error> {
        let r = self.degree();
        let crc = self.compute_with_table(msg_bits, table)?;
        let (msg_dst, parity_dst) = out_k_bits.split_at_mut(msg_bits.len());
        msg_dst.copy_from_slice(msg_bits);
        for (s, slot) in parity_dst.iter_mut().enumerate() {
            *slot = ((crc >> (r - 1 - s)) & 1) as u8;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn verify_with_table(
        &self,
        k_bits: &[u8],
        table: &[u32; 256],
    ) -> Result<bool, Error> {
        let r = self.degree();
        let (msg, parity) = k_bits.split_at(k_bits.len() - r);
        let expected = self.compute_with_table(msg, table)?;
        let mut received = 0u32;
        for (offset, &bit) in parity.iter().enumerate() {
            if bit > 1 {
                return Err(Error::InvalidBit {
                    index: msg.len() + offset,
                    value: bit,
                });
            }
            received = (received << 1) | u32::from(bit);
        }
        Ok(received == expected)
    }

    fn compute_custom(&self, msg_bits: &[u8]) -> Result<u32, Error> {
        if msg_bits.len() >= 16 {
            let table = build_crc_table(self.degree, self.feedback_mask);
            return self.compute_with_table(msg_bits, &table);
        }
        let shift = self.shift_align();
        let poly_aligned = self.feedback_mask << shift;
        let mut reg = self.initial_reg_aligned();
        for (index, &bit) in msg_bits.iter().enumerate() {
            if bit > 1 {
                return Err(Error::InvalidBit { index, value: bit });
            }
            let top = ((reg >> 31) ^ u32::from(bit)) != 0;
            reg <<= 1;
            if top {
                reg ^= poly_aligned;
            }
        }
        Ok((reg >> shift) ^ self.xor_mask)
    }

    /// Computes the `degree()`-bit CRC remainder of unpacked binary `msg_bits` (`0 | 1`).
    ///
    /// Bit `degree() - 1` of the returned `u32` is the first MSB-first parity bit `p_0`,
    /// and bit `0` is `p_{r - 1}`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBit`] if any byte in `msg_bits` exceeds `1`.
    pub fn compute(&self, msg_bits: &[u8]) -> Result<u32, Error> {
        if let Some(table) = self.static_table() {
            self.compute_with_table(msg_bits, table)
        } else {
            self.compute_custom(msg_bits)
        }
    }

    /// Copies `msg_bits` into `out_k_bits[..msg_bits.len()]` and appends the
    /// `degree()` MSB-first CRC parity bits into `out_k_bits[msg_bits.len()..]`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBit`] if any byte in `msg_bits` exceeds `1`,
    /// before mutating `out_k_bits`.
    ///
    /// # Panics
    ///
    /// Panics if `out_k_bits.len() != msg_bits.len() + self.degree()`, before
    /// mutating `out_k_bits`.
    #[track_caller]
    pub fn append_into(&self, msg_bits: &[u8], out_k_bits: &mut [u8]) -> Result<(), Error> {
        let r = self.degree();
        assert!(
            out_k_bits.len() >= r && out_k_bits.len() - r == msg_bits.len(),
            "Crc::append_into: output length {} does not match msg length {} + degree {r}",
            out_k_bits.len(),
            msg_bits.len()
        );
        let crc = self.compute(msg_bits)?;
        let (msg_dst, parity_dst) = out_k_bits.split_at_mut(msg_bits.len());
        msg_dst.copy_from_slice(msg_bits);
        for (s, slot) in parity_dst.iter_mut().enumerate() {
            *slot = ((crc >> (r - 1 - s)) & 1) as u8;
        }
        Ok(())
    }

    /// Verifies that the trailing `degree()` bits of `k_bits` match the CRC
    /// computed on `k_bits[..k_bits.len() - self.degree()]`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBit`] if any byte in `k_bits` exceeds `1`.
    ///
    /// # Panics
    ///
    /// Panics if `k_bits.len() < self.degree()`.
    #[track_caller]
    pub fn verify(&self, k_bits: &[u8]) -> Result<bool, Error> {
        let r = self.degree();
        assert!(
            k_bits.len() >= r,
            "Crc::verify: coded length {} is smaller than CRC degree {r}",
            k_bits.len()
        );
        let (msg, parity) = k_bits.split_at(k_bits.len() - r);
        let expected = self.compute(msg)?;
        let mut received = 0u32;
        for (offset, &bit) in parity.iter().enumerate() {
            if bit > 1 {
                return Err(Error::InvalidBit {
                    index: msg.len() + offset,
                    value: bit,
                });
            }
            received = (received << 1) | u32::from(bit);
        }
        Ok(received == expected)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{vec, vec::Vec};

    /// Independent polynomial long division over `GF(2)[D]` for test verification.
    fn poly_long_div_crc(crc: Crc, msg: &[u8]) -> u32 {
        let r = crc.degree();
        let prefix_len = if crc.prefix_ones() { r } else { 0 };
        let total = prefix_len + msg.len() + r;
        let mut work = vec![0u8; total];
        work[..prefix_len].fill(1);
        work[prefix_len..prefix_len + msg.len()].copy_from_slice(msg);

        let poly = crc.polynomial();
        for i in 0..(prefix_len + msg.len()) {
            if work[i] == 1 {
                for b in 0..=r {
                    let coeff = ((poly >> (r - b)) & 1) as u8;
                    work[i + b] ^= coeff;
                }
            }
        }

        let mut rem = 0u32;
        for &bit in &work[prefix_len + msg.len()..] {
            rem = (rem << 1) | u32::from(bit);
        }
        rem ^ crc.xor_mask()
    }

    #[test]
    fn custom_crc_validation_and_standards() {
        assert_eq!(
            Crc::custom(0, 1, false, 0),
            Err(Error::InvalidCrc { degree: 0 })
        );
        assert_eq!(
            Crc::custom(33, 1, false, 0),
            Err(Error::InvalidCrc { degree: 33 })
        );
        assert_eq!(
            Crc::custom(6, 0x21, false, 0),
            Err(Error::InvalidCrc { degree: 6 })
        );
        assert_eq!(
            Crc::custom(6, 0x161, false, 0),
            Err(Error::InvalidCrc { degree: 6 })
        );
        assert_eq!(
            Crc::custom(6, 0x60, false, 0),
            Err(Error::InvalidCrc { degree: 6 })
        );

        let c1 = Crc::custom(1, 0b11, false, 0xFF).unwrap();
        assert_eq!(c1.degree(), 1);
        assert_eq!(c1.xor_mask(), 1);
        assert_eq!(c1.compute(&[1, 0, 1, 1]).unwrap(), 1 ^ 1);

        let c32 = Crc::custom(32, 0x1_04C1_1DB7, false, 0xDEAD_BEEF).unwrap();
        assert_eq!(c32.degree(), 32);
        assert_eq!(c32.polynomial(), 0x1_04C1_1DB7);
        let msg = [1u8, 0, 1, 1, 0, 0, 1, 0, 1];
        assert_eq!(c32.compute(&msg).unwrap(), poly_long_div_crc(c32, &msg));
        let long_msg: Vec<u8> = (0..45).map(|i| ((i * 7 + 3) & 1) as u8).collect();
        assert_eq!(
            c32.compute(&long_msg).unwrap(),
            poly_long_div_crc(c32, &long_msg)
        );
        let mut bad_long = long_msg;
        bad_long[17] = 5;
        assert_eq!(
            c32.compute(&bad_long),
            Err(Error::InvalidBit {
                index: 17,
                value: 5
            })
        );
        // Custom polynomial with prefix_ones = true and degree < 8.
        let c5 = Crc::custom(5, 0b10_0101, true, 0x1A).unwrap();
        let m5: Vec<u8> = (0..37).map(|i| ((i * 3 + 1) & 1) as u8).collect();
        assert_eq!(c5.compute(&m5).unwrap(), poly_long_div_crc(c5, &m5));

        assert_eq!(Crc::crc24c().polynomial(), 0x1B2_B117);
        assert_eq!(Crc::crc11().polynomial(), 0xE21);
        assert_eq!(Crc::crc6().polynomial(), 0x61);
        assert_eq!(Crc::crc16_ccitt().polynomial(), 0x1_1021);
        assert_eq!(Crc::crc8().polynomial(), 0x107);
    }

    #[test]
    fn crc24c_dci_prefix_ones_and_rnti_masking() {
        let rnti = 0xA53Cu16;
        let base = Crc::crc24c();
        let dci = Crc::crc24c_dci(rnti);
        let msg = [1u8, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0];

        // Explicit 24-one prefix followed by msg must match DCI modulo RNTI tail mask.
        let mut prefixed = vec![1u8; 24];
        prefixed.extend_from_slice(&msg);
        let expected = base.compute(&prefixed).unwrap() ^ u32::from(rnti);
        assert_eq!(dci.compute(&msg).unwrap(), expected);
        assert_eq!(dci.compute(&msg).unwrap(), poly_long_div_crc(dci, &msg));

        // Check short messages (< r), including empty message.
        for short_len in [0usize, 1, 7, 23, 24, 48] {
            let short = vec![1u8; short_len];
            let mut full = vec![1u8; 24];
            full.extend_from_slice(&short);
            assert_eq!(
                dci.compute(&short).unwrap(),
                base.compute(&full).unwrap() ^ u32::from(rnti)
            );
            let mut k_bits = vec![0u8; short_len + 24];
            dci.append_into(&short, &mut k_bits).unwrap();
            assert!(dci.verify(&k_bits).unwrap());
            // Any 1-bit flip fails verification; wrong RNTI fails verification.
            for flip in 0..k_bits.len() {
                k_bits[flip] ^= 1;
                assert!(!dci.verify(&k_bits).unwrap());
                k_bits[flip] ^= 1;
            }
            assert!(!Crc::crc24c_dci(rnti ^ 1).verify(&k_bits).unwrap());
        }
    }

    #[test]
    fn all_standard_crcs_match_long_division_and_reject_invalid_bits() {
        let specs = [
            Crc::crc24c(),
            Crc::crc24c_dci(0x1234),
            Crc::crc11(),
            Crc::crc6(),
            Crc::crc16_ccitt(),
            Crc::crc8(),
        ];
        let msg = [0u8, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0];
        for crc in specs {
            assert_eq!(crc.compute(&msg).unwrap(), poly_long_div_crc(crc, &msg));
            let mut k_bits = vec![0u8; msg.len() + crc.degree()];
            crc.append_into(&msg, &mut k_bits).unwrap();
            assert!(crc.verify(&k_bits).unwrap());

            // Non-binary byte in parity tail returns InvalidBit.
            let bad_idx = k_bits.len() - 1;
            k_bits[bad_idx] = 2;
            assert_eq!(
                crc.verify(&k_bits),
                Err(Error::InvalidBit {
                    index: bad_idx,
                    value: 2
                })
            );
        }

        // Output slice untouched on InvalidBit error.
        let mut out = vec![7u8; 2 + 6];
        assert_eq!(
            Crc::crc6().append_into(&[0, 2], &mut out),
            Err(Error::InvalidBit { index: 1, value: 2 })
        );
        assert_eq!(out, vec![7u8; 8]);

        // Test every standard CRC on long messages spanning multiple 8-bit chunks + remainders.
        for len in [0usize, 1, 7, 8, 9, 15, 16, 23, 64, 140, 359] {
            let long: Vec<u8> = (0..len).map(|i| ((i * 11 + 5) % 3 == 0) as u8).collect();
            for crc in specs {
                assert_eq!(
                    crc.compute(&long).unwrap(),
                    poly_long_div_crc(crc, &long),
                    "len={len} deg={}",
                    crc.degree()
                );
            }
        }
    }

    #[test]
    #[should_panic(
        expected = "Crc::append_into: output length 7 does not match msg length 2 + degree 6"
    )]
    fn append_panics_on_wrong_output_length() {
        let mut out = [0u8; 7];
        let _ = Crc::crc6().append_into(&[0, 1], &mut out);
    }

    #[test]
    #[should_panic(expected = "Crc::verify: coded length 5 is smaller than CRC degree 6")]
    fn verify_panics_on_short_slice() {
        let _ = Crc::crc6().verify(&[0; 5]);
    }
}
