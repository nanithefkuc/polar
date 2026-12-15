use crate::error::Error;
use fgf::Elem;
use linear_code::code::Gf1;

#[inline]
pub(crate) fn validate_bits_slice(bits: &[u8]) -> Result<(), Error> {
    for (index, &value) in bits.iter().enumerate() {
        if value > 1 {
            return Err(Error::InvalidBit { index, value });
        }
    }
    Ok(())
}

/// Converts canonical unpacked binary bytes (`0 | 1`) into typed `Elem<Gf1>` symbols.
///
/// Validates every element of `bits` before mutating `out`, so an
/// [`Error::InvalidBit`] failure leaves `out` unchanged.
///
/// # Errors
///
/// Returns [`Error::InvalidBit`] if any byte in `bits` is greater than `1`.
///
/// # Panics
///
/// Panics if `bits.len() != out.len()`.
#[track_caller]
pub fn bits_to_word_into(bits: &[u8], out: &mut [Elem<Gf1>]) -> Result<(), Error> {
    assert_eq!(
        bits.len(),
        out.len(),
        "bits_to_word_into: bits length {} does not match out length {}",
        bits.len(),
        out.len()
    );
    validate_bits_slice(bits)?;
    for (dst, &b) in out.iter_mut().zip(bits) {
        *dst = if b == 0 {
            Elem::<Gf1>::ZERO
        } else {
            Elem::<Gf1>::ONE
        };
    }
    Ok(())
}

/// Converts typed `Elem<Gf1>` symbols into canonical unpacked binary bytes (`0 | 1`).
///
/// # Panics
///
/// Panics if `word.len() != out.len()`.
#[track_caller]
pub fn word_to_bits_into(word: &[Elem<Gf1>], out: &mut [u8]) {
    assert_eq!(
        word.len(),
        out.len(),
        "word_to_bits_into: word length {} does not match out length {}",
        word.len(),
        out.len()
    );
    for (dst, &sym) in out.iter_mut().zip(word) {
        *dst = u8::from(!sym.is_zero());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_bit_round_trips_and_validation() {
        let bits = [0u8, 1, 1, 0, 1, 0, 0, 1];
        let mut word = [Elem::<Gf1>::ZERO; 8];
        bits_to_word_into(&bits, &mut word).unwrap();
        let mut back = [0u8; 8];
        word_to_bits_into(&word, &mut back);
        assert_eq!(back, bits);

        let mut sentinel = [Elem::<Gf1>::ONE; 3];
        assert_eq!(
            bits_to_word_into(&[0, 2, 1], &mut sentinel),
            Err(Error::InvalidBit { index: 1, value: 2 })
        );
        assert_eq!(sentinel, [Elem::<Gf1>::ONE; 3]);

        let mut empty_word: [Elem<Gf1>; 0] = [];
        bits_to_word_into(&[], &mut empty_word).unwrap();
        let mut empty_bits: [u8; 0] = [];
        word_to_bits_into(&empty_word, &mut empty_bits);
    }

    #[test]
    #[should_panic(expected = "bits_to_word_into: bits length 2 does not match out length 3")]
    fn bits_to_word_panics_on_length_mismatch() {
        let mut out = [Elem::<Gf1>::ZERO; 3];
        let _ = bits_to_word_into(&[0, 1], &mut out);
    }

    #[test]
    #[should_panic(expected = "word_to_bits_into: word length 3 does not match out length 2")]
    fn word_to_bits_panics_on_length_mismatch() {
        let mut out = [0u8; 2];
        word_to_bits_into(&[Elem::<Gf1>::ZERO; 3], &mut out);
    }
}
