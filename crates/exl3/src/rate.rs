//! The number of bits per value of a linear layer.

use std::fmt::{self, Display, Formatter};

/// The bits that each value of a linear layer adds to its ring: 1 to 8, or 1.5, 2.5 or 3.5. With a half, the places
/// add the number below it and the number above it in turn, first the one below.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rate {
    whole: u8,
    half: bool,
}

impl Rate {
    /// The rate at which a ring of 256 values takes `words` values of 16 bits, the last size of a `trellis` tensor.
    /// `None` if the format has no such rate.
    pub fn from_tile_words(words: usize) -> Option<Self> {
        let (whole, rest) = (words / 16, words % 16);
        let whole = u8::try_from(whole).ok()?;
        match rest {
            0 if (1..=8).contains(&whole) => Some(Self { whole, half: false }),
            8 if (1..=3).contains(&whole) => Some(Self { whole, half: true }),
            _ => None,
        }
    }

    /// The number of values of 16 bits that a ring of 256 values takes.
    pub fn tile_words(self) -> usize {
        16 * usize::from(self.whole) + if self.half { 8 } else { 0 }
    }

    /// The bits per value.
    pub fn bits(self) -> f32 {
        f32::from(self.whole) + if self.half { 0.5 } else { 0.0 }
    }

    /// The number of bits of a ring up to the end of those of `place`.
    pub(crate) fn end(self, place: usize) -> usize {
        let places = place + 1;
        usize::from(self.whole) * places + if self.half { places / 2 } else { 0 }
    }
}

impl Display for Rate {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Display::fmt(&self.bits(), f)
    }
}

#[cfg(test)]
mod tests {
    use super::Rate;

    #[test]
    fn the_rates_of_the_format_and_no_others() {
        let found: Vec<(usize, String)> = (0..=300)
            .filter_map(|words| Some((words, Rate::from_tile_words(words)?.to_string())))
            .collect();
        let expected = [
            (16, "1"),
            (24, "1.5"),
            (32, "2"),
            (40, "2.5"),
            (48, "3"),
            (56, "3.5"),
            (64, "4"),
            (80, "5"),
            (96, "6"),
            (112, "7"),
            (128, "8"),
        ];
        assert_eq!(found, expected.map(|(words, rate)| (words, rate.to_owned())));
        assert_eq!(Rate::from_tile_words(usize::MAX - 15), None);
    }

    #[test]
    fn a_ring_ends_with_the_bits_of_its_last_place() {
        for words in [16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128] {
            let rate = Rate::from_tile_words(words).unwrap();
            assert_eq!(rate.tile_words(), words);
            assert_eq!(rate.end(255), 16 * words, "{rate}");
        }
        // 2 bits, then 3.
        let rate = Rate::from_tile_words(40).unwrap();
        assert_eq!([0, 1, 2, 3].map(|place| rate.end(place)), [2, 5, 7, 10]);
    }
}
