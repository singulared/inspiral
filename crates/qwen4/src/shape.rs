//! The shape check of the constructors of Gated DeltaNet, the sparse attention and the mixture of experts, and of
//! the check of a checkpoint's tensors. The other components compare their shapes exactly.
//!
//! A constructor reads some sizes from its parameters and checks the other parameters against them. A size that a
//! parameter gives is `None` in its own expected shape, so a size of 0 read from one parameter is still checked
//! against the others, as 0.

use std::fmt::{self, Display, Formatter};

/// Whether `found` has the rank of `expected` and its sizes. A `None` in `expected` accepts any size.
pub fn fits(found: &[usize], expected: &[Option<usize>]) -> bool {
    found.len() == expected.len()
        && found
            .iter()
            .zip(expected)
            .all(|(&found, &expected)| expected.is_none_or(|expected| expected == found))
}

/// An expected shape as an error prints it, with `_` for a size that any value satisfies: `[2, _, 3]`.
pub struct Expected<'a>(pub &'a [Option<usize>]);

impl Display for Expected<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str("[")?;
        for (i, size) in self.0.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            match size {
                Some(size) => write!(f, "{size}")?,
                None => f.write_str("_")?,
            }
        }
        f.write_str("]")
    }
}

#[cfg(test)]
mod tests {
    use super::{Expected, fits};

    #[test]
    fn a_size_of_zero_is_checked_and_none_accepts_any() {
        assert!(fits(&[2, 0], &[Some(2), Some(0)]));
        assert!(!fits(&[2, 3], &[Some(2), Some(0)]));
        assert!(fits(&[2, 3], &[Some(2), None]));
        assert!(fits(&[2, 0], &[Some(2), None]));
        assert!(!fits(&[2], &[Some(2), None]));
        assert!(fits(&[], &[]));
    }

    #[test]
    fn prints_any_size_as_an_underscore() {
        assert_eq!(Expected(&[Some(2), None, Some(0)]).to_string(), "[2, _, 0]");
        assert_eq!(Expected(&[]).to_string(), "[]");
    }
}
