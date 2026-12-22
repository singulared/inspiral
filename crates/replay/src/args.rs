//! The arguments and the sequences.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::fmt::{self, Formatter};
use std::fs;
use std::path::{Path, PathBuf};

use serde::de::{DeserializeOwned, MapAccess, Visitor};
use serde::{Deserialize, Deserializer};

/// How the program is called.
pub const USAGE: &str = "usage: inspiral-replay PACK SEQUENCES OUT [--low EXPERTS [--keep TABLE] [--retry]]";

/// The arguments of the program.
#[derive(Debug, PartialEq)]
pub struct Args {
    /// The directory of the model.
    pub pack: PathBuf,
    /// The file with the sequences.
    pub sequences: PathBuf,
    /// The directory for the results.
    pub out: PathBuf,
    /// The file with the experts of the low precision.
    pub low: Option<PathBuf>,
    /// The file with the experts that stay those of the model.
    pub keep: Option<PathBuf>,
    /// Whether to compute the retry rows.
    pub retry: bool,
}

impl Args {
    /// Reads the arguments that follow the name of the program.
    pub fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Self, String> {
        let mut paths = Vec::new();
        let (mut low, mut keep, mut retry) = (None, None, false);
        let mut args = args.into_iter();
        while let Some(arg) = args.next() {
            let option = match arg.to_str() {
                Some("--retry") => {
                    retry = true;
                    continue;
                }
                Some("--low") => &mut low,
                Some("--keep") => &mut keep,
                Some(option) if option.starts_with("--") => return Err(format!("there is no option `{option}`")),
                _ => {
                    paths.push(PathBuf::from(arg));
                    continue;
                }
            };
            let value = args.next().filter(|value| !value.as_encoded_bytes().starts_with(b"--"));
            let value = value.ok_or_else(|| format!("{} needs a file", arg.display()))?;
            if option.replace(PathBuf::from(value)).is_some() {
                return Err(format!("{} is given twice", arg.display()));
            }
        }
        let [pack, sequences, out] =
            <[PathBuf; 3]>::try_from(paths).map_err(|paths| format!("expected 3 paths, found {}", paths.len()))?;
        if low.is_none() && (keep.is_some() || retry) {
            return Err("`--keep` and `--retry` need `--low`".to_owned());
        }
        Ok(Self {
            pack,
            sequences,
            out,
            low,
            keep,
            retry,
        })
    }
}

/// The JSON value in the file `path`.
pub fn json<T: DeserializeOwned>(path: &Path) -> Result<T, String> {
    let text = fs::read(path).map_err(|error| format!("{} could not be read: {error}", path.display()))?;
    serde_json::from_slice(&text).map_err(|error| format!("{} is not what it must be: {error}", path.display()))
}

/// The sequences in the file `path`, by name.
pub fn sequences(path: &Path, vocabulary: usize) -> Result<Vec<(String, Vec<i64>)>, String> {
    let wrong = |what: String| format!("{}: {what}", path.display());
    let Entries(sequences) = json(path)?;
    if sequences.is_empty() {
        return Err(wrong("there is no sequence".to_owned()));
    }
    let mut names = BTreeSet::new();
    for (name, ids) in &sequences {
        let plain = |byte: u8| byte.is_ascii_alphanumeric() || b"-_.".contains(&byte);
        if name.is_empty() || name.starts_with('.') || !name.bytes().all(plain) {
            return Err(wrong(format!(
                "the name `{name}` has other characters than letters, digits, `-`, `_` and `.`, or starts with `.`"
            )));
        }
        if !names.insert(name) {
            return Err(wrong(format!("there are two sequences `{name}`")));
        }
        if ids.is_empty() {
            return Err(wrong(format!("`{name}` has no tokens")));
        }
        let known = |&&id: &&i64| usize::try_from(id).is_ok_and(|id| id < vocabulary);
        if let Some(id) = ids.iter().find(|id| !known(id)) {
            return Err(wrong(format!("the token {id} of `{name}` is not in the vocabulary")));
        }
    }
    Ok(sequences)
}

/// The entries of a JSON object with token ids, in their order. A map would keep only the last of two entries with one
/// name.
struct Entries(Vec<(String, Vec<i64>)>);

impl<'de> Deserialize<'de> for Entries {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Each;

        impl<'de> Visitor<'de> for Each {
            type Value = Entries;

            fn expecting(&self, f: &mut Formatter<'_>) -> fmt::Result {
                write!(f, "an object with an array of token ids for each name")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Entries, A::Error> {
                let mut entries = Vec::new();
                while let Some(entry) = map.next_entry()? {
                    entries.push(entry);
                }
                Ok(Entries(entries))
            }
        }

        deserializer.deserialize_map(Each)
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::path::PathBuf;

    use super::Args;

    fn parse(args: &str) -> Result<Args, String> {
        Args::parse(args.split_whitespace().map(OsString::from))
    }

    #[test]
    fn takes_the_options_in_any_place() {
        let expected = Args {
            pack: PathBuf::from("pack"),
            sequences: PathBuf::from("ids"),
            out: PathBuf::from("out"),
            low: Some(PathBuf::from("low")),
            keep: Some(PathBuf::from("table")),
            retry: true,
        };
        assert_eq!(
            parse("pack ids out --low low --keep table --retry").as_ref(),
            Ok(&expected)
        );
        assert_eq!(
            parse("--retry pack --keep table ids --low low out").as_ref(),
            Ok(&expected)
        );
    }

    #[test]
    fn refuses_what_it_does_not_know() {
        for (args, expected) in [
            ("pack ids", "expected 3 paths, found 2"),
            ("pack ids out more", "expected 3 paths, found 4"),
            ("pack ids out --high x", "there is no option `--high`"),
            ("pack ids out --low", "--low needs a file"),
            ("pack ids out --low --retry", "--low needs a file"),
            ("pack ids out --low a --low b", "--low is given twice"),
            ("pack ids out --retry", "`--keep` and `--retry` need `--low`"),
            ("pack ids out --keep table", "`--keep` and `--retry` need `--low`"),
        ] {
            assert_eq!(parse(args), Err(expected.to_owned()), "{args}");
        }
    }
}
