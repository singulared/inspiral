//! The arguments.

use std::ffi::OsString;
use std::path::PathBuf;

/// How the program is called.
pub const USAGE: &str = "usage: inspiral-mix PACK OUT --low EXPERTS --high EXPERTS --raise TABLE";

/// The arguments of the program.
#[derive(Debug, PartialEq)]
pub struct Args {
    /// The directory of the pack that all but the experts come from.
    pub pack: PathBuf,
    /// The directory of the new pack.
    pub out: PathBuf,
    /// The file with the experts that are not raised.
    pub low: PathBuf,
    /// The file with the raised experts.
    pub high: PathBuf,
    /// The file with the table of the raised experts.
    pub raise: PathBuf,
}

impl Args {
    /// Reads the arguments that follow the name of the program.
    pub fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Self, String> {
        let mut paths = Vec::new();
        let (mut low, mut high, mut raise) = (None, None, None);
        let mut args = args.into_iter();
        while let Some(arg) = args.next() {
            let option = match arg.to_str() {
                Some("--low") => &mut low,
                Some("--high") => &mut high,
                Some("--raise") => &mut raise,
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
        let [pack, out] =
            <[PathBuf; 2]>::try_from(paths).map_err(|paths| format!("expected 2 paths, found {}", paths.len()))?;
        let needed = |option: Option<PathBuf>, name: &str| option.ok_or_else(|| format!("`{name}` is missing"));
        Ok(Self {
            pack,
            out,
            low: needed(low, "--low")?,
            high: needed(high, "--high")?,
            raise: needed(raise, "--raise")?,
        })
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
            out: PathBuf::from("out"),
            low: PathBuf::from("two"),
            high: PathBuf::from("three"),
            raise: PathBuf::from("table"),
        };
        for args in [
            "pack out --low two --high three --raise table",
            "--raise table pack --high three --low two out",
        ] {
            assert_eq!(parse(args).as_ref(), Ok(&expected), "{args}");
        }
    }

    #[test]
    fn refuses_what_it_does_not_know() {
        for (args, expected) in [
            ("pack --low a --high b --raise c", "expected 2 paths, found 1"),
            ("pack out more --low a --high b --raise c", "expected 2 paths, found 3"),
            ("pack out --keep x", "there is no option `--keep`"),
            ("pack out --low", "--low needs a file"),
            ("pack out --low --high b", "--low needs a file"),
            ("pack out --high a --high b", "--high is given twice"),
            ("pack out --high b --raise c", "`--low` is missing"),
            ("pack out --low a --raise c", "`--high` is missing"),
            ("pack out --low a --high b", "`--raise` is missing"),
        ] {
            assert_eq!(parse(args), Err(expected.to_owned()), "{args}");
        }
    }
}
