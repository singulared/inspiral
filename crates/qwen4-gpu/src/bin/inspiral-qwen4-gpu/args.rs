//! The arguments.

use std::ffi::OsString;
use std::path::PathBuf;

/// How the program is called.
pub const USAGE: &str = "\
usage: inspiral-qwen4-gpu write PACK [--chat] [--tokens N=1024] < PROMPT
       inspiral-qwen4-gpu compare PACK TEXT [--tokens N=4096]
       inspiral-qwen4-gpu time PACK TEXT [--prompt N=2048] [--tokens N=256]
PACK is the directory of an EXL3 pack of Qwen4-35B-A3B, and TEXT a file. Each N has its default.";

/// What the program does.
#[derive(Debug, PartialEq)]
pub enum Command {
    /// Writes the text that follows a prompt.
    Write {
        /// The directory of the pack.
        pack: PathBuf,
        /// Whether the prompt is a question in the chat format.
        chat: bool,
        /// The most tokens to write.
        tokens: usize,
    },
    /// Compares the GPU with the CPU reference.
    Compare {
        /// The directory of the pack.
        pack: PathBuf,
        /// The file with the text.
        text: PathBuf,
        /// The tokens of the text that run.
        tokens: usize,
    },
    /// Measures how long the GPU takes.
    Time {
        /// The directory of the pack.
        pack: PathBuf,
        /// The file with the text.
        text: PathBuf,
        /// The tokens of the prompt.
        prompt: usize,
        /// The tokens after it, one at a time.
        tokens: usize,
    },
}

impl Command {
    /// Reads the arguments that follow the name of the program.
    pub fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Self, String> {
        let mut args = args.into_iter();
        let name = args.next().ok_or("no command")?;
        let (mut paths, mut chat, mut prompt, mut tokens) = (Vec::new(), false, None, None);
        while let Some(arg) = args.next() {
            let number = match arg.to_str() {
                Some("--chat") => {
                    chat = true;
                    continue;
                }
                Some("--prompt") => &mut prompt,
                Some("--tokens") => &mut tokens,
                Some(option) if option.starts_with("--") => return Err(format!("there is no option `{option}`")),
                _ => {
                    paths.push(PathBuf::from(arg));
                    continue;
                }
            };
            let option = arg.display();
            let value = args.next().and_then(|value| value.to_str()?.parse().ok());
            let value = value.filter(|&value: &usize| value > 0);
            let value = value.ok_or_else(|| format!("{option} needs a number above 0"))?;
            if number.replace(value).is_some() {
                return Err(format!("{option} is given twice"));
            }
        }
        let command = match name.to_str() {
            Some("write") => {
                let [pack] = exactly(paths)?;
                Self::Write {
                    pack,
                    chat,
                    tokens: tokens.unwrap_or(1024),
                }
            }
            Some("compare") => {
                let [pack, text] = exactly(paths)?;
                Self::Compare {
                    pack,
                    text,
                    tokens: tokens.unwrap_or(4096),
                }
            }
            Some("time") => {
                let [pack, text] = exactly(paths)?;
                Self::Time {
                    pack,
                    text,
                    prompt: prompt.unwrap_or(2048),
                    tokens: tokens.unwrap_or(256),
                }
            }
            _ => return Err(format!("there is no command `{}`", name.display())),
        };
        match command {
            Self::Compare { .. } | Self::Time { .. } if chat => Err("`--chat` is for `write`".to_owned()),
            Self::Write { .. } | Self::Compare { .. } if prompt.is_some() => Err("`--prompt` is for `time`".to_owned()),
            // The second half has to have a token whose next one is known.
            Self::Compare { tokens: 0..4, .. } => Err("`compare` needs 4 tokens or more".to_owned()),
            _ => Ok(command),
        }
    }
}

/// The `N` paths of a command.
fn exactly<const N: usize>(paths: Vec<PathBuf>) -> Result<[PathBuf; N], String> {
    let found = paths.len();
    let s = if N == 1 { "" } else { "s" };
    paths
        .try_into()
        .map_err(|_| format!("expected {N} path{s}, found {found}"))
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;

    use super::Command;

    fn parse(args: &str) -> Result<Command, String> {
        Command::parse(args.split_whitespace().map(OsString::from))
    }

    #[test]
    fn each_command_has_its_numbers() {
        let write = |chat, tokens| Command::Write {
            pack: "pack".into(),
            chat,
            tokens,
        };
        assert_eq!(parse("write pack"), Ok(write(false, 1024)));
        assert_eq!(parse("write --tokens 7 pack --chat"), Ok(write(true, 7)));
        let compare = |tokens| Command::Compare {
            pack: "pack".into(),
            text: "text".into(),
            tokens,
        };
        assert_eq!(parse("compare pack text"), Ok(compare(4096)));
        assert_eq!(parse("compare pack --tokens 4 text"), Ok(compare(4)));
        let time = |prompt, tokens| Command::Time {
            pack: "pack".into(),
            text: "text".into(),
            prompt,
            tokens,
        };
        assert_eq!(parse("time pack text"), Ok(time(2048, 256)));
        assert_eq!(parse("time pack text --prompt 9 --tokens 1"), Ok(time(9, 1)));
    }

    #[test]
    fn refuses_what_it_does_not_know() {
        for (args, expected) in [
            ("", "no command"),
            ("read pack", "there is no command `read`"),
            ("write", "expected 1 path, found 0"),
            ("write pack text", "expected 1 path, found 2"),
            ("compare pack", "expected 2 paths, found 1"),
            ("time pack text more", "expected 2 paths, found 3"),
            ("write pack --cells 8", "there is no option `--cells`"),
            ("write pack --tokens", "--tokens needs a number above 0"),
            ("write pack --tokens 0", "--tokens needs a number above 0"),
            ("write pack --tokens -1", "--tokens needs a number above 0"),
            ("write pack --tokens --chat", "--tokens needs a number above 0"),
            ("write pack --tokens 1 --tokens 2", "--tokens is given twice"),
            ("write pack --prompt 1", "`--prompt` is for `time`"),
            ("compare pack text --prompt 1", "`--prompt` is for `time`"),
            ("compare pack text --chat", "`--chat` is for `write`"),
            ("time pack text --chat", "`--chat` is for `write`"),
            ("compare pack text --tokens 3", "`compare` needs 4 tokens or more"),
        ] {
            assert_eq!(parse(args), Err(expected.to_owned()), "{args}");
        }
    }
}
