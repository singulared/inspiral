//! Runs Qwen4-35B-A3B from an EXL3 pack on the GPU.
//!
//! ```text
//! inspiral-qwen4-gpu write PACK [--chat] [--tokens N] < PROMPT
//! inspiral-qwen4-gpu compare PACK TEXT [--tokens N]
//! inspiral-qwen4-gpu time PACK TEXT [--prompt N] [--tokens N]
//! ```
//!
//! `PACK` is the directory of the pack, with the vocabulary file `tiktoken.model`. `TEXT` is a file in UTF-8.
//!
//! - `write` goes on with the text of the standard input, and writes up to `N` tokens (1,024) to the standard output.
//!   It takes the likeliest token each time. With `--chat` the input is a question to the model, in its chat format
//!   with the default effort. The model thinks before it answers, and its thoughts count as tokens too.
//! - `compare` runs the first `N` tokens (4,096) of `TEXT` on the GPU and on the CPU reference, and says how far the
//!   two are from each other: for the whole text in chunks, and for its second half one token at a time.
//! - `time` measures how long the GPU takes for a prompt, the first tokens of `TEXT` (2,048), and then for `N` more
//!   tokens (256), one at a time. It does both twice: the first time, rows of the n-gram table can come from the disk.
//!
//! The first start on a machine measures which products of hipBLASLt are the fastest there. The program keeps the
//! choices in `inspiral/hipblaslt.tsv` in the user's cache directory (`XDG_CACHE_HOME`, or `.cache` in the home), and
//! measures again for another version of the library. Other choices round differently, so a prompt can then give
//! another text.

mod args;
mod compare;
mod time;
mod write;

use std::error::Error;
use std::ffi::OsString;
use std::fmt::Display;
use std::io::{self, Write, stdout};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::{env, fs};

use inspiral_qwen4::checkpoint::CheckpointSource;
use inspiral_qwen4_gpu::model::{Model, Text};
use inspiral_qwen4_gpu::states::MOST_CELLS;
use inspiral_runtime::backend::{Backend, ExecOpts};
use inspiral_tokenizer::{Tokenizer, qwen4};

use crate::args::{Command, USAGE};

/// The result of a command. Its errors are only shown.
type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn main() -> ExitCode {
    let command = match Command::parse(env::args_os().skip(1)) {
        Ok(command) => command,
        Err(error) => {
            eprintln!("{error}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let done = match &command {
        Command::Write { pack, chat, tokens } => write::write(pack, *chat, *tokens),
        Command::Compare { pack, text, tokens } => compare::compare(pack, text, *tokens),
        Command::Time {
            pack,
            text,
            prompt,
            tokens,
        } => time::time(pack, text, *prompt, *tokens),
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

/// A pack: its tokenizer, and the source of its tensors.
struct Pack {
    tokenizer: Tokenizer,
    source: CheckpointSource,
}

impl Pack {
    fn open(directory: &Path) -> Result<Self> {
        let source = CheckpointSource::open(directory).map_err(|error| in_file(directory, &error))?;
        let file = directory.join("tiktoken.model");
        let vocabulary = fs::read_to_string(&file).map_err(|error| in_file(&file, &error))?;
        let tokenizer = qwen4::tokenizer(&vocabulary).map_err(|error| in_file(&file, &error))?;
        let (ids, rows) = (tokenizer.vocab_size(), source.config().vocabulary());
        if ids != rows {
            return Err(in_file(&file, &format!("{ids} tokens, and the model has {rows}")).into());
        }
        Ok(Self { tokenizer, source })
    }

    /// Puts the model on the device of `be`.
    fn load(&self, be: Backend) -> Result<Model> {
        let tuning = tuning_file(env::var_os("XDG_CACHE_HOME"), env::var_os("HOME"))?;
        if let Some(directory) = tuning.parent() {
            fs::create_dir_all(directory).map_err(|error| in_file(directory, &error))?;
        }
        Ok(Model::load(be, &self.source, &tuning)?)
    }

    /// The first `tokens` tokens of the file `path`.
    fn ids(&self, path: &Path, tokens: usize) -> Result<Vec<i64>> {
        let text = fs::read_to_string(path).map_err(|error| in_file(path, &error))?;
        let mut ids = self.tokenizer.encode_text(&text)?;
        if ids.len() < tokens {
            return Err(in_file(path, &format!("{} tokens, and {tokens} are needed", ids.len())).into());
        }
        ids.truncate(tokens);
        Ok(ids.into_iter().map(i64::from).collect())
    }
}

/// The GPU, without which no command does anything.
fn gpu() -> Result<Backend> {
    Ok(Backend::new(true, ExecOpts::default())?)
}

/// The tokens of a prompt and of what follows it, if one text can have as many. Known before the model is loaded.
fn together(prompt: usize, more: usize) -> std::result::Result<usize, String> {
    let tokens = prompt.checked_add(more).filter(|&tokens| tokens <= MOST_CELLS);
    tokens.ok_or_else(|| format!("{prompt} tokens and {more} more: a text has at most {MOST_CELLS}"))
}

/// An empty text with room for `tokens` tokens.
fn text(model: &Model, tokens: usize) -> Result<Text> {
    Ok(model.text(whole_blocks(tokens, model.graph().states().tokens_per_block()))?)
}

/// The tokens of the whole blocks that `tokens` tokens begin.
fn whole_blocks(tokens: usize, block: usize) -> usize {
    tokens.next_multiple_of(block)
}

/// Writes a line to the standard output. `println!` would panic where nobody reads it any more.
fn say(line: &str) -> Result<()> {
    Ok(writeln!(stdout(), "{line}").map_err(|error| output(&error))?)
}

/// The text of an error of the standard output.
fn output(error: &io::Error) -> String {
    format!("the standard output: {error}")
}

/// The file with the choices of hipBLASLt's tuning, from the values of `XDG_CACHE_HOME` and `HOME`.
fn tuning_file(cache: Option<OsString>, home: Option<OsString>) -> std::result::Result<PathBuf, String> {
    // The specification of these directories has a relative path ignored.
    let given = |path: Option<OsString>| path.map(PathBuf::from).filter(|path| path.is_absolute());
    let cache = given(cache).or_else(|| Some(given(home)?.join(".cache")));
    let cache = cache.ok_or("neither XDG_CACHE_HOME nor HOME names a directory for the tuning file")?;
    Ok(cache.join("inspiral").join("hipblaslt.tsv"))
}

/// The text of an error about the file or the directory `path`.
fn in_file(path: &Path, error: &dyn Display) -> String {
    format!("{}: {error}", path.display())
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::path::PathBuf;

    use super::{MOST_CELLS, together, tuning_file, whole_blocks};

    #[test]
    fn a_text_has_whole_blocks_and_a_limit() {
        assert_eq!([1, 4, 5, 2050].map(|tokens| whole_blocks(tokens, 4)), [4, 4, 8, 2052]);
        assert_eq!(together(5, 7), Ok(12));
        assert_eq!(together(5, MOST_CELLS - 5), Ok(MOST_CELLS));
        for more in [MOST_CELLS - 4, usize::MAX - 5, usize::MAX] {
            assert!(together(5, more).is_err(), "{more}");
        }
    }

    #[test]
    fn the_tuning_file_is_in_the_cache_directory() {
        let file = |cache: Option<&str>, home: Option<&str>| {
            tuning_file(cache.map(OsString::from), home.map(OsString::from)).ok()
        };
        let in_cache = Some(PathBuf::from("/c/inspiral/hipblaslt.tsv"));
        let in_home = Some(PathBuf::from("/h/.cache/inspiral/hipblaslt.tsv"));
        assert_eq!(file(Some("/c"), Some("/h")), in_cache);
        assert_eq!(file(Some("/c"), None), in_cache);
        for cache in [None, Some(""), Some("c")] {
            assert_eq!(file(cache, Some("/h")), in_home, "{cache:?}");
            assert_eq!(file(cache, None), None, "{cache:?}");
            assert_eq!(file(cache, Some("")), None, "{cache:?}");
        }
    }
}
