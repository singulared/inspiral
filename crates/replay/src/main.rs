//! Runs token sequences through the CPU reference of Qwen4 with experts of two precisions, and writes what each token
//! did.
//!
//! ```text
//! inspiral-replay PACK SEQUENCES OUT [--low EXPERTS [--keep TABLE] [--retry]]
//! ```
//!
//! `PACK` is the directory of a model. `SEQUENCES` is a JSON object that gives the token ids of each sequence by name.
//! All the sequences go through a layer before they go through the next one, so a run reads each layer once. The program
//! computes whole sequences: it has no cache between calls and does not choose tokens.
//!
//! With `--low`, the experts come from the safetensors file or index `EXPERTS`: the experts of the same model with fewer
//! bits. All other tensors are those of `PACK`. `--keep` names the experts that stay those of `PACK`: `TABLE` is a JSON
//! array that has, for each layer, an array of the numbers of its experts. With `--retry`, the program also computes each
//! token with all its experts from `PACK`, on the state that the tokens before it left with the other experts
//! ([`inspiral_qwen4::model`]).
//!
//! For each sequence it writes `OUT/NAME.safetensors`, with `n` tokens, `l` layers and `k` experts for a token. The
//! program reserves each name with an empty `.part` file before the run. After the last layer it writes each result
//! to its part and renames the completed file. An interruption during writing can leave data in a part.
//!
//! Treat both completed files and parts like the input text. The token IDs can be decoded with the tokenizer.
//!
//! | Tensor          | Type and shape     | Contents                                                                 |
//! | --------------- | ------------------ | ------------------------------------------------------------------------ |
//! | `tokens`        | `I64 [n]`          | the token ids                                                            |
//! | `vectors`       | `F32 [n, hidden]`  | the vectors that the output head reads                                   |
//! | `retry_vectors` | `F32 [n, hidden]`  | those of the retry rows, with `--retry`                                  |
//! | `experts`       | `U16 [n, l, k]`    | the experts that the router chose                                        |
//! | `weights`       | `F32 [n, l, k]`    | the router's weights for them                                            |
//! | `change`        | `F32 [n, l, k]`    | with `--low`: the norm of the difference between the outputs of the two experts for the same input, without the router's weight |
//!
//! `experts`, `weights` and `change` are those of the main rows. In a retry row the router can choose other experts, and
//! the files do not have them.

mod args;
mod experts;
mod output;

use std::error::Error;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;
use std::{env, fs};

use inspiral_qwen4::checkpoint::{CheckpointSource, ExpertSource};
use inspiral_qwen4::expert_table::ExpertTable;
use inspiral_qwen4::model::{Layer, Place, vectors, vectors_with_retry};
use ndarray::ArrayView2;

use crate::args::{Args, USAGE};
use crate::experts::Experts;
use crate::output::{OutputFile, Replayed};

fn main() -> ExitCode {
    let args = match Args::parse(env::args_os().skip(1)) {
        Ok(args) => args,
        Err(error) => {
            eprintln!("{error}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match replay(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn replay(args: &Args) -> Result<(), Box<dyn Error>> {
    // A run is long, so everything that can be wrong with the arguments is found before it.
    let mut source = CheckpointSource::open(&args.pack).map_err(|error| in_file(&args.pack, &error))?;
    let config = source.config().clone();
    let sequences = args::sequences(&args.sequences, config.vocabulary())?;
    let low = match &args.low {
        Some(path) => Some(ExpertSource::open(path, &config).map_err(|error| in_file(path, &error))?),
        None => None,
    };
    let keep = match &args.keep {
        Some(path) => ExpertTable::read(path, &config)?,
        None => ExpertTable::empty(&config),
    };
    fs::create_dir_all(&args.out).map_err(|error| in_file(&args.out, &error))?;
    let files: Result<Vec<_>, _> = sequences
        .iter()
        .map(|(name, _)| OutputFile::take(&args.out, name))
        .collect();
    let files = files?;

    let start = Instant::now();
    let tokens: Vec<&[i64]> = sequences.iter().map(|(_, tokens)| tokens.as_slice()).collect();
    let mut experts = Experts::new(low, keep, &tokens, &config);
    let mut done = None;
    let mut each = |place: Place, layer: &Layer<_>, x: ArrayView2<'_, f32>| {
        let output = experts.output(place, layer, x)?;
        if done != Some(place.layer) {
            eprintln!("layer {} at {:.1} s", place.layer, start.elapsed().as_secs_f64());
            done = Some(place.layer);
        }
        Ok(output)
    };
    let vectors: Vec<_> = if args.retry {
        let vectors = vectors_with_retry(&mut source, &tokens, &mut each)?;
        vectors.into_iter().map(|[main, retry]| (main, Some(retry))).collect()
    } else {
        let vectors = vectors(&mut source, &tokens, &mut each)?;
        vectors.into_iter().map(|main| (main, None)).collect()
    };

    let results = tokens.iter().zip(vectors).zip(experts.into_routed());
    let mut errors = Vec::new();
    for (file, ((tokens, (vectors, retry_vectors)), routed)) in files.into_iter().zip(results) {
        let replayed = Replayed {
            tokens,
            vectors,
            retry_vectors,
            routed,
        };
        // The results of the other sequences are written all the same.
        errors.extend(file.write(&replayed).err());
    }
    if !errors.is_empty() {
        return Err(errors.join("\n").into());
    }
    eprintln!("done at {:.1} s", start.elapsed().as_secs_f64());
    Ok(())
}

/// The text of an error about the file or the directory `path`.
fn in_file(path: &Path, error: &dyn Error) -> String {
    format!("{}: {error}", path.display())
}
