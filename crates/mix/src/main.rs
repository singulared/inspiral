//! Writes an EXL3 pack of Qwen4 in which some experts have more bits than the others, from packs that are published.
//!
//! ```text
//! inspiral-mix PACK OUT --low EXPERTS --high EXPERTS --raise TABLE
//! ```
//!
//! `PACK` is the directory of a pack of the model. The experts of the new pack come from two other packs of the same model:
//! those that `TABLE` names from `--high`, and the others from `--low`. Each `EXPERTS` is a safetensors file or an index
//! that has the experts of all layers, and its other tensors are not looked at. `TABLE` is a JSON array that has, for
//! each layer, an array of the numbers of its experts. No tensor is changed: the program copies the bytes.
//!
//! The new pack is the directory `OUT`:
//!
//! - `model.safetensors` has all tensors but those of `ngram_embedding.safetensors`, in the order of their names. The
//!   vision tower and the MTP layer with its experts are those of `PACK`.
//! - `ngram_embedding.safetensors` is a symbolic link to that of `PACK`, because it is larger than all the rest. `cp -rL`
//!   makes a copy of the new pack that does not need `PACK`.
//! - The other files of `PACK` are copied. Hidden files and directories are left out, and `quantization_config.json` too:
//!   it lists the tensors of `PACK` with their sizes. The number of bits in `config.json` is that of `PACK` still, and
//!   nothing here reads it.
//!
//! Before sharing a pack, check the copied files for local notes or logs. The n-gram link reveals the absolute
//! path of its target. Share a standalone copy with the table included if the path should stay local.
//!
//! The reference reads such a pack as it reads any other ([`inspiral_qwen4::checkpoint`]). Do not expect it of other
//! programs.
//!
//! The pack is checked before a byte of it is written, and opened as the reference opens it after that. While the program
//! writes, the directory has the name `OUT.part`. The program does not write over a directory, and it removes the part
//! when it fails. Only a whole pack that cannot get the name `OUT` stays there: something has the name by then, or the file
//! system cannot rename without replacing. A program that is stopped leaves the part, and no other one starts until the
//! part is removed.

mod args;
mod pack;
mod write;

use std::collections::BTreeMap;
use std::env;
use std::error::Error;
use std::fmt::{self, Display, Formatter};
use std::path::Path;
use std::process::ExitCode;

use inspiral_exl3::Rate;
use inspiral_loader::Tensor;
use inspiral_qwen4::checkpoint::{CheckpointSource, ExpertSource, TABLES, check, expert_of};
use inspiral_qwen4::config::Layout;
use inspiral_qwen4::expert_table::ExpertTable;

use crate::args::{Args, USAGE};
use crate::pack::NewPack;
use crate::write::Stored;

fn main() -> ExitCode {
    let args = match Args::parse(env::args_os().skip(1)) {
        Ok(args) => args,
        Err(error) => {
            eprintln!("{error}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match mix(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn mix(args: &Args) -> Result<(), Box<dyn Error>> {
    let source = CheckpointSource::open(&args.pack).map_err(|error| in_file(&args.pack, &error))?;
    let config = source.config();
    if config.layout() != Layout::Exl3 {
        return Err(in_file(&args.pack, &"this is not a pack in the EXL3 format").into());
    }
    let experts = |path: &Path| ExpertSource::open(path, config).map_err(|error| in_file(path, &error));
    let (low, high) = (experts(&args.low)?, experts(&args.high)?);
    let raise = ExpertTable::read(&args.raise, config)?;
    // The experts of a larger model can have the names and the shapes of those of this one, and be others.
    for (path, experts) in [(&args.low, &low), (&args.high, &high)] {
        let has = |(layer, expert)| layer < config.layers().len() && expert < config.experts();
        let mut names = experts.checkpoint().tensors().map(|(name, _)| name);
        if let Some(name) = names.find(|name| expert_of(name).is_some_and(|expert| !has(expert))) {
            return Err(in_file(path, &format!("`{name}` is of an expert that the model does not have")).into());
        }
    }

    // The n-gram tables stay in their file, which the new pack links to.
    let checkpoint = source.checkpoint();
    let linked = |tensor: &Tensor| {
        let file = checkpoint.path(tensor).and_then(Path::file_name);
        file.is_some_and(|file| file == TABLES)
    };
    let mut names = checkpoint.tensors().filter(|(_, tensor)| linked(tensor));
    if let Some((name, _)) = names.find(|(name, _)| expert_of(name).is_some()) {
        return Err(in_file(
            &args.pack,
            &format!("`{name}` is in {TABLES}, which must not have experts"),
        )
        .into());
    }

    // Each expert has the tensors of its own pack, whose names can be others than those in `PACK`: a matrix is quantized
    // or it is not.
    let mut tensors = BTreeMap::new();
    let raised = |name: &str| expert_of(name).map(|(layer, expert)| raise.has(layer, expert));
    for (checkpoint, takes) in [
        (source.checkpoint(), None),
        (low.checkpoint(), Some(false)),
        (high.checkpoint(), Some(true)),
    ] {
        let of_it = checkpoint.tensors().filter(|(name, _)| raised(name) == takes);
        tensors.extend(of_it.map(|(name, tensor)| (name, Stored { checkpoint, tensor })));
    }
    let shapes = tensors.iter();
    check(
        config,
        shapes.map(|(&name, stored)| (name, stored.tensor.dtype(), stored.tensor.shape())),
    )
    .map_err(|error| format!("the packs do not make one pack: {error}"))?;

    let bits = Bits::of(tensors.iter().map(|(&name, stored)| (name, stored.tensor)));
    let all = config.layers().len() * config.experts();
    eprintln!("{} of {all} experts are from {}", raise.len(), args.high.display());
    eprintln!("matrices of the experts by their bits: {bits}");

    let out = NewPack::take(&args.out)?;
    // `linked` is false for the tensors of the other checkpoints: they have no path in this one.
    tensors.retain(|_, stored| !linked(stored.tensor));
    let shards = checkpoint.tensors().filter(|(_, tensor)| !linked(tensor));
    let out = out.take_others(&args.pack, shards.filter_map(|(_, tensor)| checkpoint.path(tensor)))?;
    let bytes = out.write(&tensors)?.check()?.finish()?;
    eprintln!("{} has {:.3} GB of tensors", args.out.display(), bytes as f64 / 1e9);
    Ok(())
}

/// The number of matrices of experts for each number of bits. A matrix that is not quantized is not in it.
struct Bits(BTreeMap<usize, usize>);

impl Bits {
    fn of<'a>(tensors: impl Iterator<Item = (&'a str, &'a Tensor)>) -> Self {
        let mut bits = BTreeMap::new();
        for (name, tensor) in tensors {
            if expert_of(name).is_some() && name.ends_with(".trellis") {
                *bits.entry(tensor.shape()[2]).or_default() += 1;
            }
        }
        Self(bits)
    }
}

impl Display for Bits {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        for (index, (&words, matrices)) in self.0.iter().enumerate() {
            let rate = Rate::from_tile_words(words).expect("the tensors were checked");
            let comma = if index == 0 { "" } else { ", " };
            write!(f, "{comma}{matrices} of {}", rate.bits())?;
        }
        Ok(())
    }
}

/// The text of an error about the file or the directory `path`.
fn in_file(path: &Path, error: &dyn Display) -> String {
    format!("{}: {error}", path.display())
}
