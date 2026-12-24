//! The model read one layer at a time from a checkpoint in the layout of the published model (fixtures from
//! `oracle/sharded.py`), against transformers and against the same model in memory.

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use common::parts::{Tensors, parts};
use common::{assert_close, f32s, i64s, read};
use inspiral_loader::LoaderError;
use inspiral_qwen4::checkpoint::{CheckpointError, CheckpointSource, ExpertSource, SourceError};
use inspiral_qwen4::config::ConfigError;
use inspiral_qwen4::model::{LayerSource, Model, logits_at};
use inspiral_qwen4::ngram_embedding::NgramEmbeddingError;
use inspiral_qwen4::rows::Rows;
use ndarray::{Array, Array1, Array2, ArrayD, Axis, Dimension, IxDyn, concatenate};
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors, serialize};
use serde_json::{Value, json};

/// The prefix of the text model's names.
const ROOT: &str = "model.language_model";

/// The n-gram table of layer 1, which the reference joins from its parts.
const TABLE: &str = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight";

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sharded")
}

/// A tensor as a file holds it: its type, its shape and its bytes.
type Stored = (Dtype, Vec<usize>, Vec<u8>);

/// The tensors of the shards of a checkpoint, read by the test with the `safetensors` crate. BF16 and F32 values
/// are given as `f32`, and an n-gram table as its parts joined in the order of their numbers.
struct Shards(BTreeMap<String, Stored>);

impl Shards {
    fn read(directory: &Path) -> Self {
        let mut tensors = BTreeMap::new();
        for entry in fs::read_dir(directory).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|extension| extension == "safetensors") {
                let bytes = fs::read(&path).unwrap();
                for (name, tensor) in SafeTensors::deserialize(&bytes).unwrap().tensors() {
                    let stored = (tensor.dtype(), tensor.shape().to_vec(), tensor.data().to_vec());
                    assert!(tensors.insert(name, stored).is_none());
                }
            }
        }
        Self(tensors)
    }
}

impl Tensors for Shards {
    fn f32s<D: Dimension>(&self, name: &str) -> Array<f32, D> {
        let Some((dtype, shape, bytes)) = self.0.get(name) else {
            // An n-gram table: its parts, `shard_N` in place of `weight`.
            let stem = name.strip_suffix("weight").unwrap();
            let parts: Vec<Array2<f32>> = (0..)
                .map(|part| format!("{stem}shard_{part}.weight"))
                .take_while(|part| self.0.contains_key(part))
                .map(|part| self.f32s(&part))
                .collect();
            assert!(!parts.is_empty(), "no tensor `{name}`");
            let views: Vec<_> = parts.iter().map(|part| part.view()).collect();
            return concatenate(Axis(0), &views).unwrap().into_dimensionality().unwrap();
        };
        let values: Vec<f32> = match dtype {
            Dtype::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&value| f32::from_le_bytes(value))
                .collect(),
            Dtype::BF16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&value| f32::from_bits(u32::from(u16::from_le_bytes(value)) << 16))
                .collect(),
            _ => panic!("`{name}` is {dtype:?}"),
        };
        ArrayD::from_shape_vec(IxDyn(shape), values)
            .unwrap()
            .into_dimensionality()
            .unwrap()
    }

    fn i64s<D: Dimension>(&self, name: &str) -> Array<i64, D> {
        let (dtype, shape, bytes) = &self.0[name];
        assert_eq!(*dtype, Dtype::I64, "{name}");
        let values = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&value| i64::from_le_bytes(value))
            .collect();
        ArrayD::from_shape_vec(IxDyn(shape), values)
            .unwrap()
            .into_dimensionality()
            .unwrap()
    }

    fn has(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }
}

/// The model of the checkpoint in memory, made by the test.
fn in_memory() -> Model {
    Model::new(parts(&Shards::read(&fixture()), ROOT)).unwrap()
}

/// The tokens of a sequence of the fixture, and the logits that transformers gives for them.
fn sequence(name: &str) -> (Vec<i64>, Array2<f32>) {
    let bytes = read("sharded.safetensors");
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let tokens: Array1<i64> = i64s(&file, &format!("{name}.tokens"));
    (tokens.to_vec(), f32s(&file, &format!("{name}.logits")))
}

fn open() -> CheckpointSource {
    CheckpointSource::open(fixture()).unwrap()
}

/// A copy of the fixture in one file, `model.safetensors`, in a directory of its own, with `config.json` and the
/// tensors that `change` changed.
fn copy(test: &str, change: impl FnOnce(&mut Value, &mut BTreeMap<String, Stored>)) -> PathBuf {
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join("qwen4").join(test);
    fs::create_dir_all(&directory).unwrap();
    let mut config: Value = serde_json::from_slice(&fs::read(fixture().join("config.json")).unwrap()).unwrap();
    let mut tensors = Shards::read(&fixture()).0;
    change(&mut config, &mut tensors);
    fs::write(
        directory.join("config.json"),
        serde_json::to_vec_pretty(&config).unwrap(),
    )
    .unwrap();
    let views = tensors
        .iter()
        .map(|(name, (dtype, shape, bytes))| (name, TensorView::new(*dtype, shape.clone(), bytes).unwrap()));
    fs::write(directory.join("model.safetensors"), serialize(views, None).unwrap()).unwrap();
    directory
}

fn all(tokens: &[i64]) -> Vec<usize> {
    (0..tokens.len()).collect()
}

#[test]
fn the_checkpoint_opens_with_its_configuration() {
    let source = open();
    assert_eq!(source.layers(), 5);
    assert_eq!(source.config().layers().len(), 5);
    assert_eq!((source.config().vocabulary(), source.config().hidden()), (64, 16));
    assert_eq!(source.embedding().size(), (64, 16));
    assert_eq!(source.head().size(), (64, 16));
    assert_eq!((source.mixer().branches(), source.mixer().hidden()), (4, 16));
}

#[test]
fn matches_transformers() {
    let mut source = open();
    for name in ["long", "short"] {
        let (tokens, expected) = sequence(name);
        let logits = logits_at(&mut source, &tokens, &all(&tokens)).unwrap();
        assert_close(&format!("the logits of `{name}`"), &logits, &expected, 1e-5);
    }
}

#[test]
fn gives_the_logits_of_the_same_model_in_memory() {
    let model = in_memory();
    let mut source = open();
    for name in ["long", "short"] {
        let (tokens, _) = sequence(name);
        let logits = logits_at(&mut source, &tokens, &all(&tokens)).unwrap();
        assert_eq!(logits, model.logits(&tokens), "the logits of `{name}`");
    }
}

#[test]
fn gives_the_logits_at_the_chosen_places_only() {
    let (tokens, _) = sequence("long");
    let model = in_memory();
    let whole = model.logits(&tokens);
    let mut source = open();
    let places = [39, 0, 20, 39, 21];
    let logits = logits_at(&mut source, &tokens, &places).unwrap();
    assert_eq!(logits, whole.select(Axis(0), &places));
    let logits = logits_at(&mut source, &tokens, &[]).unwrap();
    assert_eq!(logits.dim(), (0, 64));
}

#[test]
fn a_table_in_parts_gives_the_rows_of_the_joined_table() {
    let shards = Shards::read(&fixture());
    let joined: Array2<f32> = shards.f32s(TABLE);
    // Layer 1's table: 184 rows in parts of 62, 62 and 60 rows.
    assert_eq!(joined.dim(), (184, 4));
    let layer = open().layer(1).unwrap();
    let table = layer.ngram.as_ref().unwrap().hash().table();
    assert_eq!(table.size(), (184, 4));
    // Rows that follow one another, within a part and across the ends of parts, repeated and out of order. A span
    // across the end of a part would be refused by the checkpoint, so a run joined across parts fails here; this
    // test does not see whether runs within a part are joined.
    let rows = [61, 62, 0, 183, 124, 123, 61, 122, 1, 64, 2, 3];
    assert_eq!(table.gather(&rows).unwrap(), joined.select(Axis(0), &rows));
    assert_eq!(table.gather(&[]).unwrap().dim(), (0, 4));

    let embedding: Array2<f32> = shards.f32s(&format!("{ROOT}.embed_tokens.weight"));
    let rows = [63, 0, 5, 5, 6];
    assert_eq!(
        open().embedding().gather(&rows).unwrap(),
        embedding.select(Axis(0), &rows)
    );
}

#[test]
#[should_panic(expected = "the row 184 is not below the number of rows, 184")]
fn a_row_outside_a_table_in_parts_panics() {
    let layer = open().layer(1).unwrap();
    let _ = layer.ngram.as_ref().unwrap().hash().table().gather(&[0, 184]);
}

#[test]
fn a_layer_asked_for_out_of_order_is_read_then() {
    let (tokens, _) = sequence("long");
    let expected = in_memory().logits(&tokens);
    let mut source = open();
    // The source reads layer 4 ahead, and the pass asks for layer 0 first.
    source.layer(3).unwrap();
    assert_eq!(logits_at(&mut source, &tokens, &all(&tokens)).unwrap(), expected);
    // A second pass on the same source.
    assert_eq!(logits_at(&mut source, &tokens, &all(&tokens)).unwrap(), expected);
}

#[test]
#[should_panic(expected = "the layer 5 is not below the number of layers, 5")]
fn a_layer_past_the_last_panics() {
    let _ = open().layer(5);
}

#[test]
#[should_panic(expected = "the position 3 is not below the number of tokens, 3")]
fn a_position_past_the_last_token_panics() {
    let _ = logits_at(&mut open(), &[3, 4, 5], &[0, 3]);
}

#[test]
fn a_checkpoint_in_one_file_is_read_without_an_index() {
    let directory = copy("one_file", |_, _| ());
    let (tokens, _) = sequence("short");
    let logits = logits_at(&mut CheckpointSource::open(directory).unwrap(), &tokens, &all(&tokens)).unwrap();
    assert_eq!(logits, in_memory().logits(&tokens));
}

#[test]
fn a_file_of_tables_beside_a_published_checkpoint_is_not_read() {
    // Only a pack has its n-gram tables in this file.
    let directory = copy("stray_tables", |_, _| ());
    fs::write(directory.join("ngram_embedding.safetensors"), "not a safetensors file").unwrap();
    assert!(CheckpointSource::open(directory).is_ok());
}

#[test]
fn a_tied_head_is_the_embedding() {
    let directory = copy("tied_head", |config, tensors| {
        config["tie_word_embeddings"] = json!(true);
        tensors.remove("lm_head.weight").unwrap();
    });
    let mut parts = parts(&Shards::read(&fixture()), ROOT);
    parts.head = parts.embedding.clone();
    let model = Model::new(parts).unwrap();
    let (tokens, _) = sequence("short");
    let logits = logits_at(&mut CheckpointSource::open(directory).unwrap(), &tokens, &all(&tokens)).unwrap();
    assert_eq!(logits, model.logits(&tokens));
}

#[test]
fn a_missing_configuration_or_checkpoint_is_refused() {
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join("qwen4").join("missing");
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir_all(&directory).unwrap();
    let error = CheckpointSource::open(&directory).unwrap_err();
    assert!(matches!(error, SourceError::Config(ConfigError::Io { .. })), "{error}");
    assert!(error.to_string().starts_with("the configuration: "), "{error}");

    fs::copy(fixture().join("config.json"), directory.join("config.json")).unwrap();
    let error = CheckpointSource::open(&directory).unwrap_err();
    let SourceError::Loader(LoaderError::Io { path, .. }) = &error else {
        panic!("{error}");
    };
    assert_eq!(path, &directory.join("model.safetensors"));
}

#[test]
fn a_checkpoint_that_does_not_fit_its_configuration_is_refused() {
    let name = format!("{ROOT}.layers.4.mlp.gate.weight");
    let directory = copy("does_not_fit", |_, tensors| {
        tensors.remove(&name).unwrap();
    });
    let error = CheckpointSource::open(directory).unwrap_err();
    assert!(
        matches!(&error, SourceError::Check(CheckpointError::Missing { name: missing }) if *missing == name),
        "{error}"
    );
    assert_eq!(
        error.to_string(),
        format!("the checkpoint does not fit its configuration: the checkpoint has no tensor `{name}`")
    );
}

#[test]
fn a_hash_outside_its_table_is_refused_when_its_layer_is_read() {
    // Layer 3's table has 264 rows: its heads have 258, which `make_ngram_vocab_size_divisible_by` rounds up to a
    // multiple of 8. Its last head has 71 rows; from row 194 it would end past the table, from row 188 it would not.
    let directory = copy("hash_outside", |_, tensors| {
        let (_, _, bytes) = tensors
            .get_mut(&format!("{ROOT}.layers.3.ple.ple_embedding.ngram_heads_offsets"))
            .unwrap();
        let last = bytes.len() - 8;
        bytes[last..].copy_from_slice(&194_i64.to_le_bytes());
    });
    let mut source = CheckpointSource::open(directory).unwrap();
    assert!(source.layer(1).is_ok());
    let error = source.layer(3).unwrap_err();
    let SourceError::Part { prefix, source } = &error else {
        panic!("{error}");
    };
    assert_eq!(prefix, &format!("{ROOT}.layers.3.ple."));
    assert!(matches!(
        source.downcast_ref::<NgramEmbeddingError>(),
        Some(NgramEmbeddingError::Part {
            head: 3,
            offset: 194,
            size: 71,
            rows: 264
        })
    ));
    assert!(
        error.to_string().starts_with(&format!(
            "the tensors `{ROOT}.layers.3.ple.…` do not make a part: head 3 has 71 rows from row 194, which is not \
             a part of a table of 264 rows"
        )),
        "{error}"
    );
}

#[test]
fn the_experts_alone_are_those_of_the_model() {
    let mut source = CheckpointSource::open(fixture()).unwrap();
    let experts = ExpertSource::open(fixture().join("model.safetensors.index.json"), source.config()).unwrap();
    for index in 0..source.layers() {
        let moe = source.layer(index).unwrap().moe;
        let [gate_up, down] = experts.layer(index).unwrap();
        let other = moe.with_experts(gate_up, down).unwrap();
        let x = Array2::from_shape_fn((40, moe.hidden()), |(row, column)| {
            ((row * 31 + column) as f32 * 0.37).sin()
        });
        assert_eq!(other.forward(x.view()), moe.forward(x.view()), "layer {index}");
    }
}
