//! The program on the small EXL3 pack of the tests of `inspiral-qwen4`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use inspiral_qwen4::checkpoint::{CheckpointSource, ExpertSource};
use inspiral_qwen4::model::{LayerSource, logits_at, vectors};
use inspiral_qwen4::rows::Rows;
use ndarray::{Array, Array1, Array2, Array3, ArrayD, Axis, Dimension, Ix2, IxDyn, s};
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors, serialize};
use serde_json::{Value, json};

/// The model of the pack has 3 layers of 4 experts, 2 of them for each token, and 256 tokens.
fn pack() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../qwen4/tests/fixtures/pack")
}

/// The experts of the pack itself, as a file of experts.
fn same_experts() -> PathBuf {
    pack().join("model.safetensors.index.json")
}

fn long() -> Vec<i64> {
    (0..150).map(|token| token * 37 % 256).collect()
}

const SHORT: [i64; 3] = [5, 250, 5];

/// A new directory for a test, with the file of the sequences.
fn directory(test: &str) -> PathBuf {
    directory_with(test, &json!({ "long": long(), "short-1": SHORT }))
}

fn directory_with(test: &str, sequences: &Value) -> PathBuf {
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join("replay").join(test);
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir_all(&directory).unwrap();
    fs::write(directory.join("ids.json"), sequences.to_string()).unwrap();
    directory
}

fn run(directory: &Path, options: &[&Path]) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_inspiral-replay"));
    command
        .arg(pack())
        .arg(directory.join("ids.json"))
        .arg(directory.join("out"));
    command.args(options).output().unwrap()
}

/// The tensors of a result, by name.
struct Replayed(BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>);

impl Replayed {
    fn read(path: &Path) -> Self {
        let bytes = fs::read(path).unwrap();
        let file = SafeTensors::deserialize(&bytes).unwrap();
        let tensors = file.tensors().into_iter();
        Self(
            tensors
                .map(|(name, tensor)| (name, (tensor.dtype(), tensor.shape().to_vec(), tensor.data().to_vec())))
                .collect(),
        )
    }

    fn names(&self) -> Vec<&str> {
        self.0.keys().map(String::as_str).collect()
    }

    fn get<T, D: Dimension, const N: usize>(&self, name: &str, dtype: Dtype, value: fn([u8; N]) -> T) -> Array<T, D> {
        let (found, shape, bytes) = &self.0[name];
        assert_eq!(*found, dtype, "{name}");
        let values = bytes.as_chunks::<N>().0.iter().map(|&bytes| value(bytes)).collect();
        let array = ArrayD::from_shape_vec(IxDyn(shape), values).unwrap();
        array.into_dimensionality().unwrap()
    }

    fn f32s<D: Dimension>(&self, name: &str) -> Array<f32, D> {
        self.get(name, Dtype::F32, f32::from_le_bytes)
    }
}

/// The results of a run that ends well, for the long sequence and for the short one.
fn replayed(directory: &Path, options: &[&Path]) -> [Replayed; 2] {
    let output = run(directory, options);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    ["long", "short-1"].map(|name| Replayed::read(&directory.join("out").join(format!("{name}.safetensors"))))
}

/// A file with the experts of the pack, whose outputs have the other sign.
fn negated_experts(directory: &Path) -> PathBuf {
    let mut tensors = BTreeMap::new();
    for shard in ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"] {
        tensors.extend(Replayed::read(&pack().join(shard)).0);
    }
    tensors.retain(|name, _| name.contains(".mlp.experts."));
    for (name, (dtype, _, bytes)) in &mut tensors {
        if name.ends_with("down_proj.svh") {
            assert_eq!(*dtype, Dtype::F16);
            // The sign of a little-endian f16.
            bytes.iter_mut().skip(1).step_by(2).for_each(|byte| *byte ^= 0x80);
        }
    }
    let views = tensors
        .iter()
        .map(|(name, (dtype, shape, bytes))| (name, TensorView::new(*dtype, shape.clone(), bytes).unwrap()));
    let path = directory.join("negated.safetensors");
    fs::write(&path, serialize(views, None).unwrap()).unwrap();
    path
}

#[test]
fn the_vectors_give_the_logits_of_the_model() {
    let results = replayed(&directory("alone"), &[]);
    let mut source = CheckpointSource::open(pack()).unwrap();
    let head = source.head().gather(&(0..256).collect::<Vec<_>>()).unwrap();
    for (result, tokens) in results.iter().zip([&long()[..], &SHORT]) {
        assert_eq!(result.names(), ["experts", "tokens", "vectors", "weights"]);
        let written: Array1<i64> = result.get("tokens", Dtype::I64, i64::from_le_bytes);
        assert_eq!(written.into_raw_vec_and_offset().0, tokens);
        let vectors: Array2<f32> = result.f32s("vectors");
        let places: Vec<usize> = (0..tokens.len()).collect();
        assert_eq!(vectors.dot(&head.t()), logits_at(&mut source, tokens, &places).unwrap());

        let experts: Array3<u16> = result.get("experts", Dtype::U16, u16::from_le_bytes);
        let weights: Array3<f32> = result.f32s("weights");
        assert_eq!(experts.dim(), (tokens.len(), 3, 2));
        assert_eq!(weights.dim(), (tokens.len(), 3, 2));
        assert!(experts.iter().all(|&expert| expert < 4));
        for weights in weights.rows() {
            assert!((weights.sum() - 1.0).abs() < 1e-6, "{weights}");
        }
    }
}

#[test]
fn the_same_experts_as_the_low_ones_change_nothing() {
    let alone = replayed(&directory("same_alone"), &[]);
    let same = replayed(
        &directory("same"),
        &["--low".as_ref(), &same_experts(), "--retry".as_ref()],
    );
    for (alone, same) in alone.iter().zip(&same) {
        assert_eq!(
            same.names(),
            ["change", "experts", "retry_vectors", "tokens", "vectors", "weights"]
        );
        for name in alone.names() {
            assert_eq!(alone.0[name], same.0[name], "{name}");
        }
        assert_eq!(same.0["retry_vectors"], same.0["vectors"]);
        assert!(same.f32s::<IxDyn>("change").iter().all(|&change| change == 0.0));
    }
}

#[test]
fn the_table_chooses_the_experts_of_the_main_rows() {
    let alone = replayed(&directory("table_alone"), &[]);
    let with = |test: &str, table: Option<&str>| {
        let directory = directory(test);
        let low = negated_experts(&directory);
        let keep = directory.join("keep.json");
        let mut options: Vec<&Path> = vec!["--low".as_ref(), &low, "--retry".as_ref()];
        if let Some(table) = table {
            fs::write(&keep, table).unwrap();
            options.extend(["--keep".as_ref(), keep.as_path()]);
        }
        replayed(&directory, &options)
    };
    let none = with("table_none", None);
    let empty = with("table_empty", Some("[[], [], []]"));
    let all = with("table_all", Some("[[0, 1, 2, 3], [3, 2, 1, 0], [0, 1, 2, 3]]"));
    let last = with("table_last", Some("[[], [], [0, 1, 2, 3]]"));
    let one = with("table_one", Some("[[1], [], []]"));
    for sequence in 0..2 {
        let vectors = |results: &[Replayed; 2]| results[sequence].f32s::<IxDyn>("vectors");
        assert_eq!(vectors(&all), vectors(&alone));
        assert_eq!(vectors(&empty), vectors(&none));
        let others = [&alone, &none, &last, &one];
        for (index, a) in others.iter().enumerate() {
            for b in &others[..index] {
                assert_ne!(vectors(a), vectors(b));
            }
        }
        // The first token has nothing before it, so its retry row is its row with the experts of the pack.
        for results in [&none, &last, &one] {
            let retry: Array2<f32> = results[sequence].f32s("retry_vectors");
            let expected: Array2<f32> = alone[sequence].f32s("vectors");
            assert_eq!(retry.row(0), expected.row(0));
        }
        // With all experts kept, the change is still that of the low ones, twice their output.
        for results in [&none, &all] {
            assert!(
                results[sequence]
                    .f32s::<IxDyn>("change")
                    .iter()
                    .all(|&change| change > 0.0)
            );
        }
    }
}

/// Retry row `t` is the row of a pass over the tokens up to `t` in which only token `t` has all its experts from the
/// pack. The tokens before it have the low ones, but for those that the table names.
#[test]
fn a_retry_row_is_that_of_a_pass_in_which_only_its_token_has_the_experts_of_the_pack() {
    let directory = directory("retry");
    let low = negated_experts(&directory);
    let table: [&[usize]; 3] = [&[1], &[], &[0, 3]];
    let keep = directory.join("keep.json");
    fs::write(&keep, json!(table).to_string()).unwrap();
    let options: [&Path; 5] = ["--low".as_ref(), &low, "--keep".as_ref(), &keep, "--retry".as_ref()];
    let results = replayed(&directory, &options);

    let mut source = CheckpointSource::open(pack()).unwrap();
    let low = ExpertSource::open(&low, source.config()).unwrap();
    let low: Vec<_> = (0..source.layers()).map(|layer| low.layer(layer).unwrap()).collect();
    // The short sequence, and the long one past the budget of the indexer and at its end.
    let places = [(0..24).chain([149]).collect(), vec![0, 1, 2]];
    for ((result, tokens), places) in results.iter().zip([&long()[..], &SHORT]).zip(places) {
        let [main, retry]: [Array2<f32>; 2] = ["vectors", "retry_vectors"].map(|name| result.f32s(name));
        // One sequence for each retried token, which is its last.
        let sequences: Vec<&[i64]> = places.iter().map(|&retried| &tokens[..=retried]).collect();
        let passes = vectors(&mut source, &sequences, |place, layer, x| {
            let [gate_up, down] = low[place.layer].clone();
            let other = layer.moe.with_experts(gate_up, down).unwrap();
            let routing = layer.moe.route(x);
            let of_pack = layer.moe.expert_outputs(x, &routing);
            let mut outputs = other.expert_outputs(x, &routing);
            for ((token, slot), expert) in routing.indices.indexed_iter() {
                if token == places[place.sequence] || table[place.layer].contains(expert) {
                    let output = s![token, slot, ..];
                    outputs.slice_mut(output).assign(&of_pack.slice(output));
                }
            }
            Ok(layer.moe.combine(x, &routing, outputs.view()))
        });
        for (pass, retried) in passes.unwrap().iter().zip(places) {
            assert_eq!(pass.row(retried), retry.row(retried), "token {retried}");
            assert_ne!(pass.row(retried), main.row(retried), "token {retried}");
            let before = s![..retried, ..];
            assert_eq!(pass.slice(before), main.slice(before), "the tokens before {retried}");
        }
    }
}

/// The file has what the blocks of the model choose and compute, for more tokens than go through a block at a time.
#[test]
fn the_file_has_what_the_routers_did() {
    let tokens: Vec<i64> = (0..4099).map(|token| token * token % 251).collect();
    let directory = directory_with("routers", &json!({ "a": tokens }));
    let low = negated_experts(&directory);
    // All experts stay those of the pack, so the inputs of the blocks are those of the model alone.
    let keep = directory.join("keep.json");
    fs::write(&keep, "[[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]]").unwrap();
    let output = run(&directory, &["--low".as_ref(), &low, "--keep".as_ref(), &keep]);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let result = Replayed::read(&directory.join("out/a.safetensors"));
    let experts: Array3<u16> = result.get("experts", Dtype::U16, u16::from_le_bytes);
    let [weights, change]: [Array3<f32>; 2] = ["weights", "change"].map(|name| result.f32s(name));

    let mut source = CheckpointSource::open(pack()).unwrap();
    let mut layers = 0;
    let vectors = vectors(&mut source, &[&tokens], |place, layer, x| {
        let routing = layer.moe.route(x);
        let outputs = layer.moe.expert_outputs(x, &routing);
        let of_layer = Axis(1);
        assert_eq!(
            experts.index_axis(of_layer, place.layer).mapv(usize::from),
            routing.indices
        );
        assert_eq!(weights.index_axis(of_layer, place.layer), routing.weights);
        // The other experts give the same with the other sign, so the difference is twice the output.
        let norms = outputs.map_axis(Axis(2), |output| {
            let squares = output.iter().map(|&value| f64::from(2.0 * value).powi(2));
            squares.sum::<f64>().sqrt() as f32
        });
        assert_eq!(change.index_axis(of_layer, place.layer), norms);
        layers += 1;
        Ok(layer.moe.combine(x, &routing, outputs.view()))
    });
    assert_eq!(layers, 3);
    assert_eq!(result.f32s::<Ix2>("vectors"), vectors.unwrap()[0]);
}

/// The error of a run that fails, which has not started with the first layer.
fn refused(directory: &Path, options: &[&Path]) -> String {
    let output = run(directory, options);
    assert_eq!(output.status.code(), Some(1));
    let error = String::from_utf8(output.stderr).unwrap();
    assert!(!error.contains("layer 0 at"), "{error}");
    error
}

/// The names of the files in the directory of the results.
fn results(directory: &Path) -> Vec<String> {
    let files = fs::read_dir(directory.join("out")).unwrap();
    let mut names: Vec<_> = files
        .map(|file| file.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

#[test]
fn a_run_does_not_write_over_results() {
    let directory = directory("twice");
    replayed(&directory, &[]);
    let before = results(&directory);
    assert_eq!(before, ["long.safetensors", "short-1.safetensors"]);
    let error = refused(&directory, &[]);
    assert!(error.ends_with("long.safetensors is there already\n"), "{error}");
    assert_eq!(results(&directory), before);
}

#[test]
fn a_place_that_another_run_has_is_refused() {
    let directory = directory("taken");
    fs::create_dir(directory.join("out")).unwrap();
    let taken = "short-1.safetensors.part";
    fs::write(directory.join("out").join(taken), "").unwrap();
    let error = refused(&directory, &[]);
    assert!(
        error.contains(&format!("{taken} is there: another run writes it")),
        "{error}"
    );
    // The run gives back the places that it took, and leaves that of the other run.
    assert_eq!(results(&directory), [taken]);
}

#[test]
fn a_place_that_cannot_be_written_is_refused_before_the_run() {
    let name = "n".repeat(244);
    let directory = directory_with("long_name", &json!({ "a": [1], name: [2] }));
    let error = refused(&directory, &[]);
    assert!(error.contains("safetensors.part could not be made"), "{error}");
    assert!(results(&directory).is_empty());

    let directory = self::directory("out_is_a_file");
    fs::write(directory.join("out"), "").unwrap();
    let error = refused(&directory, &[]);
    assert!(error.contains("out_is_a_file/out: "), "{error}");
}

#[test]
fn wrong_files_are_refused_before_the_run() {
    let directory = directory("refused");
    let refused = |ids: &str, keep: Option<&str>, expected: &str| {
        fs::write(directory.join("ids.json"), ids).unwrap();
        let (low, table) = (same_experts(), directory.join("keep.json"));
        let mut options: Vec<&Path> = Vec::new();
        if let Some(keep) = keep {
            fs::write(&table, keep).unwrap();
            options.extend(["--low".as_ref(), low.as_path(), "--keep".as_ref(), &table]);
        }
        let error = refused(&directory, &options);
        let file = if keep.is_some() { "keep.json" } else { "ids.json" };
        assert!(error.contains(file) && error.contains(expected), "{error}");
        assert!(!directory.join("out").exists());
    };
    refused("{", None, "EOF while parsing");
    refused(
        "[1]",
        None,
        "expected an object with an array of token ids for each name",
    );
    refused("{}", None, "there is no sequence");
    refused(r#"{"../a": [1]}"#, None, "the name `../a`");
    refused(r#"{"a": [1, "2"]}"#, None, r#"invalid type: string "2""#);
    refused(r#"{"a": []}"#, None, "`a` has no tokens");
    refused(r#"{"a": [1], "b": [1], "a": [2]}"#, None, "there are two sequences `a`");
    refused(
        r#"{"a": [1, 256]}"#,
        None,
        "the token 256 of `a` is not in the vocabulary",
    );
    refused(r#"{"a": [-1]}"#, None, "the token -1 of `a` is not in the vocabulary");
    let ids = r#"{"a": [1]}"#;
    refused(ids, Some("{}"), "invalid type: map");
    refused(ids, Some("[[], []]"), "the table has 2 layers, and the model has 3");
    refused(ids, Some("[[], 1, []]"), "invalid type: integer `1`");
    refused(ids, Some("[[], [], [4]]"), "4 is not an expert of layer 2");
    refused(ids, Some("[[], [-1], []]"), "invalid value: integer `-1`");

    let without_experts = pack().join("ngram_embedding.safetensors");
    let error = self::refused(&directory, &["--low".as_ref(), &without_experts]);
    assert!(error.contains("ngram_embedding.safetensors: "), "{error}");
}
