//! The program on the small EXL3 pack of the tests of `inspiral-qwen4`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use inspiral_qwen4::checkpoint::{CheckpointSource, ExpertSource, expert_of};
use inspiral_qwen4::model::vectors;
use ndarray::{Array2, Axis};
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors, serialize};

/// The raised experts of the tests. The model of the pack has 3 layers of 4 experts.
const TABLE: &str = "[[1, 3], [], [0, 2, 3]]";

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../qwen4/tests/fixtures")
        .join(name)
}

/// The tensors of files, by name: their types, shapes and bytes.
type Tensors = BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>;

fn tensors(file: &Path) -> Tensors {
    let bytes = fs::read(file).unwrap();
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let tensors = file.tensors().into_iter();
    tensors
        .map(|(name, tensor)| (name, (tensor.dtype(), tensor.shape().to_vec(), tensor.data().to_vec())))
        .collect()
}

fn write(file: &Path, tensors: &Tensors) {
    let views = tensors
        .iter()
        .map(|(name, (dtype, shape, bytes))| (name, TensorView::new(*dtype, shape.clone(), bytes).unwrap()));
    fs::write(file, serialize(views, None).unwrap()).unwrap();
}

/// The tensors that the index of the pack names.
fn indexed() -> Tensors {
    let shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"];
    let shards = shards.map(|shard| tensors(&fixture("pack").join(shard)));
    shards.into_iter().flatten().collect()
}

/// The experts of the pack with other bits, `bits` for each weight, and other output scales.
fn experts(bits: usize) -> Tensors {
    let mut state = bits as u64;
    let mut random = || {
        // The generator SplitMix64.
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (value ^ (value >> 31)) as u8
    };
    let mut tensors = indexed();
    tensors.retain(|name, _| expert_of(name).is_some());
    for (name, (_, shape, bytes)) in &mut tensors {
        if name.ends_with(".trellis") {
            shape[2] = 16 * bits;
            *bytes = (0..2 * shape.iter().product::<usize>()).map(|_| random()).collect();
        } else if name.ends_with(".svh") {
            bytes.rotate_right(2 * bits);
        }
    }
    tensors
}

/// A new directory for a test, with a copy of the pack, the experts of 2 and of 3 bits, and the table.
fn directory(test: &str) -> PathBuf {
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join("mix").join(test);
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir_all(directory.join("pack/figures")).unwrap();
    for file in fs::read_dir(fixture("pack")).unwrap() {
        let file = file.unwrap().path();
        fs::copy(&file, directory.join("pack").join(file.file_name().unwrap())).unwrap();
    }
    for file in [
        "tokenizer.json",
        "quantization_config.json",
        ".gitattributes",
        "figures/a",
    ] {
        fs::write(directory.join("pack").join(file), file).unwrap();
    }
    // A file that the pack does not use, because it has an index.
    fs::write(directory.join("pack/model.safetensors"), "old").unwrap();
    write(&directory.join("two.safetensors"), &experts(2));
    write(&directory.join("three.safetensors"), &experts(3));
    fs::write(directory.join("table.json"), TABLE).unwrap();
    directory
}

fn run(directory: &Path) -> Output {
    run_with(directory, "three.safetensors")
}

/// A run with the raised experts from the file `high`.
fn run_with(directory: &Path, high: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_inspiral-mix"))
        .current_dir(directory)
        .args(["pack", "out", "--low", "two.safetensors", "--high", high])
        .args(["--raise", "table.json"])
        .output()
        .unwrap()
}

/// The names of what is in the directory, in their order.
fn names(directory: &Path) -> Vec<String> {
    let entries = fs::read_dir(directory).unwrap();
    let mut names: Vec<_> = entries
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort_unstable();
    names
}

/// Whether the table raises the expert.
fn raised((layer, expert): (usize, usize)) -> bool {
    [&[1, 3][..], &[], &[0, 2, 3]][layer].contains(&expert)
}

#[test]
fn every_tensor_is_that_of_its_own_pack() {
    let directory = directory("tensors");
    let output = run(&directory);
    let log = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "{log}");
    assert!(log.contains("5 of 12 experts are from three.safetensors"), "{log}");
    assert!(
        log.contains("matrices of the experts by their bits: 21 of 2, 15 of 3"),
        "{log}"
    );

    let mut expected = indexed();
    let (two, three) = (experts(2), experts(3));
    for (name, tensor) in &mut expected {
        if let Some(expert) = expert_of(name) {
            *tensor = if raised(expert) { &three } else { &two }[name].clone();
        }
    }
    let found = tensors(&directory.join("out/model.safetensors"));
    assert_eq!(found.keys().collect::<Vec<_>>(), expected.keys().collect::<Vec<_>>());
    for (name, tensor) in &expected {
        assert!(found[name] == *tensor, "{name}");
    }

    let [pack, out] = ["pack", "out"].map(|name| directory.join(name));
    let table = "ngram_embedding.safetensors";
    assert_eq!(
        names(&out),
        ["config.json", "model.safetensors", table, "tokenizer.json"]
    );
    assert_eq!(
        fs::read_link(out.join(table)).unwrap(),
        fs::canonicalize(pack.join(table)).unwrap()
    );
    for name in ["config.json", "tokenizer.json"] {
        assert!(!out.join(name).is_symlink());
        assert_eq!(fs::read(out.join(name)).unwrap(), fs::read(pack.join(name)).unwrap());
    }
    assert!(!directory.join("out.part").exists());
}

#[test]
fn the_model_computes_with_the_experts_of_both_packs() {
    let directory = directory("model");
    let output = run(&directory);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let tokens: Vec<i64> = (0..150).map(|token| token * 37 % 256).collect();

    let mut mixed = CheckpointSource::open(directory.join("out")).unwrap();
    let found = vectors(&mut mixed, &[&tokens], |_, layer, x| Ok(layer.moe.forward(x))).unwrap();

    // The model of the pack, with experts that are put together here.
    let mut source = CheckpointSource::open(fixture("pack")).unwrap();
    let [two, three] = ["two", "three"].map(|name| {
        let file = directory.join(name).with_extension("safetensors");
        ExpertSource::open(file, source.config()).unwrap()
    });
    let mut with = |raised: fn((usize, usize)) -> bool| -> Array2<f32> {
        let vectors = vectors(&mut source, &[&tokens], |place, layer, x| {
            let [mut gate_up, mut down] = two.layer(place.layer)?;
            let [high_gate_up, high_down] = three.layer(place.layer)?;
            for expert in (0..4).filter(|&expert| raised((place.layer, expert))) {
                for (experts, high) in [(&mut gate_up, &high_gate_up), (&mut down, &high_down)] {
                    let high = high.index_axis(Axis(0), expert);
                    experts.index_axis_mut(Axis(0), expert).assign(&high);
                }
            }
            Ok(layer.moe.with_experts(gate_up, down).unwrap().forward(x))
        });
        vectors.unwrap().remove(0)
    };
    assert_eq!(found[0], with(raised));
    assert_ne!(found[0], with(|_| false));
    assert_ne!(found[0], with(|_| true));
}

/// The error of a run that is refused, and leaves nothing behind.
fn refused(directory: &Path) -> String {
    let before = names(directory);
    let output = run(directory);
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(names(directory), before);
    String::from_utf8(output.stderr).unwrap()
}

#[test]
fn a_directory_that_is_there_is_refused() {
    let directory = directory("there");
    fs::create_dir(directory.join("out")).unwrap();
    assert!(refused(&directory).contains("out is there already"));
    fs::rename(directory.join("out"), directory.join("out.part")).unwrap();
    assert!(refused(&directory).contains("out.part is there: another run writes it"));
}

#[test]
fn files_that_do_not_make_a_pack_are_refused() {
    let directory = directory("refused");
    let table = directory.join("table.json");
    for (text, expected) in [
        ("[[], []]", "table.json: the table has 2 layers, and the model has 3"),
        ("[[], [4], []]", "table.json: 4 is not an expert of layer 1"),
        ("{}", "table.json: this is not a table of experts: "),
    ] {
        fs::write(&table, text).unwrap();
        let error = refused(&directory);
        assert!(error.contains(expected), "{error}");
    }
    fs::write(&table, TABLE).unwrap();

    // Expert 1 of layer 0 is raised, so nothing would take this tensor of `--low`. It is refused all the same.
    let name = "model.language_model.layers.0.mlp.experts.1.up_proj.trellis";
    let mut two = experts(2);
    two.remove(name).unwrap();
    write(&directory.join("two.safetensors"), &two);
    let error = refused(&directory);
    assert!(
        error.contains("two.safetensors: ") && error.contains("experts.1.up_proj"),
        "{error}"
    );

    write(&directory.join("two.safetensors"), &experts(2));

    // Experts that the model does not have, in each of the two files.
    for (file, bits) in [("two.safetensors", 2), ("three.safetensors", 3)] {
        for (part, other) in [("experts.1.", "experts.4."), ("layers.0.", "layers.3.")] {
            let mut more = experts(bits);
            more.insert(name.replace(part, other), more[name].clone());
            write(&directory.join(file), &more);
            let error = refused(&directory);
            assert!(
                error.contains(&format!("{file}: `")) && error.contains(other),
                "{error}"
            );
        }
        write(&directory.join(file), &experts(bits));
    }

    // A model that can be read, with an expert in the file that the new pack would link to.
    let pack = directory.join("pack");
    let (mut model, mut tables) = (indexed(), tensors(&pack.join("ngram_embedding.safetensors")));
    tables.extend(model.remove_entry(name));
    fs::remove_file(pack.join("model.safetensors.index.json")).unwrap();
    write(&pack.join("model.safetensors"), &model);
    write(&pack.join("ngram_embedding.safetensors"), &tables);
    CheckpointSource::open(&pack).unwrap();
    let error = refused(&directory);
    let expected = format!("pack: `{name}` is in ngram_embedding.safetensors, which must not have experts");
    assert!(error.contains(&expected), "{error}");
}

#[test]
fn a_pack_in_one_file_can_give_the_raised_experts_too() {
    let directory = directory("one_file");
    let pack = directory.join("pack");
    let mut expected = indexed();
    expected.extend(tensors(&fixture("pack").join("ngram_embedding.safetensors")));
    fs::remove_dir_all(&pack).unwrap();
    fs::create_dir(&pack).unwrap();
    write(&pack.join("model.safetensors"), &expected);
    fs::copy(fixture("pack").join("config.json"), pack.join("config.json")).unwrap();

    let output = run_with(&directory, "pack/model.safetensors");
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let two = experts(2).into_iter();
    expected.extend(two.filter(|(name, _)| !raised(expert_of(name).unwrap())));
    assert!(tensors(&directory.join("out/model.safetensors")) == expected);
    assert_eq!(names(&directory.join("out")), ["config.json", "model.safetensors"]);
}

#[test]
fn a_model_in_the_published_layout_is_refused() {
    let directory = directory("published");
    fs::remove_dir_all(directory.join("pack")).unwrap();
    fs::create_dir(directory.join("pack")).unwrap();
    for file in fs::read_dir(fixture("sharded")).unwrap() {
        let file = file.unwrap().path();
        fs::copy(&file, directory.join("pack").join(file.file_name().unwrap())).unwrap();
    }
    assert!(refused(&directory).contains("pack: this is not a pack in the EXL3 format"));
}

#[test]
fn wrong_arguments_give_the_usage() {
    let output = Command::new(env!("CARGO_BIN_EXE_inspiral-mix"))
        .arg("pack")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(
        String::from_utf8(output.stderr)
            .unwrap()
            .contains("usage: inspiral-mix PACK OUT")
    );
}
