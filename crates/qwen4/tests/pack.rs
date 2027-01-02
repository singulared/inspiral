//! The model read from a small EXL3 pack (fixtures from `oracle/pack.py`), against transformers with the dense weights
//! that two other decoders give.

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use common::{assert_close, f32s, i64s, read};
use half::f16;
use inspiral_exl3::Exl3Error;
use inspiral_loader::Dtype;
use inspiral_qwen4::checkpoint::{CheckpointError, CheckpointSource, ExpertSource, SourceError};
use inspiral_qwen4::config::Layout;
use inspiral_qwen4::model::{LayerSource, Place, logits_at, vectors};
use inspiral_qwen4::rows::Rows;
use ndarray::{Array1, Array2, Axis};
use safetensors::tensor::TensorView;
use safetensors::{SafeTensors, serialize};
use serde_json::{Value, json};

const ROOT: &str = "model.language_model";

/// The prefix of the names of the n-gram table.
const TABLE: &str = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";

/// The files of the pack that have tensors. The index does not name the last one.
const FILES: [&str; 3] = [
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
    "ngram_embedding.safetensors",
];

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pack")
}

/// A tensor as a file holds it: its type, its shape and its bytes.
type Stored = (Dtype, Vec<usize>, Vec<u8>);

type Tensors = BTreeMap<String, Stored>;

fn tensors(file: &Path) -> Tensors {
    let bytes = fs::read(file).unwrap();
    let file = SafeTensors::deserialize(&bytes).unwrap();
    file.tensors()
        .into_iter()
        .map(|(name, tensor)| (name, (tensor.dtype(), tensor.shape().to_vec(), tensor.data().to_vec())))
        .collect()
}

/// A copy of the pack in a directory of its own, with `model.safetensors` in place of the shards, and the tensors that
/// `change` changed: those of the shards, and those of the n-gram file.
fn copy(test: &str, change: impl FnOnce(&mut Tensors, &mut Tensors)) -> PathBuf {
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join("qwen4-pack").join(test);
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir_all(&directory).unwrap();
    let [mut model, second, mut table] = FILES.map(|file| tensors(&fixture().join(file)));
    model.extend(second);
    change(&mut model, &mut table);
    for (name, tensors) in [("model.safetensors", model), (FILES[2], table)] {
        if tensors.is_empty() {
            continue;
        }
        let views = tensors
            .iter()
            .map(|(name, (dtype, shape, bytes))| (name, TensorView::new(*dtype, shape.clone(), bytes).unwrap()));
        fs::write(directory.join(name), serialize(views, None).unwrap()).unwrap();
    }
    fs::copy(fixture().join("config.json"), directory.join("config.json")).unwrap();
    directory
}

/// The error of the check of a copy of the pack.
fn refused(test: &str, change: impl FnOnce(&mut Tensors, &mut Tensors)) -> CheckpointError {
    match CheckpointSource::open(copy(test, change)) {
        Err(SourceError::Check(error)) => error,
        other => panic!("expected an error of the check, got {other:?}"),
    }
}

/// The tokens of a sequence of the fixture, and the logits that transformers gives for them.
fn sequence(name: &str) -> (Vec<i64>, Array2<f32>) {
    let bytes = read("pack.safetensors");
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let tokens: Array1<i64> = i64s(&file, &format!("{name}.tokens"));
    (tokens.to_vec(), f32s(&file, &format!("{name}.logits")))
}

fn logits(source: &mut CheckpointSource, tokens: &[i64]) -> Array2<f32> {
    let places: Vec<usize> = (0..tokens.len()).collect();
    logits_at(source, tokens, &places).unwrap()
}

#[test]
fn matches_transformers() {
    let mut source = CheckpointSource::open(fixture()).unwrap();
    assert_eq!(source.config().layout(), Layout::Exl3);
    assert_eq!(source.embedding().size(), (256, 128));
    assert_eq!(source.head().size(), (256, 128));
    for name in ["long", "short"] {
        let (tokens, expected) = sequence(name);
        let found = logits(&mut source, &tokens);
        assert_close(&format!("the logits of `{name}`"), &found, &expected, 1e-5);
    }
}

#[test]
fn a_pack_in_one_file_gives_the_same_logits() {
    let directory = copy("one_file", |model, table| model.append(table));
    assert!(!directory.join(FILES[2]).exists());
    let (tokens, _) = sequence("short");
    assert_eq!(
        logits(&mut CheckpointSource::open(directory).unwrap(), &tokens),
        logits(&mut CheckpointSource::open(fixture()).unwrap(), &tokens)
    );
}

#[test]
fn many_sequences_give_the_vectors_that_each_gives_alone() {
    let mut source = CheckpointSource::open(fixture()).unwrap();
    let [long, short] = ["long", "short"].map(|name| sequence(name).0);
    let mut places = Vec::new();
    let found = vectors(&mut source, &[&long, &short, &long[..7]], |place, layer, x| {
        places.push(place);
        // The steps of `Moe::forward`, one by one.
        let routing = layer.moe.route(x);
        let outputs = layer.moe.expert_outputs(x, &routing);
        Ok(layer.moe.combine(x, &routing, outputs.view()))
    })
    .unwrap();
    let expected: Vec<Place> = (0..source.layers())
        .flat_map(|layer| {
            (0..3).map(move |sequence| Place {
                layer,
                sequence,
                retry: false,
            })
        })
        .collect();
    assert_eq!(places, expected);

    let head = source.head().gather(&(0..256).collect::<Vec<_>>()).unwrap();
    for (tokens, vectors) in [&long[..], &short, &long[..7]].into_iter().zip(&found) {
        assert_eq!(vectors.dot(&head.t()), logits(&mut source, tokens));
    }
}

#[test]
fn an_error_of_the_experts_ends_the_pass() {
    let mut source = CheckpointSource::open(fixture()).unwrap();
    let mut calls = 0;
    let result = vectors(&mut source, &[&[1, 2], &[3]], |_, layer, x| {
        calls += 1;
        if calls == 2 {
            return Err(CheckpointError::Missing { name: "it".to_owned() }.into());
        }
        Ok(layer.moe.forward(x))
    });
    assert!(matches!(
        result,
        Err(SourceError::Check(CheckpointError::Missing { .. }))
    ));
    assert_eq!(calls, 2);
}

/// The names of the tensors of the experts have this part, and no others have it.
const EXPERTS: &str = ".mlp.experts.";

#[test]
fn experts_from_another_file_replace_those_of_the_model() {
    let (tokens, _) = sequence("long");
    let with = |experts: &Path| {
        let mut source = CheckpointSource::open(fixture()).unwrap();
        let experts = ExpertSource::open(experts, source.config()).unwrap();
        let vectors = vectors(&mut source, &[&tokens], |place, layer, x| {
            let [gate_up, down] = experts.layer(place.layer)?;
            Ok(layer.moe.with_experts(gate_up, down).unwrap().forward(x))
        });
        vectors.unwrap().remove(0)
    };
    let expected = |directory: PathBuf| {
        let mut source = CheckpointSource::open(directory).unwrap();
        let vectors = vectors(&mut source, &[&tokens], |_, layer, x| Ok(layer.moe.forward(x)));
        vectors.unwrap().remove(0)
    };

    // A file with the experts only, as they are.
    let only = |test: &str, change: fn(&mut Tensors)| {
        let directory = copy(test, |model, table| {
            model.retain(|name, _| name.contains(EXPERTS));
            table.clear();
            change(model);
        });
        directory.join("model.safetensors")
    };
    let same = expected(fixture());
    assert_eq!(with(&only("experts_same", |_| ())), same);

    // Other experts: the whole model with them, and the model with them from their own file.
    let negate = |tensors: &mut Tensors| {
        let scales = tensors.iter_mut();
        for (_, (dtype, _, bytes)) in
            scales.filter(|(name, _)| name.contains(EXPERTS) && name.ends_with("down_proj.svh"))
        {
            assert_eq!(*dtype, Dtype::F16);
            // The sign of a little-endian f16.
            bytes.iter_mut().skip(1).step_by(2).for_each(|byte| *byte ^= 0x80);
        }
    };
    let other = expected(copy("experts_other_model", |model, _| negate(model)));
    assert_ne!(other, same);
    assert_eq!(with(&only("experts_other", negate)), other);
}

#[test]
fn a_file_without_an_expert_is_refused() {
    let source = CheckpointSource::open(fixture()).unwrap();
    let name = format!("{ROOT}.layers.1.mlp.experts.0.up_proj.trellis");
    let directory = copy("experts_missing", |model, _| {
        model.remove(&name).unwrap();
    });
    let result = ExpertSource::open(directory.join("model.safetensors"), source.config());
    let Err(SourceError::Check(CheckpointError::Missing { name: missing })) = result else {
        panic!("expected a missing tensor, got {result:?}");
    };
    assert_eq!(missing, format!("{ROOT}.layers.1.mlp.experts.0.up_proj.weight"));
}

#[test]
fn the_rows_of_the_head_the_embedding_and_the_table_come_in_the_order_asked() {
    let mut source = CheckpointSource::open(fixture()).unwrap();
    let all: Vec<usize> = (0..256).collect();
    let some = [255, 0, 127, 128, 0, 1, 2];
    for rows in [source.head(), source.embedding()] {
        let whole = rows.gather(&all).unwrap();
        assert_eq!(rows.gather(&some).unwrap(), whole.select(Axis(0), &some));
        assert_eq!(rows.gather(&[]).unwrap().dim(), (0, 128));
    }

    let layer = source.layer(1).unwrap();
    let table = layer.ngram.as_ref().unwrap().hash().table();
    let (rows, width) = table.size();
    assert_eq!(width, 16);
    let all: Vec<usize> = (0..rows).collect();
    let some = [rows - 1, 0, 61, 62, 63, 0];
    let whole = table.gather(&all).unwrap();
    assert_eq!(table.gather(&some).unwrap(), whole.select(Axis(0), &some));
}

#[test]
fn the_hash_of_a_layer_comes_without_the_layer() {
    let mut source = CheckpointSource::open(fixture()).unwrap();
    let alone = source.ngram_hash(1).unwrap().unwrap();
    for index in [0, 2] {
        assert!(source.ngram_hash(index).unwrap().is_none());
    }
    let layer = source.layer(1).unwrap();
    let hash = layer.ngram.as_ref().unwrap().hash();
    let (tokens, _) = sequence("long");
    assert_eq!(alone.rows(&tokens), hash.rows(&tokens));
    assert_eq!(alone.embed(&tokens).unwrap(), hash.embed(&tokens).unwrap());
}

#[test]
#[should_panic(expected = "the row 256 is not below the number of rows, 256")]
fn a_row_outside_the_head_panics() {
    let _ = CheckpointSource::open(fixture()).unwrap().head().gather(&[0, 256]);
}

#[test]
fn a_matrix_can_be_quantized_or_not() {
    // `o_proj` of layer 2 is not quantized in the pack. Here the head is not either: it has the values that the pack
    // decodes to, so the logits are the same.
    let head = CheckpointSource::open(fixture()).unwrap();
    let head = head.head().gather(&(0..256).collect::<Vec<_>>()).unwrap();
    let directory = copy("plain_head", |model, _| {
        assert!(model.contains_key(&format!("{ROOT}.layers.2.self_attn.o_proj.weight")));
        for tensor in ["trellis", "suh", "svh", "mul1"] {
            model.remove(&format!("lm_head.{tensor}")).unwrap();
        }
        let bytes = head.iter().flat_map(|value| value.to_le_bytes()).collect();
        model.insert("lm_head.weight".to_owned(), (Dtype::F32, vec![256, 128], bytes));
    });
    let (tokens, _) = sequence("short");
    assert_eq!(
        logits(&mut CheckpointSource::open(directory).unwrap(), &tokens),
        logits(&mut CheckpointSource::open(fixture()).unwrap(), &tokens)
    );
}

#[test]
fn a_tied_head_is_the_quantized_embedding() {
    let directory = copy("tied_head", |model, _| {
        model.retain(|name, _| !name.starts_with("lm_head."))
    });
    let path = directory.join("config.json");
    let mut config: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    config["tie_word_embeddings"] = json!(true);
    fs::write(&path, serde_json::to_vec(&config).unwrap()).unwrap();
    let mut source = CheckpointSource::open(directory).unwrap();
    let all: Vec<usize> = (0..256).collect();
    let head = source.head().gather(&all).unwrap();
    assert_eq!(head, source.embedding().gather(&all).unwrap());
    let (tokens, _) = sequence("short");
    assert_eq!(logits(&mut source, &tokens).dim(), (3, 256));
}

#[test]
fn another_codebook_is_refused() {
    let name = format!("{ROOT}.layers.0.mlp.experts.2.up_proj");
    let error = refused("codebook", |model, _| {
        let marker = model.remove(&format!("{name}.mul1")).unwrap();
        model.insert(format!("{name}.mcg"), marker);
    });
    assert_eq!(
        error,
        CheckpointError::Codebook {
            name: format!("{name}.trellis")
        }
    );
    assert_eq!(
        error.to_string(),
        format!(
            "the tensor `{name}.trellis` has no tensor `mul1` beside it, and the reference decodes only that codebook"
        )
    );
}

#[test]
fn a_table_without_rows_is_refused() {
    let name = |part: usize| format!("{TABLE}.shard_{part}.trellis");
    let error = refused("no_rows", |_, table| {
        for part in 0..3 {
            let (_, shape, bytes) = table.get_mut(&name(part)).unwrap();
            shape[0] = 0;
            bytes.clear();
        }
    });
    assert_eq!(error, CheckpointError::NoRows { name: name(0) });
}

#[test]
fn sizes_that_are_not_of_the_format_are_refused() {
    // Cuts the last size of a tensor of 16-bit values to `size`.
    let cut = |(_, shape, bytes): &mut Stored, size: usize| {
        *shape.last_mut().unwrap() = size;
        bytes.truncate(2 * shape.iter().product::<usize>());
    };
    let name = format!("{ROOT}.layers.0.linear_attn.in_proj_z.trellis");
    let error = refused("rate", |model, _| cut(model.get_mut(&name).unwrap(), 8));
    let source = Exl3Error::Rate { words: 8 };
    assert_eq!(error, CheckpointError::Exl3 { name, source });

    let name = format!("{ROOT}.embed_tokens.trellis");
    let error = refused("embedding", |model, _| cut(model.get_mut(&name).unwrap(), 96));
    let source = Exl3Error::Ring { width: 256, words: 96 };
    assert_eq!(error, CheckpointError::Exl3 { name, source });

    let name = format!("{TABLE}.shard_0.trellis");
    let error = refused("table", |_, table| cut(table.get_mut(&name).unwrap(), 1));
    let source = Exl3Error::Ring { width: 16, words: 1 };
    assert_eq!(error, CheckpointError::Exl3 { name, source });

    // Another rate in one part of the table.
    let name = format!("{TABLE}.shard_2.trellis");
    let error = refused("table_part", |_, table| cut(table.get_mut(&name).unwrap(), 8));
    assert!(
        matches!(&error, CheckpointError::Shape { name: found, shape, .. } if *found == name && shape[1] == 8),
        "{error}"
    );

    let name = "lm_head.svh";
    let error = refused("scales", |model, _| cut(model.get_mut(name).unwrap(), 255));
    assert_eq!(
        error,
        CheckpointError::Shape {
            name: name.to_owned(),
            shape: vec![255],
            expected: vec![Some(256)]
        }
    );
}

#[test]
fn a_tensor_that_is_missing_or_left_over_is_refused() {
    let missing = |name: String| CheckpointError::Missing { name };
    assert_eq!(
        refused("no_table", |_, table| table.clear()),
        missing(format!("{TABLE}.layer_multipliers"))
    );
    let name = format!("{TABLE}.head_bias");
    assert_eq!(
        refused("no_bias", |_, table| drop(table.remove(&name))),
        missing(name.clone())
    );
    let name = "lm_head.suh";
    assert_eq!(
        refused("no_scales", |model, _| drop(model.remove(name))),
        missing(name.to_owned())
    );
    // A matrix whose `trellis` is missing has the name of the dense one, which could be there too.
    assert_eq!(
        refused("no_trellis", |model, _| drop(model.remove("lm_head.trellis"))),
        missing("lm_head.weight".to_owned())
    );

    let name = "lm_head.weight";
    let error = refused("both", |model, _| {
        let zeros = vec![0; 2 * 256 * 128];
        model.insert(name.to_owned(), (Dtype::F16, vec![256, 128], zeros));
    });
    assert_eq!(error, CheckpointError::Unexpected { name: name.to_owned() });
}

#[test]
fn every_row_of_the_table_has_the_bias_of_its_head() {
    // A bias that is larger by 1 makes each value of the rows of that head larger by 1, and no other value.
    let table_of = |directory: PathBuf| {
        let layer = CheckpointSource::open(directory).unwrap().layer(1).unwrap();
        let table = layer.ngram.as_ref().unwrap().hash().table().clone();
        let rows: Vec<usize> = (0..table.size().0).collect();
        table.gather(&rows).unwrap()
    };
    let offsets = tensors(&fixture().join(FILES[2])).remove(&format!("{TABLE}.head_offsets"));
    let (_, _, offsets) = offsets.unwrap();
    let offsets: Vec<i64> = offsets
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&offset| i64::from_le_bytes(offset))
        .collect();
    let before = table_of(fixture());
    let after = table_of(copy("bias", |_, table| {
        let (dtype, shape, bytes) = table.get_mut(&format!("{TABLE}.head_bias")).unwrap();
        assert_eq!((*dtype, shape[1]), (Dtype::F16, 16));
        for value in &mut bytes.as_chunks_mut::<2>().0[2 * 16..3 * 16] {
            *value = f16::from_f32(f16::from_le_bytes(*value).to_f32() + 1.0).to_le_bytes();
        }
    }));
    for (row, (before, after)) in before.outer_iter().zip(after.outer_iter()).enumerate() {
        let change = if (offsets[2]..offsets[3]).contains(&(row as i64)) {
            1.0
        } else {
            0.0
        };
        for (before, after) in before.iter().zip(after) {
            assert!((after - before - change).abs() < 1e-3, "row {row}: {before} to {after}");
        }
    }
}
