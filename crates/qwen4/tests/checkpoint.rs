//! The configuration and the tensors of the published model (`tests/data/qwen4`, written by
//! `oracle/checkpoint.py`), and the tensors of a published pack in the EXL3 format.

use std::fs;
use std::path::{Path, PathBuf};

use inspiral_exl3::Exl3Error;
use inspiral_loader::Dtype;
use inspiral_qwen4::checkpoint::{self, CheckpointError, HEAD, SKIPPED, TEXT};
use inspiral_qwen4::config::{AttentionKind, Config, ConfigError, LayerKind, Layout};
use inspiral_qwen4::gated_delta_net::{GatedDeltaNetConfig, OutputGate};
use inspiral_qwen4::gated_residual::GatedResidualConfig;
use inspiral_qwen4::ngram_embedding::NgramEmbeddingConfig;
use inspiral_qwen4::rope::Rope;
use inspiral_qwen4::sparse_attention::IndexerConfig;
use serde_json::{Value, json};

type Tensors = Vec<(String, Dtype, Vec<usize>)>;

const NGRAM: &str = "model.language_model.layers.1.ple.ple_embedding.";

fn path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/qwen4")
        .join(name)
}

fn published() -> Config {
    Config::read(path("config.json")).unwrap()
}

/// The published configuration with `change` made to its JSON.
fn changed(change: impl FnOnce(&mut Value)) -> Result<Config, ConfigError> {
    let mut value: Value = serde_json::from_str(&fs::read_to_string(path("config.json")).unwrap()).unwrap();
    change(&mut value);
    Config::from_json(&value.to_string())
}

/// The key of a [`ConfigError::Value`], and its message.
fn refused(result: Result<Config, ConfigError>) -> (&'static str, String) {
    match result {
        Err(error @ ConfigError::Value { key, .. }) => (key, error.to_string()),
        other => panic!("expected a refused value, got {other:?}"),
    }
}

/// The tensors of the published checkpoint.
fn tensors() -> Tensors {
    listed("tensors.txt")
}

/// The tensors of a published pack in the EXL3 format, but those that the reference skips.
fn pack() -> Tensors {
    listed("../pack/tensors.txt")
        .into_iter()
        .flat_map(|(name, dtype, shape)| {
            let names: Vec<String> = match name.split_once(".*.") {
                Some((layer, tensor)) => (0..256).map(|expert| format!("{layer}.{expert}.{tensor}")).collect(),
                None => vec![name],
            };
            names.into_iter().map(move |name| (name, dtype, shape.clone()))
        })
        .collect()
}

/// The published configuration with the `quantization_config` of a pack.
fn packed() -> Config {
    changed(|config| config["quantization_config"] = json!({ "quant_method": "exl3", "bits": 4.17 })).unwrap()
}

/// The tensors that the file `name` lists.
fn listed(name: &str) -> Tensors {
    fs::read_to_string(path(name))
        .unwrap()
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let fields: Vec<&str> = line.split('\t').collect();
            let [name, dtype, shape] = fields[..] else {
                panic!("not three fields: {line}")
            };
            let dtype = match dtype {
                "BF16" => Dtype::BF16,
                "F16" => Dtype::F16,
                "F32" => Dtype::F32,
                "I16" => Dtype::I16,
                "I32" => Dtype::I32,
                "I64" => Dtype::I64,
                other => panic!("a type that the list does not have: {other}"),
            };
            let shape = shape
                .split(',')
                .filter(|size| !size.is_empty())
                .map(|size| size.parse().unwrap())
                .collect();
            (name.to_owned(), dtype, shape)
        })
        .collect()
}

fn check(config: &Config, tensors: &Tensors) -> Result<(), CheckpointError> {
    checkpoint::check(
        config,
        tensors
            .iter()
            .map(|(name, dtype, shape)| (name.as_str(), *dtype, shape.as_slice())),
    )
}

fn find<'a>(tensors: &'a mut Tensors, name: &str) -> &'a mut (String, Dtype, Vec<usize>) {
    tensors.iter_mut().find(|(found, ..)| found == name).unwrap()
}

fn remove(tensors: &mut Tensors, name: &str) {
    let before = tensors.len();
    tensors.retain(|(found, ..)| found != name);
    assert_eq!(tensors.len(), before - 1, "{name}");
}

fn add(tensors: &mut Tensors, name: &str, shape: &[usize]) {
    tensors.push((name.to_owned(), Dtype::BF16, shape.to_vec()));
}

#[test]
fn reads_the_published_configuration() {
    let config = published();
    assert_eq!((config.hidden(), config.vocabulary()), (2048, 248_320));
    // Every fourth layer has the sparse attention; the second has the n-gram embedding (`ple_layer_ids` [2]).
    let expected: Vec<LayerKind> = (0..40)
        .map(|index| LayerKind {
            attention: if index % 4 == 3 {
                AttentionKind::Sparse
            } else {
                AttentionKind::GatedDeltaNet
            },
            ngram: index == 1,
        })
        .collect();
    assert_eq!(config.layers(), expected);
    assert!(!config.tied_head());
    assert_eq!(config.end_of_sequence(), 248_044);
    assert_eq!(config.top_k(), 8);
    assert_eq!(config.norm_eps(), 1e-6);
    // A quarter of each head of 256 values rotates: 32 pairs.
    assert_eq!(config.rope(), Rope::new(32, 1e7));
    let gated_residual = GatedResidualConfig {
        branches: 4,
        norm_eps: 1e-6,
    };
    assert_eq!(config.gated_residual(), gated_residual);
    let gated_delta_net = GatedDeltaNetConfig {
        key_heads: 16,
        norm_eps: 1e-6,
        output_gate: OutputGate::Sigmoid,
    };
    assert_eq!(config.gated_delta_net(), gated_delta_net);
    let indexer = IndexerConfig {
        block: 4,
        budget: 2048,
        norm_eps: 1e-6,
    };
    assert_eq!(config.indexer(), indexer);
    let ngram = NgramEmbeddingConfig {
        branches: 4,
        norm_eps: 1e-6,
    };
    assert_eq!(config.ngram_embedding(), ngram);
}

#[test]
fn the_published_checkpoint_fits_its_configuration() {
    let tensors = tensors();
    let skipped = tensors
        .iter()
        .filter(|(name, ..)| SKIPPED.iter().any(|prefix| name.starts_with(prefix)))
        .count();
    let text = tensors
        .iter()
        .filter(|(name, ..)| name.starts_with(TEXT) || name == HEAD)
        .count();
    // 40 layers of 24 tensors; the n-gram embedding's 9 and its table's 128 parts; the embedding, the mixer's 3
    // and the head.
    assert_eq!(text, 40 * 24 + 9 + 128 + 1 + 3 + 1);
    assert_eq!((tensors.len(), skipped + text), (1466, 1466));
    assert_eq!(check(&published(), &tensors), Ok(()));
}

#[test]
fn a_published_pack_fits_its_configuration() {
    let tensors = pack();
    // 40 layers of 256 experts with 3 matrices of 4 tensors each.
    assert!(tensors.len() > 40 * 256 * 3 * 4);
    assert_eq!(packed().layout(), Layout::Exl3);
    assert_eq!(check(&packed(), &tensors), Ok(()));
    // Each layout is read with its own configuration only.
    assert!(matches!(
        check(&published(), &tensors),
        Err(CheckpointError::Missing { .. })
    ));
    assert!(matches!(
        check(&packed(), &self::tensors()),
        Err(CheckpointError::Missing { .. })
    ));
}

/// The error of the check of the published pack with `change` made to its tensors.
fn pack_refused(config: &Config, change: impl FnOnce(&mut Tensors)) -> CheckpointError {
    let mut tensors = pack();
    change(&mut tensors);
    check(config, &tensors).unwrap_err()
}

/// The name of a tensor, a shape, and the shape that an error gives as expected.
type Case<'a> = (String, &'a [usize], &'a [Option<usize>]);

#[test]
fn a_quantized_tensor_of_another_shape_or_type_is_refused() {
    let attention = "model.language_model.layers.0.linear_attn.in_proj_qkv";
    let table = format!("{NGRAM}ngram_embedding");
    // The tensor, a shape that it must not have, and the shape that it must have.
    let cases: [Case<'_>; 9] = [
        (
            format!("{attention}.trellis"),
            &[512, 128, 128],
            &[Some(128), Some(512), None],
        ),
        (
            format!("{attention}.trellis"),
            &[128, 504, 128],
            &[Some(128), Some(512), None],
        ),
        (
            format!("{attention}.trellis"),
            &[128, 512],
            &[Some(128), Some(512), None],
        ),
        (format!("{attention}.suh"), &[2047], &[Some(2048)]),
        (format!("{attention}.svh"), &[2048], &[Some(8192)]),
        (
            "model.language_model.embed_tokens.trellis".to_owned(),
            &[248_319, 776],
            &[Some(248_320), None],
        ),
        (
            "model.language_model.embed_tokens.signs".to_owned(),
            &[8, 128],
            &[Some(8), Some(256)],
        ),
        (format!("{table}.head_bias"), &[15, 128], &[Some(16), Some(128)]),
        (format!("{table}.head_bias"), &[16, 127], &[Some(16), Some(128)]),
    ];
    for (name, shape, expected) in cases {
        let error = pack_refused(&packed(), |tensors| find(tensors, &name).2 = shape.to_vec());
        let shape = shape.to_vec();
        let expected = expected.to_vec();
        assert_eq!(error, CheckpointError::Shape { name, shape, expected });
    }

    for name in [
        format!("{attention}.trellis"),
        format!("{table}.shard_5.trellis"),
        "model.language_model.embed_tokens.trellis".to_owned(),
    ] {
        let error = pack_refused(&packed(), |tensors| find(tensors, &name).1 = Dtype::F16);
        let (dtype, expected) = (Dtype::F16, "I16");
        assert_eq!(error, CheckpointError::Dtype { name, dtype, expected });
    }

    // 8 rings have 777 values of 16 bits, which 8 does not divide.
    let name = "model.language_model.embed_tokens.trellis";
    let error = pack_refused(&packed(), |tensors| find(tensors, name).2 = vec![248_320, 777]);
    let source = Exl3Error::Ring {
        width: 2048,
        words: 777,
    };
    let name = name.to_owned();
    assert_eq!(error, CheckpointError::Exl3 { name, source });
}

#[test]
fn a_quantized_matrix_that_was_extended_is_refused() {
    // A matrix with 500 outputs or inputs, which ExLlamaV3 extends to 512.
    let config = changed(|config| {
        config["quantization_config"] = json!({ "quant_method": "exl3" });
        config["text_config"]["shared_expert_intermediate_size"] = json!(500);
    });
    let error = pack_refused(&config.unwrap(), |_| ());
    let name = "model.language_model.layers.0.mlp.shared_expert.gate_proj.trellis";
    let extended = |name: &str, shape| CheckpointError::Extended {
        name: name.to_owned(),
        shape,
    };
    assert_eq!(error, extended(name, [500, 2048]));
    assert_eq!(
        error.to_string(),
        format!(
            "the tensor `{name}` is in the place of a matrix of shape [500, 2048], and the reference reads a quantized \
             matrix only if its sizes are multiples of 128"
        )
    );

    // The same for the inputs alone: the two matrices before `down_proj` are not quantized here.
    let config = changed(|config| {
        config["quantization_config"] = json!({ "quant_method": "exl3" });
        config["text_config"]["shared_expert_intermediate_size"] = json!(500);
    });
    let error = pack_refused(&config.unwrap(), |tensors| {
        for matrix in ["gate_proj", "up_proj"] {
            let stem = format!("model.language_model.layers.0.mlp.shared_expert.{matrix}");
            tensors.retain(|(name, ..)| !name.starts_with(&stem));
            add(tensors, &format!("{stem}.weight"), &[500, 2048]);
        }
    });
    let name = "model.language_model.layers.0.mlp.shared_expert.down_proj.trellis";
    assert_eq!(error, extended(name, [2048, 500]));
}

#[test]
fn quantized_tensors_are_not_of_the_published_layout() {
    let mut tensors = tensors();
    remove(&mut tensors, HEAD);
    tensors.extend(pack().into_iter().filter(|(name, ..)| name.starts_with("lm_head.")));
    assert_eq!(
        check(&published(), &tensors),
        Err(CheckpointError::Missing { name: HEAD.to_owned() })
    );
}

#[test]
fn sizes_far_larger_than_the_checkpoint_are_refused() {
    // The check must not make a list of so many experts, or so many signs.
    let config = changed(|config| {
        config["quantization_config"] = json!({ "quant_method": "exl3" });
        config["text_config"]["num_experts"] = json!(1_u64 << 40);
    });
    let error = pack_refused(&config.unwrap(), |tensors| {
        for (name, _, shape) in tensors {
            if name.ends_with("mlp.gate.weight") {
                shape[0] = 1 << 40;
            }
        }
    });
    let name = "model.language_model.layers.0.mlp.experts.256.gate_proj.weight".to_owned();
    assert_eq!(error, CheckpointError::Missing { name });

    let config = changed(|config| {
        config["quantization_config"] = json!({ "quant_method": "exl3" });
        config["text_config"]["hidden_size"] = json!(1_u64 << 62);
    });
    let error = pack_refused(&config.unwrap(), |tensors| {
        find(tensors, "model.language_model.embed_tokens.signs").2[0] = 1 << 54;
        find(tensors, "model.language_model.embed_tokens.trellis").2[1] = 97 << 54;
    });
    // The embedding fits, and the first tensor after it does not.
    assert!(
        matches!(&error, CheckpointError::Shape { name, .. } if !name.contains("embed_tokens")),
        "{error}"
    );
}

#[test]
fn another_quantization_is_refused() {
    let (key, message) = refused(changed(|config| {
        config["quantization_config"] = json!({ "quant_method": "gptq" });
    }));
    assert_eq!(key, "quantization_config.quant_method");
    assert!(message.contains("`gptq`") && message.contains("`exl3`"), "{message}");
}

#[test]
fn a_missing_tensor_is_refused() {
    let mut tensors = tensors();
    let name = "model.language_model.layers.39.self_attn.indexer.index_qk_proj.weight";
    remove(&mut tensors, name);
    let error = check(&published(), &tensors).unwrap_err();
    assert_eq!(error, CheckpointError::Missing { name: name.to_owned() });
    assert_eq!(error.to_string(), format!("the checkpoint has no tensor `{name}`"));

    // The head is a tensor of its own unless the configuration ties it to the embedding.
    let mut tensors = self::tensors();
    remove(&mut tensors, HEAD);
    let error = check(&published(), &tensors).unwrap_err();
    assert_eq!(error, CheckpointError::Missing { name: HEAD.to_owned() });
}

#[test]
fn a_tensor_of_another_shape_is_refused() {
    let mut tensors = tensors();
    let name = "model.language_model.layers.0.linear_attn.in_proj_z.weight";
    find(&mut tensors, name).2 = vec![4096, 2047];
    let error = check(&published(), &tensors).unwrap_err();
    let expected = CheckpointError::Shape {
        name: name.to_owned(),
        shape: vec![4096, 2047],
        expected: vec![Some(4096), Some(2048)],
    };
    assert_eq!(error, expected);
    assert_eq!(
        error.to_string(),
        format!("the tensor `{name}` has the shape [4096, 2047], expected [4096, 2048]")
    );

    // Another rank.
    let mut tensors = self::tensors();
    let name = "model.language_model.layers.3.mlp.experts.down_proj";
    find(&mut tensors, name).2 = vec![256 * 2048, 512];
    let error = check(&published(), &tensors).unwrap_err();
    assert!(matches!(error, CheckpointError::Shape { name: found, .. } if found == name));
}

#[test]
fn a_tensor_of_another_type_is_refused() {
    let mut tensors = tensors();
    let name = format!("{NGRAM}layer_multipliers");
    find(&mut tensors, &name).1 = Dtype::F32;
    let error = check(&published(), &tensors).unwrap_err();
    let expected = CheckpointError::Dtype {
        name: name.clone(),
        dtype: Dtype::F32,
        expected: "I64",
    };
    assert_eq!(error, expected);
    assert_eq!(
        error.to_string(),
        format!("the tensor `{name}` has the type F32, expected I64")
    );

    let mut tensors = self::tensors();
    let name = "model.language_model.embed_tokens.weight";
    find(&mut tensors, name).1 = Dtype::I64;
    let error = check(&published(), &tensors).unwrap_err();
    assert_eq!(
        error.to_string(),
        format!("the tensor `{name}` has the type I64, expected BF16, F16 or F32")
    );

    // F16 and F32 are read as well as BF16.
    let mut tensors = self::tensors();
    find(&mut tensors, HEAD).1 = Dtype::F32;
    find(&mut tensors, name).1 = Dtype::F16;
    assert_eq!(check(&published(), &tensors), Ok(()));
}

#[test]
fn a_tensor_outside_the_text_model_is_refused_unless_it_is_skipped() {
    for name in [
        "model.language_model.layers.40.mlp.gate.weight",
        "model.language_model.norm.weight",
        "model.extra",
        "mtpx.weight",
    ] {
        let mut tensors = tensors();
        add(&mut tensors, name, &[2048]);
        let error = check(&published(), &tensors).unwrap_err();
        assert_eq!(error, CheckpointError::Unexpected { name: name.to_owned() });
        assert_eq!(
            error.to_string(),
            format!("the tensor `{name}` is not one of the model")
        );
    }
    let mut tensors = tensors();
    add(&mut tensors, "model.visual.extra.weight", &[1]);
    add(&mut tensors, "mtp.layers.1.extra.weight", &[1]);
    assert_eq!(check(&published(), &tensors), Ok(()));
}

#[test]
fn a_missing_tensor_comes_before_an_unexpected_one() {
    let mut tensors = tensors();
    add(&mut tensors, "model.extra", &[1]);
    remove(&mut tensors, HEAD);
    let error = check(&published(), &tensors).unwrap_err();
    assert_eq!(error, CheckpointError::Missing { name: HEAD.to_owned() });
}

#[test]
fn experts_written_one_by_one_are_refused() {
    // The layout of transformers' `save_pretrained`: each expert's matrices apart.
    let mut tensors = tensors();
    let prefix = "model.language_model.layers.0.mlp.experts.";
    remove(&mut tensors, &format!("{prefix}gate_up_proj"));
    remove(&mut tensors, &format!("{prefix}down_proj"));
    for expert in 0..256 {
        add(
            &mut tensors,
            &format!("{prefix}{expert}.gate_proj.weight"),
            &[512, 2048],
        );
        add(&mut tensors, &format!("{prefix}{expert}.up_proj.weight"), &[512, 2048]);
        add(
            &mut tensors,
            &format!("{prefix}{expert}.down_proj.weight"),
            &[2048, 512],
        );
    }
    let error = check(&published(), &tensors).unwrap_err();
    assert_eq!(
        error,
        CheckpointError::Missing {
            name: format!("{prefix}gate_up_proj")
        }
    );
}

#[test]
fn the_parts_of_the_ngram_table_have_every_number_and_the_rows_of_the_first() {
    let part = |number: usize| format!("{NGRAM}ngram_embedding.shard_{number}.weight");

    let mut tensors = tensors();
    remove(&mut tensors, &part(127));
    assert_eq!(
        check(&published(), &tensors).unwrap_err(),
        CheckpointError::Missing { name: part(127) }
    );

    let mut tensors = self::tensors();
    add(&mut tensors, &part(128), &[1_250_028, 128]);
    assert_eq!(
        check(&published(), &tensors).unwrap_err(),
        CheckpointError::Unexpected { name: part(128) }
    );

    // A part with another number of rows than the first.
    let mut tensors = self::tensors();
    find(&mut tensors, &part(5)).2 = vec![1_250_027, 128];
    let expected = CheckpointError::Shape {
        name: part(5),
        shape: vec![1_250_027, 128],
        expected: vec![Some(1_250_028), Some(128)],
    };
    assert_eq!(check(&published(), &tensors).unwrap_err(), expected);

    // The last part may have fewer rows, as when the rows of the table do not divide by the number of parts, but
    // not none and not more.
    let mut tensors = self::tensors();
    find(&mut tensors, &part(127)).2 = vec![1_250_000, 128];
    assert_eq!(check(&published(), &tensors), Ok(()));
    for rows in [0, 1_250_029] {
        find(&mut tensors, &part(127)).2 = vec![rows, 128];
        let expected = CheckpointError::Shape {
            name: part(127),
            shape: vec![rows, 128],
            expected: vec![Some(1_250_028), Some(128)],
        };
        assert_eq!(check(&published(), &tensors).unwrap_err(), expected);
    }
    let mut tensors = self::tensors();
    find(&mut tensors, &part(126)).2 = vec![1_250_000, 128];
    let error = check(&published(), &tensors).unwrap_err();
    assert!(
        matches!(&error, CheckpointError::Shape { name, .. } if *name == part(126)),
        "{error}"
    );

    // The first part may have any number of rows; its rows have the size of one head of the table.
    let mut tensors = self::tensors();
    for number in 0..128 {
        find(&mut tensors, &part(number)).2 = vec![7, 128];
    }
    assert_eq!(check(&published(), &tensors), Ok(()));
    find(&mut tensors, &part(0)).2 = vec![7, 64];
    let error = check(&published(), &tensors).unwrap_err();
    assert_eq!(
        error.to_string(),
        format!("the tensor `{}` has the shape [7, 64], expected [_, 128]", part(0))
    );
}

#[test]
fn an_ngram_table_without_rows_is_refused() {
    let part = |number: usize| format!("{NGRAM}ngram_embedding.shard_{number}.weight");
    // Every part is empty, so the parts agree with one another.
    let mut tensors = tensors();
    for number in 0..128 {
        find(&mut tensors, &part(number)).2 = vec![0, 128];
    }
    let error = check(&published(), &tensors).unwrap_err();
    assert_eq!(error, CheckpointError::NoRows { name: part(0) });
    assert_eq!(
        error.to_string(),
        format!(
            "the tensor `{}`, the first part of an n-gram table, has no rows",
            part(0)
        )
    );

    // A table in one part.
    let config = changed(|value| value["text_config"]["split_ngram_parts"] = json!(1)).unwrap();
    for number in 1..128 {
        remove(&mut tensors, &part(number));
    }
    assert_eq!(
        check(&config, &tensors).unwrap_err(),
        CheckpointError::NoRows { name: part(0) }
    );
    find(&mut tensors, &part(0)).2 = vec![1, 128];
    assert_eq!(check(&config, &tensors), Ok(()));
}

/// The shape of the named tensor in the error that the published checkpoint gives for the changed configuration.
fn expected_shape(change: impl FnOnce(&mut Value)) -> (String, Vec<Option<usize>>) {
    match check(&changed(change).unwrap(), &tensors()) {
        Err(CheckpointError::Shape { name, expected, .. }) => (name, expected),
        other => panic!("expected a shape error, got {other:?}"),
    }
}

#[test]
fn the_shapes_follow_the_configuration() {
    // Each size comes from the configuration, not from the published values.
    let (name, shape) = expected_shape(|value| {
        value["text_config"]["ngram_size"] = json!(5);
        value["text_config"]["heads_per_ngram"] = json!(4);
    });
    assert_eq!((name, shape), (format!("{NGRAM}layer_multipliers"), vec![Some(5)]));
    let (name, shape) = expected_shape(|value| value["text_config"]["heads_per_ngram"] = json!(4));
    assert_eq!(
        (name, shape),
        (format!("{NGRAM}ngram_heads_vocab_sizes"), vec![Some(8)])
    );
    let (name, shape) = expected_shape(|value| value["text_config"]["ple_conv_kernel_size"] = json!(3));
    let conv = "model.language_model.layers.1.ple.conv1d.weight";
    assert_eq!((name.as_str(), shape), (conv, vec![Some(8192), Some(1), Some(3)]));
    let (name, shape) = expected_shape(|value| value["text_config"]["hc_count"] = json!(2));
    let norm = "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight";
    assert_eq!((name.as_str(), shape), (norm, vec![Some(4096)]));
    let (name, shape) = expected_shape(|value| value["text_config"]["indexer_n_heads"] = json!(8));
    let indexer = "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight";
    assert_eq!((name.as_str(), shape), (indexer, vec![Some(9 * 128), Some(2048)]));
    let (name, shape) = expected_shape(|value| value["text_config"]["linear_num_value_heads"] = json!(16));
    let qkv = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight";
    assert_eq!((name.as_str(), shape), (qkv, vec![Some(2 * 2048 + 2048), Some(2048)]));
    let (name, shape) = expected_shape(|value| value["text_config"]["moe_intermediate_size"] = json!(256));
    let gate_up = "model.language_model.layers.0.mlp.experts.gate_up_proj";
    assert_eq!(
        (name.as_str(), shape),
        (gate_up, vec![Some(256), Some(512), Some(2048)])
    );
}

#[test]
fn tie_word_embeddings_at_the_top_ties_the_head() {
    // The value in `text_config` does not count, as in transformers.
    let tied = changed(|value| value["tie_word_embeddings"] = json!(true)).unwrap();
    assert!(tied.tied_head());
    let mut tensors = tensors();
    assert_eq!(
        check(&tied, &tensors).unwrap_err(),
        CheckpointError::Unexpected { name: HEAD.to_owned() }
    );
    remove(&mut tensors, HEAD);
    assert_eq!(check(&tied, &tensors), Ok(()));

    // A missing value is false.
    let not_tied = changed(|value| {
        value.as_object_mut().unwrap().remove("tie_word_embeddings");
        value["text_config"]["tie_word_embeddings"] = json!(true);
    })
    .unwrap();
    assert!(!not_tied.tied_head());
    assert_eq!(check(&not_tied, &self::tensors()), Ok(()));
}

#[test]
fn values_that_the_reference_does_not_implement_are_refused() {
    let (key, message) = refused(changed(|value| value["text_config"]["hidden_act"] = json!("gelu")));
    assert_eq!(key, "text_config.hidden_act");
    assert_eq!(
        message,
        "`text_config.hidden_act` is `gelu`, and the reference has only `silu`"
    );

    let cases: [(&str, &str, Value); 6] = [
        ("model_type", "", json!("qwen3_moe")),
        ("text_config.model_type", "model_type", json!("qwen4_moe_vision")),
        ("text_config.attention_bias", "attention_bias", json!(true)),
        ("text_config.indexer_kv_heads", "indexer_kv_heads", json!(2)),
        ("text_config.output_gate_type", "output_gate_type", json!("tanh")),
        ("text_config.norm_topk_prob", "norm_topk_prob", json!(false)),
    ];
    for (expected, field, new) in cases {
        let result = changed(|value| {
            if field.is_empty() {
                value[expected] = new;
            } else {
                value["text_config"][field] = new;
            }
        });
        assert_eq!(refused(result).0, expected);
    }
    let result = changed(|value| value["text_config"]["rope_parameters"]["rope_type"] = json!("yarn"));
    assert_eq!(refused(result).0, "text_config.rope_parameters.rope_type");

    // The published file has no `norm_topk_prob`; true is the reference's.
    changed(|value| value["text_config"]["norm_topk_prob"] = json!(true)).unwrap();
}

#[test]
fn sizes_that_the_parts_would_refuse_are_refused() {
    let cases: [(&str, Value, &str); 4] = [
        (
            "num_experts_per_tok",
            json!(257),
            "`text_config.num_experts_per_tok` is 257, and there are 256 experts",
        ),
        (
            "num_attention_heads",
            json!(15),
            "`text_config.num_attention_heads` is 15, and it must be a multiple of `num_key_value_heads` (2)",
        ),
        (
            "linear_num_value_heads",
            json!(24),
            "`text_config.linear_num_value_heads` is 24, and it must be a multiple of `linear_num_key_heads` (16)",
        ),
        (
            "indexer_budget",
            json!(2050),
            "`text_config.indexer_budget` is 2050, and it must be a multiple of `indexer_compress_ratio` (4)",
        ),
    ];
    for (field, new, expected) in cases {
        let (_, message) = refused(changed(|value| value["text_config"][field] = new));
        assert_eq!(message, expected);
    }
    let (key, message) = refused(changed(|value| value["text_config"]["indexer_head_dim"] = json!(32)));
    assert_eq!(key, "text_config.indexer_head_dim");
    assert_eq!(
        message,
        "`text_config.indexer_head_dim` is 32, and 64 values of a head rotate, in the indexer too"
    );
    // Every expert for each token, and an indexer head that just holds the rotation.
    changed(|value| value["text_config"]["num_experts_per_tok"] = json!(256)).unwrap();
    changed(|value| value["text_config"]["indexer_head_dim"] = json!(64)).unwrap();
}

#[test]
fn the_layers_follow_layer_types_and_ple_layer_ids() {
    let result = changed(|value| {
        value["text_config"]["layer_types"].as_array_mut().unwrap().pop();
    });
    let (key, message) = refused(result);
    assert_eq!(key, "text_config.layer_types");
    assert_eq!(
        message,
        "`text_config.layer_types` has 39 entries, and `num_hidden_layers` is 40"
    );

    let result = changed(|value| value["text_config"]["layer_types"][5] = json!("sliding_attention"));
    assert_eq!(
        refused(result),
        (
            "text_config.layer_types",
            "`text_config.layer_types` has `sliding_attention`, and the reference has `linear_attention`, and \
             `full_attention` or `indexed_attention` for the sparse attention"
                .to_owned()
        )
    );
    // transformers writes the sparse attention as `indexed_attention`.
    let config = changed(|value| {
        value["text_config"]["layer_types"][3] = json!("indexed_attention");
        value["text_config"]["layer_types"][4] = json!("indexed_attention");
    })
    .unwrap();
    let published = published();
    let kinds = |config: &Config| config.layers().iter().map(|layer| layer.attention).collect::<Vec<_>>();
    let mut expected = kinds(&published);
    expected[4] = AttentionKind::Sparse;
    assert_eq!(kinds(&config), expected);
    assert_eq!(expected[3], AttentionKind::Sparse);

    for ids in [json!([0]), json!([41]), json!([2, 2])] {
        let result = changed(|value| value["text_config"]["ple_layer_ids"] = ids);
        assert_eq!(refused(result).0, "text_config.ple_layer_ids");
    }
    // Layer 40 is the last, and a model may have no n-gram embedding.
    let config = changed(|value| value["text_config"]["ple_layer_ids"] = json!([40, 1])).unwrap();
    let ngrams: Vec<usize> = (0..40).filter(|&index| config.layers()[index].ngram).collect();
    assert_eq!(ngrams, [0, 39]);
    let config = changed(|value| value["text_config"]["ple_layer_ids"] = json!([])).unwrap();
    assert!(config.layers().iter().all(|layer| !layer.ngram));
}

#[test]
fn the_rotation_follows_partial_rotary_factor() {
    // Missing at both places: every value of a head rotates, as in transformers. The indexer's heads must hold them.
    let config = changed(|value| {
        let text = &mut value["text_config"];
        text["indexer_head_dim"] = json!(256);
        text.as_object_mut().unwrap().remove("partial_rotary_factor");
        text["rope_parameters"]
            .as_object_mut()
            .unwrap()
            .remove("partial_rotary_factor");
    })
    .unwrap();
    assert_eq!(config.rope(), Rope::new(128, 1e7));

    // Only at the top of the text model.
    let config = changed(|value| {
        value["text_config"]["rope_parameters"]
            .as_object_mut()
            .unwrap()
            .remove("partial_rotary_factor");
        value["text_config"]["partial_rotary_factor"] = json!(0.5);
    })
    .unwrap();
    assert_eq!(config.rope(), Rope::new(64, 1e7));

    let (key, message) = refused(changed(|value| {
        value["text_config"]["partial_rotary_factor"] = json!(0.5)
    }));
    assert_eq!(key, "text_config.partial_rotary_factor");
    assert_eq!(
        message,
        "`text_config.partial_rotary_factor` is 0.5, and `text_config.rope_parameters.partial_rotary_factor` is 0.25"
    );

    // Of the 256 values of a head: 76.8 values, none, 1, 3 and 384.
    for factor in [0.3, 0.0, 1.0 / 256.0, 3.0 / 256.0, 1.5] {
        let result = changed(|value| {
            value["text_config"]["partial_rotary_factor"] = json!(factor);
            value["text_config"]["rope_parameters"]["partial_rotary_factor"] = json!(factor);
        });
        assert_eq!(refused(result).0, "text_config.rope_parameters.partial_rotary_factor");
    }

    // An error names the key that gives the factor.
    let result = changed(|value| {
        value["text_config"]["rope_parameters"]
            .as_object_mut()
            .unwrap()
            .remove("partial_rotary_factor");
        value["text_config"]["partial_rotary_factor"] = json!(0.3);
    });
    assert_eq!(refused(result).0, "text_config.partial_rotary_factor");
    let (key, message) = refused(changed(|value| {
        let text = &mut value["text_config"];
        text.as_object_mut().unwrap().remove("partial_rotary_factor");
        text["rope_parameters"]
            .as_object_mut()
            .unwrap()
            .remove("partial_rotary_factor");
        text["head_dim"] = json!(255);
    }));
    assert_eq!(key, "text_config.head_dim");
    assert_eq!(
        message,
        "`text_config.head_dim` is 255 with no `partial_rotary_factor`, so all 255 values of a head would rotate, and \
         the reference rotates a whole and even number of them, at least 2"
    );
}

#[test]
fn a_missing_or_null_output_gate_is_silu() {
    let config = changed(|value| value["text_config"]["output_gate_type"] = Value::Null).unwrap();
    assert_eq!(config.gated_delta_net().output_gate, OutputGate::Silu);
    let config = changed(|value| {
        value["text_config"].as_object_mut().unwrap().remove("output_gate_type");
    })
    .unwrap();
    assert_eq!(config.gated_delta_net().output_gate, OutputGate::Silu);
}

#[test]
fn numbers_that_cannot_be_used_are_refused() {
    for eps in [json!(0.0), json!(1e-50), json!(-1e-6)] {
        let result = changed(|value| value["text_config"]["rms_norm_eps"] = eps);
        assert_eq!(refused(result).0, "text_config.rms_norm_eps");
    }
    let result = changed(|value| value["text_config"]["rope_parameters"]["rope_theta"] = json!(1e40));
    assert_eq!(refused(result).0, "text_config.rope_parameters.rope_theta");

    let result = changed(|value| value["text_config"]["ngram_size"] = json!(1));
    assert_eq!(refused(result).0, "text_config.ngram_size");
    // 2048 values for 16 heads: 2047 is not a multiple of them.
    let (key, message) = refused(changed(|value| value["text_config"]["ple_embed_dim"] = json!(2047)));
    assert_eq!(key, "text_config.ple_embed_dim");
    assert_eq!(
        message,
        "`text_config.ple_embed_dim` is 2047, and it must be a multiple of the 16 heads (2 sizes of n-grams times \
         `heads_per_ngram`)"
    );

    let (key, message) = refused(changed(|value| value["text_config"]["num_experts"] = json!(0)));
    assert_eq!(
        (key, message.as_str()),
        ("text_config.num_experts", "`text_config.num_experts` is 0")
    );
}

#[test]
fn a_missing_value_or_another_json_type_is_refused() {
    let result = changed(|value| {
        value["text_config"].as_object_mut().unwrap().remove("hidden_size");
    });
    let Err(error @ ConfigError::Json { .. }) = result else {
        panic!("expected a JSON error, got {result:?}")
    };
    assert!(error.to_string().contains("missing field `hidden_size`"), "{error}");

    // A list of end-of-sequence tokens: the n-gram hash takes one.
    let result = changed(|value| value["text_config"]["eos_token_id"] = json!([248_044, 248_046]));
    assert!(matches!(result, Err(ConfigError::Json { .. })), "{result:?}");

    assert!(matches!(Config::from_json("{"), Err(ConfigError::Json { .. })));
    let error = Config::read(path("missing.json")).unwrap_err();
    assert!(matches!(&error, ConfigError::Io { path: found, .. } if *found == path("missing.json")));
}
