//! The tables of experts, and the names of the tensors of an expert.

use std::fs;
use std::path::{Path, PathBuf};

use inspiral_qwen4::checkpoint::expert_of;
use inspiral_qwen4::config::Config;
use inspiral_qwen4::expert_table::ExpertTable;

/// The configuration of the small pack: 3 layers of 4 experts.
fn config() -> Config {
    Config::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pack/config.json")).unwrap()
}

/// A file with a table.
fn file(name: &str, text: &str) -> PathBuf {
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join("expert_table");
    fs::create_dir_all(&directory).unwrap();
    let file = directory.join(name);
    fs::write(&file, text).unwrap();
    file
}

#[test]
fn a_table_has_the_experts_that_the_file_names() {
    let table = ExpertTable::read(file("some.json", "[[3, 0, 3], [], [1]]"), &config()).unwrap();
    let found: Vec<_> = (0..5)
        .flat_map(|layer| (0..6).map(move |expert| (layer, expert)))
        .filter(|&(layer, expert)| table.has(layer, expert))
        .collect();
    assert_eq!(found, [(0, 0), (0, 3), (2, 1)]);
    assert_eq!(table.len(), 3);
    assert!(!table.is_empty());

    let empty = ExpertTable::empty(&config());
    assert!(empty.is_empty());
    assert_eq!(
        ExpertTable::read(file("none.json", "[[], [], []]"), &config()).unwrap(),
        empty
    );
}

#[test]
fn a_file_that_is_not_a_table_of_the_model_is_refused() {
    for (text, expected) in [
        ("[[], []]", "the table has 2 layers, and the model has 3"),
        ("[[], [], [0, 4]]", "4 is not an expert of layer 2"),
        ("[[], [], [-1]]", "this is not a table of experts: invalid value"),
        ("[[", "this is not a table of experts: EOF"),
    ] {
        let file = file("refused.json", text);
        let error = ExpertTable::read(&file, &config()).unwrap_err().to_string();
        assert!(error.starts_with(&format!("{}: {expected}", file.display())), "{error}");
    }
    let error = ExpertTable::read("not/there.json", &config()).unwrap_err().to_string();
    assert!(
        error.starts_with("not/there.json: the table could not be read: "),
        "{error}"
    );
}

#[test]
fn the_name_of_a_tensor_gives_its_expert() {
    let text = "model.language_model.layers";
    for (name, expected) in [
        (format!("{text}.0.mlp.experts.7.up_proj.weight"), Some((0, 7))),
        (format!("{text}.39.mlp.experts.255.down_proj.trellis"), Some((39, 255))),
        (format!("{text}.0.mlp.experts.gate_up_proj"), None),
        (format!("{text}.0.mlp.shared_expert.up_proj.weight"), None),
        (format!("{text}.0.mlp.gate.weight"), None),
        ("mtp.layers.0.mlp.experts.7.up_proj.weight".to_owned(), None),
        ("lm_head.weight".to_owned(), None),
    ] {
        assert_eq!(expert_of(&name), expected, "{name}");
    }
}
