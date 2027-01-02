//! The tokenizer of GLM-5.3-Flash against its reference, the library Hugging Face tokenizers with the model's
//! `tokenizer.json` (data from `oracle/tokenizer_glm.py`).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use inspiral_tokenizer::glm::{self, BASE_TOKENS, CONTROLS, MODEL_ROWS};
use inspiral_tokenizer::{Tokenizer, TokenizerError, Vocabulary};

fn path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join(name)
}

/// The model's tokenizer, read once for all tests of this file.
fn tokenizer() -> &'static Tokenizer {
    static TOKENIZER: OnceLock<Tokenizer> = OnceLock::new();
    TOKENIZER.get_or_init(|| {
        let file = fs::read_to_string(path("data/glm/vocabulary.tiktoken")).unwrap();
        glm::tokenizer(Vocabulary::parse(&file).unwrap()).unwrap()
    })
}

/// The fields after the kind of each line of the fixture that has this kind.
fn cases(kind: &str) -> Vec<Vec<String>> {
    let fixture = fs::read_to_string(path("fixtures/glm.txt")).unwrap();
    fixture
        .lines()
        .filter(|line| !line.starts_with('#'))
        .filter_map(|line| {
            let mut fields = line.split('\t');
            (fields.next() == Some(kind)).then(|| fields.map(str::to_string).collect())
        })
        .collect()
}

fn hex(field: &str) -> Vec<u8> {
    assert!(field.len().is_multiple_of(2), "{field}");
    (0..field.len())
        .step_by(2)
        .map(|start| u8::from_str_radix(&field[start..start + 2], 16).unwrap())
        .collect()
}

fn ids(field: &str) -> Vec<u32> {
    if field == "-" {
        return Vec::new();
    }
    field.split(',').map(|id| id.parse().unwrap()).collect()
}

#[test]
fn the_control_tokens_are_those_of_the_reference() {
    let tokenizer = tokenizer();
    let controls = cases("control");
    assert_eq!(controls.len(), CONTROLS.len());
    assert_eq!(tokenizer.vocab_size(), BASE_TOKENS + CONTROLS.len());
    for (index, fields) in controls.iter().enumerate() {
        let [id, name] = fields.as_slice() else {
            panic!("a control line has two fields: {fields:?}");
        };
        let id: u32 = id.parse().unwrap();
        assert_eq!(id as usize, BASE_TOKENS + index, "{name}");
        assert_eq!(tokenizer.control(name), Some(id), "{name}");
        assert_eq!(tokenizer.control_name(id), Some(name.as_str()), "{id}");
    }
}

#[test]
fn texts_encode_as_the_reference_encodes_them() {
    let tokenizer = tokenizer();
    let texts = cases("text");
    assert!(texts.len() > 900, "the fixture has {} texts", texts.len());
    for fields in &texts {
        let [text, ordinary, with_controls] = fields.as_slice() else {
            panic!("a text line has three fields: {fields:?}");
        };
        let text = String::from_utf8(hex(text)).unwrap();
        let encoded = tokenizer.encode_text(&text).unwrap();
        assert_eq!(encoded, ids(ordinary), "as text only: {text:?}");
        let with_controls_encoded = tokenizer.encode_with_controls(&text).unwrap();
        assert_eq!(
            with_controls_encoded,
            ids(with_controls),
            "with control tokens: {text:?}"
        );
        // A control token decodes to its string, so both encodings decode to the text.
        assert_eq!(tokenizer.decode(&encoded).unwrap(), text.as_bytes(), "{text:?}");
        assert_eq!(
            tokenizer.decode(&with_controls_encoded).unwrap(),
            text.as_bytes(),
            "{text:?}"
        );
    }
}

#[test]
fn ids_decode_as_the_reference_decodes_them() {
    let tokenizer = tokenizer();
    let cases = cases("decode");
    assert_eq!(cases.len(), 200);
    for fields in &cases {
        let [values, expected] = fields.as_slice() else {
            panic!("a decode line has two fields: {fields:?}");
        };
        let values = ids(values);
        let bytes = tokenizer.decode(&values).unwrap();
        // The reference replaces invalid UTF-8 with U+FFFD, as `from_utf8_lossy` does.
        let expected = String::from_utf8(hex(expected)).unwrap();
        assert_eq!(String::from_utf8_lossy(&bytes), expected, "{values:?}");
    }
    // The model has more ids than there are tokens. The reference decodes such an id to nothing; here it is an error.
    for id in [154_856, MODEL_ROWS as u32 - 1] {
        assert_eq!(tokenizer.decode(&[id]), Err(TokenizerError::Token { id }));
    }
}

/// `tokenizer.json` itself has 20 MB and is not in the repository. To run this test, name the file of a downloaded
/// model in `GLM_TOKENIZER_JSON`.
#[test]
#[ignore = "needs the model's tokenizer.json"]
fn the_file_of_the_model_gives_the_same_tokenizer() {
    let file = env::var("GLM_TOKENIZER_JSON").expect("GLM_TOKENIZER_JSON names the file");
    let read = glm::from_json(&fs::read_to_string(file).unwrap()).unwrap();
    for id in 0..BASE_TOKENS as u32 {
        assert_eq!(read.vocabulary().token(id), tokenizer().vocabulary().token(id), "{id}");
    }
    assert_eq!(read.vocab_size(), tokenizer().vocab_size());
}
