//! The tokenizer of Qwen4-35B-A3B against its reference, the tokenizer in the model's repository (data from
//! `oracle/tokenizer.py`).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use inspiral_tokenizer::qwen4::{self, BASE_TOKENS, VOCAB_SIZE};
use inspiral_tokenizer::{Tokenizer, TokenizerError};

fn path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join(name)
}

/// The model's tokenizer, read once for all tests of this file.
fn tokenizer() -> &'static Tokenizer {
    static TOKENIZER: OnceLock<Tokenizer> = OnceLock::new();
    TOKENIZER.get_or_init(|| {
        let file = fs::read_to_string(path("data/qwen4/tiktoken.model")).unwrap();
        qwen4::tokenizer(&file).unwrap()
    })
}

/// The fields after the kind of each line of the fixture that has this kind.
fn cases(kind: &str) -> Vec<Vec<String>> {
    let fixture = fs::read_to_string(path("fixtures/qwen4.txt")).unwrap();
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
    assert_eq!(controls.len(), VOCAB_SIZE - BASE_TOKENS);
    assert_eq!(tokenizer.vocab_size(), VOCAB_SIZE);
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
    assert!(texts.len() > 300, "the fixture has {} texts", texts.len());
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
    // The reference refuses the first id after the control tokens too.
    let id = VOCAB_SIZE as u32;
    assert_eq!(tokenizer.decode(&[id]), Err(TokenizerError::Token { id }));
}

#[test]
fn a_word_of_a_million_letters_encodes_though_the_reference_refuses_it() {
    // Letters from a linear congruential generator: one piece of 2^20 bytes, with many merges. On the first 60,000
    // letters the reference gives 0.53 tokens per byte.
    let mut state: u32 = 1;
    let word: String = (0..1 << 20)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            char::from(b'a' + (state >> 24) as u8 % 26)
        })
        .collect();
    let encoded = tokenizer().encode_text(&word).unwrap();
    assert!(encoded.len() < word.len() * 3 / 5, "{} tokens", encoded.len());
    assert_eq!(tokenizer().decode(&encoded).unwrap(), word.as_bytes());
}

#[test]
fn a_million_spaces_are_refused_as_the_reference_refuses_them() {
    // Both regular-expression engines run out of backtracking stack in `\s+(?!\S)`. With a newline after the
    // spaces another alternative matches, which this crate's engine runs without that stack.
    let spaces = " ".repeat(1 << 20);
    let error = tokenizer().encode_text(&spaces).unwrap_err();
    assert!(matches!(error, TokenizerError::Split { .. }), "{error}");
}

#[test]
fn the_chat_example_of_the_model_card_gives_its_ids() {
    // `README-tokenizer.md` in the model's repository: the markup of the chat format is encoded with control
    // tokens, and the messages as text only, so the user's "<think>" stays text.
    let tokenizer = tokenizer();
    let markup = |text: &str| tokenizer.encode_with_controls(text).unwrap();
    let text = |text: &str| tokenizer.encode_text(text).unwrap();
    let mut found = markup("<|im_start|>system\n");
    found.extend(text("Reasoning effort is set to high."));
    found.extend(markup("<|im_end|>\n<|im_start|>user\n"));
    found.extend(text(
        "Write a Python function to merge two sorted linked lists. <think>",
    ));
    found.extend(markup("<|im_end|>\n<|im_start|>assistant\n<think>"));
    let expected = [
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 7734, 264, 12654,
        709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068,
    ];
    assert_eq!(found, expected);

    let question = "Write a Python function to merge two sorted linked lists. <think>";
    assert_eq!(qwen4::question(tokenizer, question).unwrap(), expected);
}
