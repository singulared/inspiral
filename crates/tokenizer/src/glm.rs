//! The tokenizer of GLM-5.3-Flash: its splitting pattern, its control tokens, and the reader of its `tokenizer.json`.
//!
//! The file is in the format of Hugging Face tokenizers: the base tokens as strings with their ids, a list of merges,
//! and the control tokens. It writes each byte of a token as one character ([`from_json`] undoes that). Its tokenizer
//! is the one of this crate:
//!
//! - It looks a whole piece up before it merges (`ignore_merges`).
//! - The merges stand in the order of the ids that they make, and every split of a base token into two base tokens is a
//!   merge. So "the merge that stands first" and "the join of lowest rank" are one rule. [`from_json`] refuses a file
//!   for which this is not so.
//! - Two merges can make the same token T from different parts, and the file prefers the one that stands first. They
//!   are never both possible at one time, so the leftmost join is always right. For if two neighbouring parts make T,
//!   no merge crossed the ends of T before, and the merges inside were those of T encoded alone, in the same order.
//!   T alone is in two parts at one moment only, so these are always the same two.

use std::collections::HashMap;

use serde::Deserialize;
use serde_json::{Value, json};

use crate::{Tokenizer, TokenizerError, Vocabulary};

/// The splitting pattern, as the file has it: English contractions, words with at most one other character before them,
/// runs of one to three digits, runs of other characters with at most one space before them, line breaks with the white
/// space before them, white space that is not before other text, and other white space.
pub const PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?\p{L}+",
    r"|\p{N}{1,3}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// The number of base tokens.
pub const BASE_TOKENS: usize = 154_820;

/// The number of rows in the model's embedding and output matrices, `vocab_size` in its configuration. The tokenizer
/// has fewer ids ([`Tokenizer::vocab_size`]): the rows from 154,856 on have no token, so it never gives such an id, and
/// refuses to decode it.
pub const MODEL_ROWS: usize = 154_880;

/// The control tokens in the order of their ids, from [`BASE_TOKENS`] on.
pub const CONTROLS: [&str; 36] = [
    "<|endoftext|>",
    "[MASK]",
    "[gMASK]",
    "[sMASK]",
    "<sop>",
    "<eop>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|observation|>",
    "<|begin_of_image|>",
    "<|end_of_image|>",
    "<|begin_of_video|>",
    "<|end_of_video|>",
    "<|begin_of_audio|>",
    "<|end_of_audio|>",
    "<|begin_of_transcription|>",
    "<|end_of_transcription|>",
    "<|code_prefix|>",
    "<|code_middle|>",
    "<|code_suffix|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
    "/nothink",
    "<|begin_of_box|>",
    "<|end_of_box|>",
    "<|image|>",
    "<|video|>",
];

/// Makes the model's tokenizer from its base tokens.
///
/// # Errors
///
/// Returns a [`TokenizerError::Size`] if there are not [`BASE_TOKENS`] of them.
pub fn tokenizer(vocabulary: Vocabulary) -> Result<Tokenizer, TokenizerError> {
    if vocabulary.base_tokens() != BASE_TOKENS {
        return Err(TokenizerError::Size {
            expected: BASE_TOKENS,
            found: vocabulary.base_tokens(),
        });
    }
    let controls = CONTROLS.iter().map(|name| name.to_string()).collect();
    Tokenizer::new(vocabulary, PATTERN, controls)
}

/// Makes the model's tokenizer from the text of its `tokenizer.json`.
///
/// # Errors
///
/// Returns a [`TokenizerError::File`] if the file describes another tokenizer, or one that this crate does not compute.
/// Returns the errors of [`tokenizer`] too.
pub fn from_json(text: &str) -> Result<Tokenizer, TokenizerError> {
    let (vocabulary, controls) = read(text)?;
    if controls != CONTROLS {
        return Err(refused("its control tokens are not those of GLM-5.3-Flash"));
    }
    tokenizer(vocabulary)
}

/// The file. It has every field of the format, and one that is not here is refused: each can change the ids.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    #[serde(rename = "version")]
    _version: String,
    truncation: Option<Value>,
    padding: Option<Value>,
    added_tokens: Vec<Added>,
    normalizer: Option<Value>,
    pre_tokenizer: Value,
    post_processor: Option<Value>,
    decoder: Value,
    model: Model,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Added {
    id: u32,
    content: String,
    single_word: bool,
    lstrip: bool,
    rstrip: bool,
    normalized: bool,
    /// Whether decoding can leave the token out. It changes no id.
    #[serde(rename = "special")]
    _special: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {
    #[serde(rename = "type")]
    kind: String,
    dropout: Option<Value>,
    unk_token: Option<Value>,
    continuing_subword_prefix: Option<Value>,
    end_of_word_suffix: Option<Value>,
    #[serde(default)]
    fuse_unk: bool,
    #[serde(default)]
    byte_fallback: bool,
    #[serde(default)]
    ignore_merges: bool,
    vocab: HashMap<String, u32>,
    merges: Vec<Merge>,
}

/// A merge: the format has two spellings, `["left", "right"]` and `"left right"`.
#[derive(Deserialize)]
#[serde(untagged)]
enum Merge {
    Pair(String, String),
    Text(String),
}

impl Merge {
    /// The two parts. A base token has no space, because the byte of a space is written as another character.
    fn parts(&self) -> Option<(&str, &str)> {
        match self {
            Self::Pair(left, right) => Some((left, right)),
            Self::Text(text) => text.split_once(' '),
        }
    }
}

fn refused(message: impl Into<String>) -> TokenizerError {
    TokenizerError::File {
        message: message.into(),
    }
}

/// The step before the encoding, as the file describes it: the pattern cuts the text into its matches, and each byte of
/// a piece becomes one character.
fn splitting() -> Value {
    json!({"type": "Sequence", "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": PATTERN}, "behavior": "Isolated", "invert": false},
        {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
    ]})
}

/// Checks the file's settings: each has the one value with which this crate computes the file's ids.
fn check_settings(file: &File) -> Result<(), TokenizerError> {
    let model = &file.model;
    let refuse = |fits: bool, message: &str| if fits { Ok(()) } else { Err(refused(message)) };
    refuse(
        model.kind == "BPE" && model.ignore_merges,
        "it is not a byte-pair encoding that looks whole pieces up first",
    )?;
    let options = [
        &model.dropout,
        &model.unk_token,
        &model.continuing_subword_prefix,
        &model.end_of_word_suffix,
    ];
    refuse(
        options.iter().all(|option| option.is_none()) && !model.fuse_unk && !model.byte_fallback,
        "its encoding has an option that this crate does not have",
    )?;
    refuse(file.normalizer.is_none(), "it normalizes the text")?;
    refuse(
        file.truncation.is_none() && file.padding.is_none(),
        "it cuts or fills the ids",
    )?;
    refuse(
        file.pre_tokenizer == splitting(),
        "it does not split the text as GLM-5.3-Flash does",
    )?;
    // The step of this type after the encoding changes the positions in the text, not the ids.
    let byte_level = |step: &Value| step["type"] == "ByteLevel";
    refuse(
        file.post_processor.as_ref().is_none_or(byte_level),
        "it changes the ids after the encoding",
    )?;
    refuse(
        byte_level(&file.decoder),
        "it does not decode to the bytes of the tokens",
    )?;
    let plain = |added: &Added| !(added.single_word || added.lstrip || added.rstrip || added.normalized);
    refuse(
        file.added_tokens.iter().all(plain),
        "it finds a control token by more than its string",
    )
}

/// The base tokens and the control tokens of a file, in the order of their ids.
fn read(text: &str) -> Result<(Vocabulary, Vec<String>), TokenizerError> {
    let file: File = serde_json::from_str(text).map_err(|error| refused(error.to_string()))?;
    check_settings(&file)?;
    let model = file.model;

    let bytes = byte_of_character();
    let mut tokens = vec![None; model.vocab.len()];
    for (token, &id) in &model.vocab {
        let value: Option<Vec<u8>> = token.chars().map(|c| bytes.get(&c).copied()).collect();
        let value = value.ok_or_else(|| refused(format!("the token {token:?} is not written in bytes")))?;
        let slot = usize::try_from(id).ok().and_then(|id| tokens.get_mut(id));
        let slot = slot.filter(|slot| slot.is_none());
        *slot.ok_or_else(|| refused(format!("the id {id} is given twice or is too large")))? = Some(value);
    }
    // The ids are distinct and each is below the number of tokens, so every slot is filled.
    let vocabulary = Vocabulary::from_tokens(tokens.into_iter().flatten().collect())?;
    check_merges(&model.vocab, &model.merges)?;

    let mut controls = Vec::with_capacity(file.added_tokens.len());
    for Added { id, content, .. } in file.added_tokens {
        if usize::try_from(id).ok() != Some(vocabulary.base_tokens() + controls.len()) {
            return Err(refused(format!(
                "the control token {content:?} has the id {id}, out of order"
            )));
        }
        controls.push(content);
    }
    Ok((vocabulary, controls))
}

/// Checks that the merges are all the splits of a base token into two base tokens, in the order of the token's id.
fn check_merges(vocab: &HashMap<String, u32>, merges: &[Merge]) -> Result<(), TokenizerError> {
    // A merge as the token that it makes and the length of its left part: together they say which split it is.
    let mut given = Vec::with_capacity(merges.len());
    let mut joined = String::new();
    for (index, merge) in merges.iter().enumerate() {
        let (left, right) = merge
            .parts()
            .ok_or_else(|| refused(format!("the merge {index} has one part")))?;
        joined.clear();
        joined.push_str(left);
        joined.push_str(right);
        match vocab.get(&joined) {
            Some(&id) if vocab.contains_key(left) && vocab.contains_key(right) => given.push((id, left.len())),
            _ => return Err(refused(format!("the merge {index} is not of base tokens"))),
        }
    }
    if !given.is_sorted_by_key(|&(id, _)| id) {
        return Err(refused("its merges are not in the order of the ids that they make"));
    }
    given.sort_unstable();
    given.dedup();
    let splits = |token: &str| {
        let cuts = token.char_indices().skip(1).map(|(at, _)| token.split_at(at));
        cuts.filter(|(left, right)| vocab.contains_key(*left) && vocab.contains_key(*right))
            .count()
    };
    // Each merge is one of the splits, so equal numbers mean that they are the same.
    if given.len() != merges.len() || given.len() != vocab.keys().map(|token| splits(token)).sum::<usize>() {
        return Err(refused(
            "its merges are not all the splits of its tokens into two tokens",
        ));
    }
    Ok(())
}

/// The byte that each character of a token stands for. The bytes of the visible characters of Latin-1 are written as
/// those characters, and the others, in their order, as the characters from U+0100 on.
fn byte_of_character() -> HashMap<char, u8> {
    let mut others = (0x100..).filter_map(char::from_u32);
    (0..=u8::MAX)
        .map(|byte| match byte {
            0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff => (char::from(byte), byte),
            _ => (others.next().expect("there are more characters than bytes"), byte),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{BASE_TOKENS, CONTROLS, PATTERN, byte_of_character, from_json, read, splitting};
    use crate::{Tokenizer, TokenizerError};
    use serde_json::{Map, Value, json};
    use std::collections::HashMap;

    /// A file with every byte as a token, in the order of the bytes, then `extra` tokens, `merges` and `controls`.
    fn file(extra: &[&str], merges: Value, controls: &[&str]) -> Value {
        let character: HashMap<u8, char> = byte_of_character().into_iter().map(|(c, byte)| (byte, c)).collect();
        let written = |token: &[u8]| token.iter().map(|byte| character[byte]).collect::<String>();
        let bytes = (0..=u8::MAX).map(|byte| written(&[byte]));
        let tokens = bytes.chain(extra.iter().map(|token| written(token.as_bytes())));
        let vocab: Map<String, Value> = tokens.enumerate().map(|(id, token)| (token, json!(id))).collect();
        let first = vocab.len();
        let added: Vec<Value> = controls
            .iter()
            .enumerate()
            .map(|(index, name)| {
                json!({"id": first + index, "content": name, "single_word": false, "lstrip": false, "rstrip": false,
                       "normalized": false, "special": index % 2 == 0})
            })
            .collect();
        json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added,
            "normalizer": null,
            "pre_tokenizer": splitting(),
            "post_processor": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false, "use_regex": true},
            "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
            "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                      "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": true,
                      "vocab": vocab, "merges": merges},
        })
    }

    fn message(file: &Value) -> String {
        match read(&file.to_string()).unwrap_err() {
            TokenizerError::File { message } => message,
            error => panic!("{error:?}"),
        }
    }

    #[test]
    fn a_file_gives_its_tokens_in_bytes_and_its_controls() {
        // A space and a newline are written as other characters, and "é" is two bytes.
        let merges = json!([["Ġ", "a"], ["a", "b"], "Ã ©"]);
        let file = file(&[" a", "ab", "é"], merges, &["<c>"]);
        let (vocabulary, controls) = read(&file.to_string()).unwrap();
        assert_eq!(vocabulary.base_tokens(), 259);
        assert_eq!(
            [256, 257, 258, 10].map(|id| vocabulary.token(id).unwrap()),
            [&b" a"[..], b"ab", "é".as_bytes(), b"\n"]
        );
        assert_eq!(controls, ["<c>"]);
        let tokenizer = Tokenizer::new(vocabulary, PATTERN, controls).unwrap();
        assert_eq!(tokenizer.encode_with_controls(" ab<c>é").unwrap(), [256, 98, 259, 258]);
    }

    #[test]
    fn merges_that_this_crate_does_not_compute_are_refused() {
        let extra = ["ab", "bc", "abc"];
        let good = json!([["a", "b"], ["b", "c"], ["a", "bc"], ["ab", "c"]]);
        assert!(read(&file(&extra, good, &[]).to_string()).is_ok());
        let refused = |merges: Value| message(&file(&extra, merges, &[]));
        let order = "its merges are not in the order of the ids that they make";
        assert_eq!(
            refused(json!([["b", "c"], ["a", "b"], ["a", "bc"], ["ab", "c"]])),
            order
        );
        let all = "its merges are not all the splits of its tokens into two tokens";
        assert_eq!(refused(json!([["a", "b"], ["b", "c"], ["a", "bc"]])), all);
        assert_eq!(refused(json!([["a", "b"], ["b", "c"], ["a", "bc"], ["a", "bc"]])), all);
        let twice = json!([["a", "b"], ["b", "c"], ["a", "bc"], ["ab", "c"], ["ab", "c"]]);
        assert_eq!(refused(twice), all);
        assert_eq!(refused(json!([["a", "c"]])), "the merge 0 is not of base tokens");
        assert_eq!(refused(json!(["ab"])), "the merge 0 has one part");
        // As many merges as splits, but one part of a merge is no token.
        let part = "the merge 1 is not of base tokens";
        let right = file(&["ab", "abc"], json!([["a", "b"], ["a", "bc"]]), &[]);
        assert_eq!(message(&right), part);
        let left = file(&["bc", "abc"], json!([["b", "c"], ["ab", "c"]]), &[]);
        assert_eq!(message(&left), part);
    }

    #[test]
    fn the_bytes_that_are_not_visible_have_characters_from_0x100_on() {
        let bytes = byte_of_character();
        assert_eq!(bytes.len(), 256);
        for (character, byte) in [
            ('!', 0x21),
            ('ÿ', 0xff),
            ('Ā', 0x00),
            ('Ġ', 0x20),
            ('ġ', 0x7f),
            ('Ń', 0xad),
        ] {
            assert_eq!(bytes[&character], byte, "{character}");
        }
    }

    #[test]
    fn a_file_of_another_tokenizer_is_refused() {
        let good = || file(&[], json!([]), &["<c>"]);
        let with = |pointer: &str, value: Value| {
            let mut file = good();
            *file.pointer_mut(pointer).unwrap() = value;
            message(&file)
        };
        assert_eq!(
            with("/added_tokens/0/id", json!(300)),
            "the control token \"<c>\" has the id 300, out of order"
        );
        assert_eq!(
            with("/model/vocab/a", json!(98)),
            "the id 98 is given twice or is too large"
        );
        assert_eq!(
            with("/model/vocab/a", json!(256)),
            "the id 256 is given twice or is too large"
        );
        let mut space = good();
        let vocab = space["model"]["vocab"].as_object_mut().unwrap();
        vocab.remove("a");
        vocab.insert("a b".into(), json!(97));
        assert_eq!(message(&space), "the token \"a b\" is not written in bytes");
    }

    #[test]
    fn a_setting_that_this_crate_does_not_compute_is_refused() {
        let good = file(&[], json!([]), &["<c>", "<d>"]);
        assert!(read(&good.to_string()).is_ok());
        let mut bare = good.clone();
        bare["post_processor"] = Value::Null;
        assert!(read(&bare.to_string()).is_ok());

        let kind = "it is not a byte-pair encoding that looks whole pieces up first";
        let option = "its encoding has an option that this crate does not have";
        let split = "it does not split the text as GLM-5.3-Flash does";
        let ids = "it cuts or fills the ids";
        let control = "it finds a control token by more than its string";
        for (pointer, value, expected) in [
            ("/model/type", json!("Unigram"), kind),
            ("/model/ignore_merges", json!(false), kind),
            ("/model/dropout", json!(0.5), option),
            ("/model/unk_token", json!("a"), option),
            ("/model/continuing_subword_prefix", json!("##"), option),
            ("/model/end_of_word_suffix", json!("</w>"), option),
            ("/model/fuse_unk", json!(true), option),
            ("/model/byte_fallback", json!(true), option),
            ("/normalizer", json!({"type": "NFC"}), "it normalizes the text"),
            ("/truncation", json!({"max_length": 8}), ids),
            ("/padding", json!({"pad_id": 0}), ids),
            ("/pre_tokenizer/pretokenizers/0/pattern/Regex", json!("\\p{N}"), split),
            ("/pre_tokenizer/pretokenizers/0/behavior", json!("Removed"), split),
            ("/pre_tokenizer/pretokenizers/0/invert", json!(true), split),
            ("/pre_tokenizer/pretokenizers/1/add_prefix_space", json!(true), split),
            ("/pre_tokenizer/pretokenizers/1/use_regex", json!(true), split),
            ("/pre_tokenizer/pretokenizers/1", json!({"type": "Whitespace"}), split),
            (
                "/post_processor",
                json!({"type": "TemplateProcessing"}),
                "it changes the ids after the encoding",
            ),
            (
                "/decoder",
                json!({"type": "Metaspace"}),
                "it does not decode to the bytes of the tokens",
            ),
            ("/added_tokens/1/single_word", json!(true), control),
            ("/added_tokens/1/lstrip", json!(true), control),
            ("/added_tokens/1/rstrip", json!(true), control),
            ("/added_tokens/1/normalized", json!(true), control),
        ] {
            let mut changed = good.clone();
            *changed.pointer_mut(pointer).unwrap() = value;
            assert_eq!(message(&changed), expected, "{pointer}");
        }
        let steps = "/pre_tokenizer/pretokenizers";
        let mut short = good.clone();
        short.pointer_mut(steps).unwrap().as_array_mut().unwrap().pop();
        assert_eq!(message(&short), split);
        for object in ["", "/model", "/added_tokens/0"] {
            let mut more = good.clone();
            more.pointer_mut(object).unwrap()["new_option"] = json!(true);
            assert!(message(&more).starts_with("unknown field `new_option`"), "{object}");
        }
    }

    #[test]
    fn a_file_with_other_controls_or_another_size_is_refused() {
        let error = from_json(&file(&[], json!([]), &["<c>"]).to_string()).unwrap_err();
        assert_eq!(
            error.to_string(),
            "the tokenizer file is refused: its control tokens are not those of GLM-5.3-Flash"
        );
        let error = from_json(&file(&[], json!([]), &CONTROLS).to_string()).unwrap_err();
        let (expected, found) = (BASE_TOKENS, 256);
        assert_eq!(error, TokenizerError::Size { expected, found });
    }
}
