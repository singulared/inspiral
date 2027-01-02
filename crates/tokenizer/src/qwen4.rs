//! The tokenizer of Qwen4-35B-A3B: its splitting pattern, its sizes and its control tokens, as the model's
//! repository gives them (`tokenization_qwen4.py` and `tokenizer_config.json`).

use crate::{Tokenizer, TokenizerError, Vocabulary};

/// The splitting pattern: English contractions, words with at most one other character before them, single
/// digits, runs of other characters with at most one space before them, line breaks with the white space before
/// them, white space that is not before other text, and other white space.
pub const PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// The number of base tokens in the vocabulary file `tiktoken.model`.
pub const BASE_TOKENS: usize = 248_044;

/// The number of ids: the base tokens and 276 places for control tokens. It is the `vocab_size` of the model.
pub const VOCAB_SIZE: usize = 248_320;

/// The control tokens that have a name, from id [`BASE_TOKENS`] on. The other places up to [`VOCAB_SIZE`] hold
/// reserved tokens named `<|reserved_token_ID|>`.
pub const NAMED_CONTROLS: [&str; 33] = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<tool_call>",
    "</tool_call>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<tts_pad>",
    "<tts_text_bos>",
    "<tts_text_eod>",
    "<tts_text_bos_single>",
    "<|audio_pad|>",
];

/// All control tokens in the order of their ids: the named ones, then the reserved ones.
pub fn controls() -> Vec<String> {
    let named = NAMED_CONTROLS.iter().map(|name| name.to_string());
    let reserved = (BASE_TOKENS + NAMED_CONTROLS.len()..VOCAB_SIZE).map(|id| format!("<|reserved_token_{id}|>"));
    named.chain(reserved).collect()
}

/// Makes the model's tokenizer from the text of its vocabulary file, `tiktoken.model`.
///
/// # Errors
///
/// Returns a [`TokenizerError`] if the file is not a vocabulary or does not have [`BASE_TOKENS`] tokens.
pub fn tokenizer(vocabulary_file: &str) -> Result<Tokenizer, TokenizerError> {
    let vocabulary = Vocabulary::parse(vocabulary_file)?;
    if vocabulary.base_tokens() != BASE_TOKENS {
        return Err(TokenizerError::Size {
            expected: BASE_TOKENS,
            found: vocabulary.base_tokens(),
        });
    }
    Tokenizer::new(vocabulary, PATTERN, controls())
}

/// The ids of `text` as the one message of a user, in the model's chat format, up to the place where the model starts
/// to think. A control-token string in `text` stays text. Before it stands the system message that the model's own
/// encoder writes for its default effort, "high": the model never saw a chat without such a message.
///
/// # Errors
///
/// Returns the errors of [`Tokenizer::encode_text`].
pub fn question(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>, TokenizerError> {
    let mut ids = tokenizer
        .encode_with_controls("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n")?;
    ids.extend(tokenizer.encode_text(text)?);
    ids.extend(tokenizer.encode_with_controls("<|im_end|>\n<|im_start|>assistant\n<think>")?);
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::{BASE_TOKENS, VOCAB_SIZE, controls, tokenizer};
    use crate::TokenizerError;
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;

    #[test]
    fn the_controls_fill_the_places_after_the_base_tokens() {
        let controls = controls();
        assert_eq!(BASE_TOKENS + controls.len(), VOCAB_SIZE);
        assert_eq!(controls[0], "<|endoftext|>");
        assert_eq!(controls[33], "<|reserved_token_248077|>");
        assert_eq!(controls[275], "<|reserved_token_248319|>");
    }

    #[test]
    fn a_vocabulary_of_another_size_is_refused() {
        let bytes: String = (0..=u8::MAX)
            .map(|byte| format!("{} {byte}\n", STANDARD.encode([byte])))
            .collect();
        let error = tokenizer(&bytes).unwrap_err();
        assert_eq!(
            error,
            TokenizerError::Size {
                expected: BASE_TOKENS,
                found: 256
            }
        );
    }
}
