//! The tokenizers of Qwen4-35B-A3B and GLM-5.3-Flash for inspiral.
//!
//! Both are byte-pair encodings in the style of tiktoken. A vocabulary gives each base token, a sequence of bytes, a
//! rank, and the rank is also the token's id ([`Vocabulary`]). Qwen4's is in the file `tiktoken.model`, GLM's in
//! `tokenizer.json` ([`glm::from_json`]). The control tokens follow the base tokens: strings such as `<|im_start|>` or
//! `<think>` that mark the structure of a conversation, each with one id.
//!
//! To encode text:
//!
//! 1. A pattern splits the text into pieces, for example words with the space before them, single digits, runs of
//!    punctuation and runs of white space ([`qwen4::PATTERN`], [`glm::PATTERN`]). Text that no match covers gives no
//!    tokens; the patterns of both models cover every character.
//! 2. A piece that is a base token as a whole gives that token. Any other piece starts as its single bytes. Then,
//!    again and again, the two neighbouring parts whose join is the base token of the lowest rank become one part,
//!    the leftmost pair first when ranks are equal, until no join of two neighbours is a base token. Each part
//!    gives its token.
//!
//! The merges of a piece of n bytes take O(n log n) time. The reference takes O(n²) and refuses a piece of about a
//! million characters, because its regular-expression engine runs out of backtracking stack; this crate encodes
//! such a piece. Both refuse a run of about a million white-space characters that no newline follows
//! ([`TokenizerError::Split`]).
//!
//! [`Tokenizer::encode_text`] encodes all of its input as text: a control-token string in it gives ordinary tokens,
//! so data such as a user's message cannot put control tokens into a conversation.
//! [`Tokenizer::encode_with_controls`] turns each control-token string into its id and encodes each piece of text
//! between them on its own; the chat format uses it for its markup.
//!
//! Decoding gives the bytes of the tokens one after the other ([`Tokenizer::decode`]). A base token can hold a part
//! of a UTF-8 character, so the bytes of a few tokens need not be valid UTF-8.
//!
//! The reference of Qwen4 is the tokenizer in the model's repository (`tokenization_qwen4.py`, on tiktoken). The
//! reference of GLM is the library Hugging Face tokenizers with the model's `tokenizer.json`.

#![forbid(unsafe_code)]

pub mod glm;
pub mod qwen4;

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::error::Error;
use std::fmt::{self, Display, Formatter};

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use fancy_regex::{Error as RegexError, Regex, escape};

/// The reason why the tokenizer refused its input.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum TokenizerError {
    /// A line of the vocabulary file is not a token in base64 and a rank. Lines count from 1.
    Line {
        /// The line.
        line: usize,
    },
    /// The token of a line of the vocabulary file is on an earlier line too.
    Duplicate {
        /// The later line.
        line: usize,
    },
    /// The ranks of the vocabulary file are not the numbers from 0 to the number of tokens minus 1: the rank of a
    /// line is too large, or it is on an earlier line too.
    Rank {
        /// The line.
        line: usize,
    },
    /// The vocabulary has no token for a single byte, so some text cannot be encoded.
    Byte {
        /// The byte.
        byte: u8,
    },
    /// A `tokenizer.json` is not in its format, or describes a tokenizer that this crate does not compute.
    File {
        /// What does not fit.
        message: String,
    },
    /// The vocabulary does not have the number of base tokens of the model.
    Size {
        /// The number of base tokens of the model.
        expected: usize,
        /// The number of base tokens of the vocabulary.
        found: usize,
    },
    /// A control token is empty or is given twice, or there are too many control tokens for 32-bit ids.
    Control {
        /// The control token.
        name: String,
    },
    /// The splitting pattern, or the pattern made from the control tokens, does not compile.
    Pattern {
        /// The message of the regular-expression engine.
        message: String,
    },
    /// The splitting pattern could not split a text, because the regular-expression engine ran out of backtracking
    /// stack. With the model's pattern this happens for a run of about a million white-space characters that no
    /// newline follows, and the reference refuses such a run too.
    Split {
        /// The message of the regular-expression engine.
        message: String,
    },
    /// A token id is neither a base token nor a control token.
    Token {
        /// The id.
        id: u32,
    },
}

impl Display for TokenizerError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Line { line } => write!(f, "line {line} of the vocabulary is not a base64 token and a rank"),
            Self::Duplicate { line } => write!(f, "the token on line {line} of the vocabulary is on an earlier line"),
            Self::Rank { line } => write!(
                f,
                "the rank on line {line} of the vocabulary is too large or is on an earlier line"
            ),
            Self::Byte { byte } => write!(f, "the vocabulary has no token for the byte {byte:#04x}"),
            Self::File { message } => write!(f, "the tokenizer file is refused: {message}"),
            Self::Size { expected, found } => {
                write!(f, "the vocabulary has {found} base tokens, expected {expected}")
            }
            Self::Control { name } => write!(f, "the control token {name:?} is empty, repeated or too many"),
            Self::Pattern { message } => write!(f, "a pattern of the tokenizer does not compile: {message}"),
            Self::Split { message } => write!(f, "the splitting pattern failed on a text: {message}"),
            Self::Token { id } => write!(f, "the token id {id} is not in the vocabulary"),
        }
    }
}

impl Error for TokenizerError {}

/// The base tokens: sequences of bytes, each with a rank that is also its id.
#[derive(Debug, Clone)]
pub struct Vocabulary {
    tokens: Vec<Vec<u8>>,
    ranks: HashMap<Vec<u8>, u32>,
}

impl Vocabulary {
    /// Reads a vocabulary file in the format of tiktoken: on each line a token in base64 and its rank, apart from
    /// empty lines. The ranks must be the numbers from 0 to the number of tokens minus 1, in any order, and every
    /// single byte must be a token.
    ///
    /// # Errors
    ///
    /// Returns a [`TokenizerError`] that names a line or a byte that does not fit.
    pub fn parse(text: &str) -> Result<Self, TokenizerError> {
        let mut entries = Vec::new();
        for (index, line) in text.lines().enumerate() {
            if line.is_empty() {
                continue;
            }
            let number = index + 1;
            let error = || TokenizerError::Line { line: number };
            let mut fields = line.split_ascii_whitespace();
            let (Some(token), Some(rank), None) = (fields.next(), fields.next(), fields.next()) else {
                return Err(error());
            };
            let token = STANDARD.decode(token).map_err(|_| error())?;
            let rank: u32 = rank.parse().map_err(|_| error())?;
            entries.push((number, token, rank));
        }

        let mut tokens = vec![None; entries.len()];
        let mut ranks = HashMap::with_capacity(entries.len());
        for (line, token, rank) in entries {
            let slot = usize::try_from(rank).ok().and_then(|rank| tokens.get_mut(rank));
            let Some(slot) = slot.filter(|slot| slot.is_none()) else {
                return Err(TokenizerError::Rank { line });
            };
            if ranks.insert(token.clone(), rank).is_some() {
                return Err(TokenizerError::Duplicate { line });
            }
            *slot = Some(token);
        }
        // The ranks are distinct and each is below the number of tokens, so every slot is filled.
        Self::checked(tokens.into_iter().flatten().collect(), ranks)
    }

    /// The vocabulary of `tokens`, which are distinct, each with its place as its rank.
    fn from_tokens(tokens: Vec<Vec<u8>>) -> Result<Self, TokenizerError> {
        let ranks = (0..).zip(&tokens).map(|(rank, token)| (token.clone(), rank)).collect();
        Self::checked(tokens, ranks)
    }

    /// The vocabulary, if every single byte is a token.
    fn checked(tokens: Vec<Vec<u8>>, ranks: HashMap<Vec<u8>, u32>) -> Result<Self, TokenizerError> {
        let vocabulary = Self { tokens, ranks };
        if let Some(byte) = (0..=u8::MAX).find(|&byte| vocabulary.rank(&[byte]).is_none()) {
            return Err(TokenizerError::Byte { byte });
        }
        Ok(vocabulary)
    }

    /// The number of base tokens.
    pub fn base_tokens(&self) -> usize {
        self.tokens.len()
    }

    /// The bytes of the base token `id`.
    pub fn token(&self, id: u32) -> Option<&[u8]> {
        self.tokens.get(usize::try_from(id).ok()?).map(Vec::as_slice)
    }

    /// The rank, which is also the id, of the base token with these bytes.
    pub fn rank(&self, bytes: &[u8]) -> Option<u32> {
        self.ranks.get(bytes).copied()
    }
}

/// The tokenizer: the vocabulary, the splitting pattern and the control tokens.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    vocabulary: Vocabulary,
    split: Regex,
    controls: Vec<String>,
    control_ids: HashMap<String, u32>,
    /// Finds the control-token strings in a text; `None` without control tokens.
    find_control: Option<Regex>,
}

impl Tokenizer {
    /// Makes a tokenizer. `pattern` splits text into pieces, in the syntax of the `fancy-regex` crate. The control
    /// tokens take the ids after the base tokens, in the order of `controls`.
    ///
    /// # Errors
    ///
    /// Returns a [`TokenizerError`] if a pattern does not compile, if a control token is empty or repeated, or if
    /// there are too many control tokens for 32-bit ids.
    pub fn new(vocabulary: Vocabulary, pattern: &str, controls: Vec<String>) -> Result<Self, TokenizerError> {
        let split = Regex::new(pattern).map_err(|error| TokenizerError::Pattern {
            message: error.to_string(),
        })?;
        let mut control_ids = HashMap::with_capacity(controls.len());
        for (index, name) in controls.iter().enumerate() {
            let id = vocabulary
                .base_tokens()
                .checked_add(index)
                .and_then(|id| u32::try_from(id).ok());
            let error = || TokenizerError::Control { name: name.clone() };
            let id = id.ok_or_else(error)?;
            if name.is_empty() || control_ids.insert(name.clone(), id).is_some() {
                return Err(error());
            }
        }
        // At one place in a text, a longer control token wins over a shorter one that is its prefix. The model's
        // control tokens have no such pairs, and its reference has no rule for them.
        let mut by_length: Vec<&String> = controls.iter().collect();
        by_length.sort_by_key(|name| Reverse(name.len()));
        let find_control = if by_length.is_empty() {
            None
        } else {
            let alternatives: Vec<_> = by_length.iter().map(|name| escape(name)).collect();
            let find = Regex::new(&alternatives.join("|")).map_err(|error| TokenizerError::Pattern {
                message: error.to_string(),
            })?;
            Some(find)
        };
        Ok(Self {
            vocabulary,
            split,
            controls,
            control_ids,
            find_control,
        })
    }

    /// The vocabulary of the base tokens.
    pub fn vocabulary(&self) -> &Vocabulary {
        &self.vocabulary
    }

    /// The number of ids: the base tokens and the control tokens.
    pub fn vocab_size(&self) -> usize {
        self.vocabulary.base_tokens() + self.controls.len()
    }

    /// The id of a control token.
    pub fn control(&self, name: &str) -> Option<u32> {
        self.control_ids.get(name).copied()
    }

    /// The control token with this id.
    pub fn control_name(&self, id: u32) -> Option<&str> {
        let index = usize::try_from(id).ok()?.checked_sub(self.vocabulary.base_tokens())?;
        self.controls.get(index).map(String::as_str)
    }

    /// Encodes all of `text` as text, so a control-token string in it gives ordinary tokens.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Split`] if the regular-expression engine runs out of backtracking stack on the
    /// text.
    pub fn encode_text(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let mut ids = Vec::new();
        self.encode_pieces(text, &mut ids)?;
        Ok(ids)
    }

    /// Encodes `text` with each control-token string in it as its id. The text before, between and after the
    /// control tokens is encoded with [`Tokenizer::encode_text`], one stretch at a time, so the splitting pattern
    /// sees the end of a stretch where a control token follows.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Split`] as [`Tokenizer::encode_text`] does.
    pub fn encode_with_controls(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let mut ids = Vec::new();
        let mut start = 0;
        if let Some(find) = &self.find_control {
            while let Some(found) = find.find_from_pos(text, start).map_err(split_error)? {
                self.encode_pieces(&text[start..found.start()], &mut ids)?;
                ids.push(self.control_ids[found.as_str()]);
                start = found.end();
            }
        }
        self.encode_pieces(&text[start..], &mut ids)?;
        Ok(ids)
    }

    /// The bytes of the tokens, one after the other. A control token gives the bytes of its string.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Token`] for an id that is neither a base token nor a control token.
    pub fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, TokenizerError> {
        let mut bytes = Vec::new();
        for &id in ids {
            let token = self
                .vocabulary
                .token(id)
                .or_else(|| self.control_name(id).map(str::as_bytes))
                .ok_or(TokenizerError::Token { id })?;
            bytes.extend_from_slice(token);
        }
        Ok(bytes)
    }

    /// Splits `text` with the pattern and appends the tokens of each piece.
    fn encode_pieces(&self, text: &str, ids: &mut Vec<u32>) -> Result<(), TokenizerError> {
        for piece in self.split.find_iter(text) {
            let piece = piece.map_err(split_error)?;
            self.merge(piece.as_str().as_bytes(), ids);
        }
        Ok(())
    }

    /// Appends the tokens of one piece: the whole piece if it is a base token, otherwise the result of merging its
    /// bytes in the order of the ranks.
    fn merge(&self, piece: &[u8], ids: &mut Vec<u32>) {
        if let Some(id) = self.vocabulary.rank(piece) {
            ids.push(id);
            return;
        }
        let length = piece.len();
        // A part is known by the position of its first byte. `next[start]` is where the part after it starts, or the
        // length of the piece for the last part, and `previous[start]` where the part before it starts. A part that
        // is merged into the part before it is no longer `live`.
        let mut next: Vec<usize> = (1..=length).collect();
        let mut previous: Vec<usize> = (0..length).map(|start| start.saturating_sub(1)).collect();
        let mut live = vec![true; length];
        // The join of the part at `start` and the part after it, as (rank, start, end), if it is a base token.
        let join = |start: usize, next: &[usize]| {
            let middle = next[start];
            let end = *next.get(middle)?;
            let rank = self.vocabulary.rank(&piece[start..end])?;
            Some(Reverse((rank, start, end)))
        };
        // The heap gives the join of the lowest rank, the leftmost of equal ranks. A merge changes the joins of the
        // merged part and of the part before it, so their new joins go in, and an entry whose part has since been
        // merged into another, or has grown, is skipped: parts only grow, so the part at `start` still ends its join
        // at `end` only if neither of the two parts has changed.
        let mut heap: BinaryHeap<_> = (0..length).filter_map(|start| join(start, &next)).collect();
        while let Some(Reverse((_, start, end))) = heap.pop() {
            if !live[start] || next.get(next[start]) != Some(&end) {
                continue;
            }
            let middle = next[start];
            live[middle] = false;
            next[start] = end;
            if end < length {
                previous[end] = start;
            }
            heap.extend(join(start, &next));
            if start > 0 {
                heap.extend(join(previous[start], &next));
            }
        }
        let mut start = 0;
        while start < length {
            let part = &piece[start..next[start]];
            // Every part is a single byte or a join that is a base token, and `Vocabulary::parse` checked the bytes.
            ids.push(self.vocabulary.rank(part).expect("every part is a base token"));
            start = next[start];
        }
    }
}

fn split_error(error: RegexError) -> TokenizerError {
    TokenizerError::Split {
        message: error.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::{Tokenizer, TokenizerError, Vocabulary, qwen4};
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;

    /// A vocabulary file: every byte with its value as rank, then `extra` from rank 256.
    fn file(extra: &[&str]) -> String {
        let bytes = (0..=u8::MAX).map(|byte| vec![byte]);
        let extra = extra.iter().map(|token| token.as_bytes().to_vec());
        bytes
            .chain(extra)
            .enumerate()
            .map(|(rank, token)| format!("{} {rank}\n", STANDARD.encode(token)))
            .collect()
    }

    fn tokenizer(extra: &[&str], controls: &[&str]) -> Tokenizer {
        let vocabulary = Vocabulary::parse(&file(extra)).unwrap();
        let controls = controls.iter().map(|name| name.to_string()).collect();
        Tokenizer::new(vocabulary, qwen4::PATTERN, controls).unwrap()
    }

    #[test]
    fn the_join_of_lowest_rank_merges_first() {
        // In "abc", "ab" and "bc" are both base tokens; the one of lower rank wins, and "abc" is no token.
        assert_eq!(tokenizer(&["ab", "bc"], &[]).encode_text("abc").unwrap(), [256, 99]);
        assert_eq!(tokenizer(&["bc", "ab"], &[]).encode_text("abc").unwrap(), [97, 256]);
        // After a merge, the merged part can join the part after it, or the part before it.
        assert_eq!(tokenizer(&["ab", "abc"], &[]).encode_text("abcx").unwrap(), [257, 120]);
        assert_eq!(tokenizer(&["bc", "abc"], &[]).encode_text("abcx").unwrap(), [257, 120]);
        // A join of two merged parts is a merge too.
        assert_eq!(
            tokenizer(&["ab", "cd", "abcd"], &[]).encode_text("abcdx").unwrap(),
            [258, 120]
        );
    }

    #[test]
    fn the_leftmost_of_equal_joins_merges_first() {
        assert_eq!(tokenizer(&["aa"], &[]).encode_text("aaa").unwrap(), [256, 97]);
        assert_eq!(tokenizer(&["aa"], &[]).encode_text("aaaaa").unwrap(), [256, 256, 97]);
    }

    #[test]
    fn a_piece_that_is_a_token_gives_it_even_if_no_merge_reaches_it() {
        // "xyz" is a token, but neither "xy" nor "yz" is.
        let tokenizer = tokenizer(&["xyz"], &[]);
        assert_eq!(tokenizer.encode_text("xyz").unwrap(), [256]);
        assert_eq!(tokenizer.encode_text("xyzx").unwrap(), [120, 121, 122, 120]);
    }

    #[test]
    fn the_pattern_splits_before_the_merges() {
        // "a b" is the pieces "a" and " b", so the token "a " cannot form.
        assert_eq!(tokenizer(&["a "], &[]).encode_text("a b").unwrap(), [97, 32, 98]);
    }

    #[test]
    fn control_strings_are_text_in_encode_text() {
        let tokenizer = tokenizer(&[], &["<c>", "<d>"]);
        assert_eq!(tokenizer.encode_text("<c>").unwrap(), [60, 99, 62]);
        assert_eq!(tokenizer.encode_with_controls("<c>").unwrap(), [256]);
        assert_eq!(
            tokenizer.encode_with_controls("x<d><c>y").unwrap(),
            [120, 257, 256, 121]
        );
    }

    #[test]
    fn the_text_before_a_control_token_is_encoded_on_its_own() {
        // Two spaces before a letter are the pieces " " and " x"; at the end of a text they are one piece "  ".
        let tokenizer = tokenizer(&["  "], &["<c>"]);
        assert_eq!(tokenizer.encode_text("a  x").unwrap(), [97, 32, 32, 120]);
        assert_eq!(tokenizer.encode_text("a  ").unwrap(), [97, 256]);
        assert_eq!(tokenizer.encode_with_controls("a  <c>x").unwrap(), [97, 256, 257, 120]);
    }

    #[test]
    fn a_longer_control_token_wins_over_its_prefix() {
        let tokenizer = tokenizer(&[], &["<c", "<c>"]);
        assert_eq!(tokenizer.encode_with_controls("<c><c").unwrap(), [257, 256]);
    }

    #[test]
    fn decode_joins_the_bytes_of_tokens_and_controls() {
        let tokenizer = tokenizer(&["ab"], &["<c>"]);
        assert_eq!(tokenizer.decode(&[256, 257, 0xc3]).unwrap(), b"ab<c>\xc3");
        assert_eq!(tokenizer.decode(&[258]), Err(TokenizerError::Token { id: 258 }));
        assert_eq!(tokenizer.control("<c>"), Some(257));
        assert_eq!(tokenizer.control_name(257), Some("<c>"));
        assert_eq!(tokenizer.control_name(256), None);
        assert_eq!(tokenizer.vocab_size(), 258);
    }

    #[test]
    fn ranks_may_come_in_any_order() {
        let mut lines: Vec<String> = file(&["ab"]).lines().map(str::to_string).collect();
        lines.reverse();
        let vocabulary = Vocabulary::parse(&lines.join("\n\n")).unwrap();
        assert_eq!(vocabulary.base_tokens(), 257);
        assert_eq!(vocabulary.token(256), Some(&b"ab"[..]));
        assert_eq!(vocabulary.rank(b"ab"), Some(256));
    }

    #[test]
    fn a_wrong_vocabulary_is_refused() {
        let error = |text: &str| Vocabulary::parse(text).unwrap_err();
        let good = file(&[]);
        assert_eq!(error(&format!("{good}YWI=\n")), TokenizerError::Line { line: 257 });
        assert_eq!(
            error(&format!("{good}YWI= 256 7\n")),
            TokenizerError::Line { line: 257 }
        );
        assert_eq!(error(&format!("{good}Y?I= 256\n")), TokenizerError::Line { line: 257 });
        assert_eq!(error(&format!("{good}YWI= -1\n")), TokenizerError::Line { line: 257 });
        assert_eq!(error(&format!("{good}YWI= 257\n")), TokenizerError::Rank { line: 257 });
        assert_eq!(error(&format!("{good}YWI= 3\n")), TokenizerError::Rank { line: 257 });
        assert_eq!(
            error(&format!("{good}YQ== 256\n")),
            TokenizerError::Duplicate { line: 257 }
        );
        let without_x: String = good
            .lines()
            .filter(|line| *line != "eA== 120")
            .map(|line| format!("{line}\n"))
            .collect();
        let without_x = format!("{without_x}YWI= 120\n");
        assert_eq!(error(&without_x), TokenizerError::Byte { byte: b'x' });
    }

    #[test]
    fn wrong_control_tokens_and_patterns_are_refused() {
        let vocabulary = || Vocabulary::parse(&file(&[])).unwrap();
        let controls = |names: &[&str]| names.iter().map(|name| name.to_string()).collect();
        let error = Tokenizer::new(vocabulary(), qwen4::PATTERN, controls(&["<c>", "<c>"])).unwrap_err();
        assert_eq!(error, TokenizerError::Control { name: "<c>".into() });
        let error = Tokenizer::new(vocabulary(), qwen4::PATTERN, controls(&[""])).unwrap_err();
        assert_eq!(error, TokenizerError::Control { name: String::new() });
        let error = Tokenizer::new(vocabulary(), "(", controls(&[])).unwrap_err();
        assert!(matches!(error, TokenizerError::Pattern { .. }), "{error}");
    }
}
