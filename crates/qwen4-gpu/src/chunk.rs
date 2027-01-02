//! A chunk of a text: many tokens that follow one another and that one plan takes, as the prefill gives them. And what
//! the CPU makes for its tokens: their places in the text and in the caches, and the rows of the tables that stay in
//! the pack.

use inspiral_qwen4::checkpoint::{CheckpointRows, CheckpointSource};
use inspiral_qwen4::model::LayerSource;
use inspiral_qwen4::ngram_embedding::NgramHash;
use inspiral_qwen4::rows::Rows;
use inspiral_runtime::tensor::Ty;

use crate::error::Error;
use crate::graph::{CHUNK_ROWS, STEP_ROWS};
use crate::states::{BlockRow, Bound, CellRow, Position};

/// Tokens of a text that follow one another, more than [`STEP_ROWS`] of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chunk {
    from: usize,
    tokens: usize,
}

impl Chunk {
    /// The `tokens` tokens from the one at `from` on.
    ///
    /// # Errors
    ///
    /// Returns the reason for a chunk of [`STEP_ROWS`] tokens or fewer, as the library's products take more, and for one
    /// whose end is no position.
    pub fn new(from: Position, tokens: usize) -> Result<Self, String> {
        if tokens <= STEP_ROWS {
            return Err(format!("a chunk of {tokens} tokens, and it has more than {STEP_ROWS}"));
        }
        if from.0.checked_add(tokens).is_none() {
            return Err(format!("a chunk of {tokens} tokens from the one at {}", from.0));
        }
        Ok(Self { from: from.0, tokens })
    }

    /// The chunks that take the `tokens` tokens from the one at `from` on, one after another: each of up to
    /// [`CHUNK_ROWS`] tokens, and as many as that for all but the last two at most. The last but one is shorter where
    /// the rest after it would be too small for a chunk.
    ///
    /// # Errors
    ///
    /// Returns the reason of [`Chunk::new`].
    pub fn cut(from: Position, tokens: usize) -> Result<Vec<Self>, String> {
        let (mut at, mut left, mut chunks) = (from.0, tokens, Vec::new());
        loop {
            let most = left.min(CHUNK_ROWS);
            let rows = match left - most {
                0 => most,
                rest => most - (STEP_ROWS + 1).saturating_sub(rest),
            };
            chunks.push(Self::new(Position(at), rows)?);
            (at, left) = (at + rows, left - rows);
            if left == 0 {
                return Ok(chunks);
            }
        }
    }

    /// The position of its first token.
    pub fn from(&self) -> Position {
        Position(self.from)
    }

    /// The number of its tokens.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// The position after its last token.
    pub fn end(&self) -> Position {
        Position(self.from + self.tokens)
    }

    /// The same number as a dim of a tensor.
    pub(crate) fn rows(&self) -> i64 {
        self.tokens as i64
    }
}

/// A value of an input as the kernels read it: its type says which it is, so a row is not fed where a position goes.
pub(crate) trait Value: Copy {
    /// The type of the tensor.
    const TY: Ty;
    /// The bytes of the value in it.
    fn bytes(self) -> [u8; 4];
}

impl Value for Position {
    const TY: Ty = Ty::F32;
    fn bytes(self) -> [u8; 4] {
        (self.0 as f32).to_le_bytes()
    }
}

impl Value for CellRow {
    const TY: Ty = Ty::I32;
    fn bytes(self) -> [u8; 4] {
        self.number().to_le_bytes()
    }
}

impl Value for BlockRow {
    const TY: Ty = Ty::I32;
    fn bytes(self) -> [u8; 4] {
        self.number().to_le_bytes()
    }
}

/// Where the tokens of a chunk are, in the text and in the rows of its states: what the sparse attentions read beside
/// the vectors.
#[derive(Debug, PartialEq)]
pub(crate) struct Places {
    /// The position of each token.
    pub positions: Vec<Position>,
    /// Its row.
    pub cells: Vec<CellRow>,
    /// The row of the text's first block, for each token.
    pub first_block: Vec<BlockRow>,
    /// The tokens after the last block that is complete at each token, a block less one of them: their rows,
    pub tail: Vec<CellRow>,
    /// and their positions. Those past the token itself are masked by their position.
    pub tail_positions: Vec<Position>,
    /// The blocks that the chunk completes: the rows of their tokens,
    pub ended_cells: Vec<CellRow>,
    /// the position of the first token of each,
    pub ended_positions: Vec<Position>,
    /// and its own row.
    pub ended_rows: Vec<BlockRow>,
}

impl Places {
    /// The places of the tokens of `chunk` in `text`, whose blocks have `block` tokens.
    pub fn new(chunk: Chunk, text: &Bound, block: usize) -> Self {
        let tokens = || (chunk.from..chunk.end().0).map(Position);
        let cell = |position| text.cell(position);
        let tail = || {
            tokens().flat_map(|token| {
                let first = (token.0 + 1) / block * block;
                (first..first + block - 1).map(Position)
            })
        };
        // A block that began in an earlier chunk has its first tokens from there.
        let ended = || (chunk.from / block..chunk.end().0 / block).map(|index| index * block);
        Self {
            positions: tokens().collect(),
            cells: tokens().map(cell).collect(),
            first_block: vec![text.block(Position(0)); chunk.tokens],
            tail: tail().map(cell).collect(),
            tail_positions: tail().collect(),
            ended_cells: ended()
                .flat_map(|first| (first..first + block).map(Position))
                .map(cell)
                .collect(),
            ended_positions: ended().map(Position).collect(),
            ended_rows: ended().map(|first| text.block(Position(first))).collect(),
        }
    }
}

/// The tables of which a chunk needs some rows, and which stay in the pack: the embedding of the tokens, and those of
/// the n-gram embeddings.
pub struct Tables<T = CheckpointRows> {
    embedding: T,
    /// The layer and its hash.
    ngrams: Vec<(usize, NgramHash<T>)>,
}

impl Tables {
    /// The tables of the pack that `source` opened.
    ///
    /// # Errors
    ///
    /// Returns the error of a read.
    pub fn new(source: &CheckpointSource) -> Result<Self, Error> {
        let mut ngrams = Vec::new();
        for index in 0..source.config().layers().len() {
            if let Some(hash) = source.ngram_hash(index)? {
                ngrams.push((index, hash));
            }
        }
        Ok(Self {
            embedding: source.embedding().clone(),
            ngrams,
        })
    }
}

#[cfg(test)]
impl<T> Tables<T> {
    /// Tables that a test gives.
    pub(crate) fn given(embedding: T, ngrams: Vec<(usize, NgramHash<T>)>) -> Self {
        Self { embedding, ngrams }
    }
}

impl<T: Rows> Tables<T> {
    /// The number of tokens that have an embedding.
    pub fn vocabulary(&self) -> usize {
        self.embedding.size().0
    }

    /// The rows for the tokens of `chunk`. `text` has the tokens from the start of the text to the end of the chunk, or
    /// more.
    ///
    /// # Errors
    ///
    /// Returns the error of a read.
    ///
    /// # Panics
    ///
    /// Panics if `text` ends before the chunk does, or if a token of the chunk is not in the vocabulary.
    pub fn rows(&self, text: &[i64], chunk: Chunk) -> Result<HostRows, T::Error> {
        let of = |(index, hash): &(usize, _)| ngram_rows(hash, text, chunk).map(|rows| (*index, rows));
        let tokens = text[chunk.from..chunk.end().0].iter();
        let tokens: Vec<usize> = tokens
            .map(|&token| usize::try_from(token).expect("a token of the vocabulary"))
            .collect();
        Ok(HostRows {
            embedding: bytes(self.embedding.gather(&tokens)?.iter()),
            ngrams: self.ngrams.iter().map(of).collect::<Result<_, _>>()?,
        })
    }
}

/// The embeddings of the n-grams that end at the tokens of `chunk`, as the bytes of F32 [width, tokens].
fn ngram_rows<T: Rows>(hash: &NgramHash<T>, text: &[i64], chunk: Chunk) -> Result<Vec<u8>, T::Error> {
    // An n-gram reaches over the tokens just before its last one. With those, the hash of a part of the text is that of
    // the whole.
    let before = chunk.from.min(hash.ngram_size() - 1);
    let rows = hash.rows(&text[chunk.from - before..chunk.end().0]);
    let rows: Vec<usize> = rows.outer_iter().skip(before).flatten().copied().collect();
    Ok(bytes(hash.table().gather(&rows)?.iter()))
}

/// The bytes of `values`, as the device has them.
pub(crate) fn bytes<'a>(values: impl IntoIterator<Item = &'a f32>) -> Vec<u8> {
    values.into_iter().flat_map(|value| value.to_le_bytes()).collect()
}

/// What the CPU reads from the pack for the tokens of a chunk. [`Tables::rows`] makes it.
pub struct HostRows {
    embedding: Vec<u8>,
    ngrams: Vec<(usize, Vec<u8>)>,
}

impl HostRows {
    /// Rows for one layer, as a test gives them.
    #[cfg(test)]
    pub(crate) fn given(index: usize, rows: Vec<u8>) -> Self {
        Self {
            embedding: Vec::new(),
            ngrams: vec![(index, rows)],
        }
    }

    /// The embeddings of the chunk's tokens.
    pub(crate) fn embedding(&self) -> &[u8] {
        &self.embedding
    }

    /// The n-gram embeddings of the chunk in layer `index`.
    pub(crate) fn ngram(&self, index: usize) -> Option<&[u8]> {
        let rows = self.ngrams.iter().find(|(layer, _)| *layer == index)?;
        Some(&rows.1)
    }
}

#[cfg(test)]
mod tests {
    use inspiral_qwen4::ngram_embedding::{NgramHash, NgramHashWeights};
    use inspiral_runtime::backend::{Backend, ExecOpts};
    use inspiral_runtime::tensor::Ty::{F16, F32};
    use ndarray::{Array2, array, s};

    use super::{Chunk, Places, Tables, Value};
    use crate::states::{Bound, Position, StateList};

    fn chunk(from: usize, tokens: usize) -> Chunk {
        Chunk::new(Position(from), tokens).unwrap()
    }

    /// What the values of an input are for the kernels.
    fn read<V: Value>(values: &[V]) -> Vec<i64> {
        let number = |bytes: [u8; 4]| match V::TY {
            F32 => f32::from_le_bytes(bytes) as i64,
            _ => i64::from(i32::from_le_bytes(bytes)),
        };
        values.iter().map(|value| number(value.bytes())).collect()
    }

    #[test]
    fn a_chunk_has_more_tokens_than_a_step() {
        let reason = Chunk::new(Position(3), 8).unwrap_err();
        assert_eq!(reason, "a chunk of 8 tokens, and it has more than 8");
        assert!(Chunk::new(Position(usize::MAX - 8), 9).is_err());
        assert!(Chunk::new(Position(usize::MAX - 9), 9).is_ok());
        let chunk = chunk(3, 9);
        assert_eq!(
            (chunk.from(), chunk.tokens(), chunk.end()),
            (Position(3), 9, Position(12))
        );
    }

    #[test]
    fn tokens_are_cut_into_chunks() {
        let cut = |tokens| {
            let mut at = Position(5);
            let chunks = Chunk::cut(at, tokens).unwrap().into_iter();
            let sizes = chunks.map(|chunk| {
                assert_eq!(chunk.from(), at);
                at = chunk.end();
                chunk.tokens()
            });
            sizes.collect::<Vec<_>>()
        };
        assert_eq!(cut(9), [9]);
        assert_eq!(cut(2048), [2048]);
        // A rest of 8 tokens or fewer is no chunk.
        assert_eq!(cut(2049), [2040, 9]);
        assert_eq!(cut(2056), [2047, 9]);
        assert_eq!(cut(2057), [2048, 9]);
        assert_eq!(cut(4096), [2048, 2048]);
        assert_eq!(cut(4097), [2048, 2040, 9]);
        for tokens in [0, 8] {
            assert!(Chunk::cut(Position(0), tokens).is_err());
        }
    }

    #[test]
    fn the_places_of_a_chunk_that_cuts_two_blocks() {
        let be = Backend::new(false, ExecOpts::default()).unwrap();
        let mut list = StateList::new(4);
        list.lane(0, "window", F32, &[3]);
        list.cell(0, "keys", F16, 8);
        let text = Bound::new(&be, &list, 24).unwrap();
        // Tokens 6 to 16: the block 1 began before them, and the block 4 goes on after them.
        let places = Places::new(chunk(6, 11), &text, 4);
        let tokens: Vec<i64> = (6..17).collect();
        assert_eq!(read(&places.positions), tokens);
        assert_eq!(read(&places.cells), tokens);
        assert_eq!(read(&places.first_block), [0; 11]);
        // The first three tokens after the blocks that are complete with the token itself.
        let tail = [4, 8, 8, 8, 8, 12, 12, 12, 12, 16, 16];
        let tail: Vec<i64> = tail.into_iter().flat_map(|first| first..first + 3).collect();
        assert_eq!(read(&places.tail), tail);
        assert_eq!(read(&places.tail_positions), tail);
        assert_eq!(read(&places.ended_cells), (4..16).collect::<Vec<i64>>());
        assert_eq!(read(&places.ended_positions), [4, 8, 12]);
        assert_eq!(read(&places.ended_rows), [1, 2, 3]);
    }

    #[test]
    fn the_rows_of_a_chunk_are_those_of_the_whole_text() {
        // Two sizes of n-grams with two heads each, of 7, 5, 11 and 3 rows.
        let weights = NgramHashWeights {
            multipliers: array![3, 1_000_003, 77_777],
            sizes: array![7, 5, 11, 3],
            offsets: array![0, 7, 12, 23],
            table: Array2::from_shape_fn((26, 2), |(row, column)| (2 * row + column) as f32),
        };
        let end = 99;
        let hash = NgramHash::new(weights, end).unwrap();
        // An end of the text just before a chunk, one further back, and the rest without one.
        let text: Vec<i64> = (0..40)
            .map(|i| if i == 9 || i == 20 { end } else { 5 * i % 23 })
            .collect();
        let Ok(whole) = hash.embed(&text);
        // The embedding of a token is its number, twice.
        let embedding = Array2::from_shape_fn((100, 2), |(token, _)| token as f32);
        let tables = Tables::given(embedding, vec![(1, hash)]);
        for (from, tokens) in [
            (0, 40),
            (0, 9),
            (1, 12),
            (2, 9),
            (10, 9),
            (11, 9),
            (12, 9),
            (21, 19),
            (22, 10),
        ] {
            let Ok(rows) = tables.rows(&text, chunk(from, tokens));
            let found = rows.ngram(1).unwrap().as_chunks().0;
            let found: Vec<f32> = found.iter().map(|&bytes| f32::from_le_bytes(bytes)).collect();
            let expected = whole.slice(s![from..from + tokens, ..]);
            assert_eq!(
                found,
                expected.iter().copied().collect::<Vec<f32>>(),
                "{tokens} from {from}"
            );
            assert!(rows.ngram(0).is_none());
            let found = rows.embedding().as_chunks().0;
            let found: Vec<f32> = found.iter().map(|&bytes| f32::from_le_bytes(bytes)).collect();
            let expected = text[from..from + tokens].iter().flat_map(|&token| [token as f32; 2]);
            assert_eq!(found, expected.collect::<Vec<f32>>(), "{tokens} from {from}");
        }
    }
}
