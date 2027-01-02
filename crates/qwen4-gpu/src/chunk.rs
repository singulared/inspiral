//! A chunk of a text: tokens that follow one another and that one plan takes, many at a prefill and one at a time at a
//! generation. And what the CPU makes for its tokens: their places in the text and in the caches, and the rows of the
//! tables that stay in the pack.

use std::iter::repeat_n;
use std::marker::PhantomData;
use std::rc::Rc;

use inspiral_qwen4::checkpoint::{CheckpointRows, CheckpointSource};
use inspiral_qwen4::model::LayerSource;
use inspiral_qwen4::ngram_embedding::NgramHash;
use inspiral_qwen4::rows::Rows;
use inspiral_runtime::tensor::Ty;

use crate::error::Error;
use crate::graph::{CHUNK_ROWS, STEP_ROWS};
use crate::states::{BlockRow, Bound, CellRow, Position};

/// The fewest tokens that [`Chunk::cut`] takes at once as more than a step. Fewer go faster in steps. Measured on a
/// Radeon 8060S, after 2,048 tokens and after 16,384: 24 tokens take 184 to 192 ms in steps and 207 to 212 in one
/// chunk, and 32 take 245 to 248 ms in steps and 219 to 225 in one.
const LARGE: usize = 32;

/// Tokens of a text that follow one another. Up to [`STEP_ROWS`] of them are a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chunk {
    from: usize,
    tokens: usize,
}

/// Which kernels a chunk runs on. The number of its tokens says it, so all layers of a pass have the same one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Form {
    /// The kernels for a few rows, which read the quantized matrices as they are. The plan is the same wherever the
    /// tokens are in the text.
    Step,
    /// The library's products and the kernels for many rows. The plan is for these tokens only.
    Large,
}

impl Chunk {
    /// The `tokens` tokens from the one at `from` on.
    ///
    /// # Errors
    ///
    /// Returns the reason for a chunk without a token, and for one whose end is no position.
    pub fn new(from: Position, tokens: usize) -> Result<Self, String> {
        if tokens == 0 {
            return Err("a chunk without a token".to_owned());
        }
        if from.0.checked_add(tokens).is_none() {
            return Err(format!("a chunk of {tokens} tokens from the one at {}", from.0));
        }
        Ok(Self { from: from.0, tokens })
    }

    /// The chunks that take the `tokens` tokens from the one at `from` on, one after another: each as many as it can
    /// have, which is [`CHUNK_ROWS`]. Fewer than 32 tokens at the end go in steps of up to [`STEP_ROWS`].
    ///
    /// # Errors
    ///
    /// Returns the reason of [`Chunk::new`].
    pub fn cut(from: Position, tokens: usize) -> Result<Vec<Self>, String> {
        let (mut at, mut left, mut chunks) = (from.0, tokens, Vec::new());
        loop {
            let rows = left.min(if left < LARGE { STEP_ROWS } else { CHUNK_ROWS });
            chunks.push(Self::new(Position(at), rows)?);
            (at, left) = (at + rows, left - rows);
            if left == 0 {
                return Ok(chunks);
            }
        }
    }

    /// The kernels that it runs on.
    pub(crate) fn form(&self) -> Form {
        if self.tokens <= STEP_ROWS {
            Form::Step
        } else {
            Form::Large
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

/// A number in the descriptor of the lanes of a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LaneNumber(i32);

impl Value for LaneNumber {
    const TY: Ty = Ty::I32;
    fn bytes(self) -> [u8; 4] {
        self.0.to_le_bytes()
    }
}

/// The values of an input, as the device has them.
#[derive(Debug, PartialEq)]
pub(crate) struct Values<V> {
    bytes: Vec<u8>,
    of: PhantomData<V>,
}

impl<V: Value> Values<V> {
    fn new(values: impl IntoIterator<Item = V>) -> Self {
        Self {
            bytes: values.into_iter().flat_map(V::bytes).collect(),
            of: PhantomData,
        }
    }

    /// The number of values.
    pub fn len(&self) -> usize {
        self.bytes.len() / 4
    }

    fn typed(&self) -> (Ty, &[u8]) {
        (V::TY, &self.bytes)
    }
}

/// A field of [`Places`], as the input of a recording that it goes to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Place {
    Positions,
    Cells,
    FirstBlock,
    Tail,
    TailPositions,
    KeyedCells,
    KeyedPositions,
    KeyedRows,
    Lanes,
}

/// Where the tokens of a chunk are, in the text and in the rows of its states: what the attentions read beside the
/// vectors.
#[derive(Debug, PartialEq)]
pub(crate) struct Places {
    /// The position of each token.
    pub positions: Values<Position>,
    /// Its row.
    pub cells: Values<CellRow>,
    /// The row of the text's first block, for each token.
    pub first_block: Values<BlockRow>,
    /// The tokens after the last block that is complete at each token, a block less one of them: their rows,
    pub tail: Values<CellRow>,
    /// and their positions. Those past the token itself are masked by their position.
    pub tail_positions: Values<Position>,
    /// The blocks that get their key from the chunk: the rows of their tokens,
    pub keyed_cells: Values<CellRow>,
    /// the position of the first token of each,
    pub keyed_positions: Values<Position>,
    /// and its own row.
    pub keyed_rows: Values<BlockRow>,
    /// The lanes of a step as the kernels of the linear attention take them, 8 entries of 4 numbers: a lane, its first
    /// row, its rows and its first plane. The text is the one lane, and the other entries have no rows.
    pub lanes: Values<LaneNumber>,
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
        let keyed = Self::keyed(chunk, block);
        let keyed = || keyed.iter().copied();
        let mut lanes = [0; 32];
        lanes[2] = chunk.tokens;
        let number = |number| LaneNumber(i32::try_from(number).expect("the tokens of a chunk"));
        Self {
            positions: Values::new(tokens()),
            cells: Values::new(tokens().map(cell)),
            first_block: Values::new(repeat_n(text.block(Position(0)), chunk.tokens)),
            tail: Values::new(tail().map(cell)),
            tail_positions: Values::new(tail()),
            keyed_cells: Values::new(keyed().flat_map(|first| (first.0..first.0 + block).map(|at| cell(Position(at))))),
            keyed_positions: Values::new(keyed()),
            keyed_rows: Values::new(keyed().map(|first| text.block(first))),
            lanes: Values::new(lanes.map(number)),
        }
    }

    /// The first token of each block that gets its key from `chunk`. A block that began in an earlier chunk has its
    /// first tokens from there.
    ///
    /// A large chunk makes the keys of the blocks that it completes. A step may complete none, and its plan must not
    /// depend on that. So it makes those of all blocks that it has a token of. The key of one that is not complete has
    /// no meaning, and no token sees it: a block is there for the tokens from its last one on, and that one makes the
    /// key again. Where the tokens are in fewer blocks than so many can be in, the last block stands for the missing.
    fn keyed(chunk: Chunk, block: usize) -> Vec<Position> {
        let (first, end) = (chunk.from / block, chunk.end().0);
        let position = |index| Position(index * block);
        match chunk.form() {
            Form::Large => (first..end / block).map(position).collect(),
            Form::Step => {
                let (last, most) = ((end - 1) / block, (chunk.tokens + 2 * block - 2) / block);
                (first..first + most).map(|index| position(index.min(last))).collect()
            }
        }
    }

    /// The values of `place`, with the type of its tensor.
    pub fn of(&self, place: Place) -> (Ty, &[u8]) {
        match place {
            Place::Positions => self.positions.typed(),
            Place::Cells => self.cells.typed(),
            Place::FirstBlock => self.first_block.typed(),
            Place::Tail => self.tail.typed(),
            Place::TailPositions => self.tail_positions.typed(),
            Place::KeyedCells => self.keyed_cells.typed(),
            Place::KeyedPositions => self.keyed_positions.typed(),
            Place::KeyedRows => self.keyed_rows.typed(),
            Place::Lanes => self.lanes.typed(),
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

    /// What the CPU makes for the tokens of `chunk`, for a run with the states `text`. `tokens` has the tokens from the
    /// start of the text to the end of the chunk, or more.
    ///
    /// # Errors
    ///
    /// Returns the error of a read.
    ///
    /// # Panics
    ///
    /// Panics if `tokens` ends before the chunk does, if a token of the chunk is not in the vocabulary, or if the chunk
    /// ends past the numbers that an `i32` holds.
    pub fn rows(&self, tokens: &[i64], text: &Bound, chunk: Chunk) -> Result<HostRows, T::Error> {
        let of = |(index, hash): &(usize, _)| ngram_rows(hash, tokens, chunk).map(|rows| (*index, rows));
        let own = tokens[chunk.from..chunk.end().0].iter();
        let own: Vec<usize> = own
            .map(|&token| usize::try_from(token).expect("a token of the vocabulary"))
            .collect();
        Ok(HostRows {
            embedding: bytes(self.embedding.gather(&own)?.iter()),
            ngrams: self.ngrams.iter().map(of).collect::<Result<_, _>>()?,
            places: Places::new(chunk, text, text.states().tokens_per_block()),
            chunk,
            text: Rc::clone(text.id()),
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

/// What the CPU makes for the tokens of a chunk: their places, and what it reads from the pack. [`Tables::rows`] makes
/// it.
pub struct HostRows {
    embedding: Vec<u8>,
    ngrams: Vec<(usize, Vec<u8>)>,
    places: Places,
    chunk: Chunk,
    /// The memory that the places are in.
    text: Rc<()>,
}

impl HostRows {
    /// The places of `chunk` in `text` with n-gram embeddings for layer `index` alone, as a test gives them.
    #[cfg(test)]
    pub(crate) fn given(text: &Bound, chunk: Chunk, index: usize, rows: Vec<u8>) -> Self {
        Self {
            embedding: Vec::new(),
            ngrams: vec![(index, rows)],
            places: Places::new(chunk, text, text.states().tokens_per_block()),
            chunk,
            text: Rc::clone(text.id()),
        }
    }

    /// The chunk whose tokens it is for.
    pub(crate) fn chunk(&self) -> Chunk {
        self.chunk
    }

    /// Whether its places are in the memory `text`.
    pub(crate) fn is_of(&self, text: &Rc<()>) -> bool {
        Rc::ptr_eq(&self.text, text)
    }

    /// The values of `place`.
    pub(crate) fn place(&self, place: Place) -> &[u8] {
        self.places.of(place).1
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

    use super::{Chunk, Form, Places, Tables, Value, Values};
    use crate::states::{Bound, Position, StateList};

    fn chunk(from: usize, tokens: usize) -> Chunk {
        Chunk::new(Position(from), tokens).unwrap()
    }

    /// What the values of an input are for the kernels.
    fn read<V: Value>(values: &Values<V>) -> Vec<i64> {
        let (ty, bytes) = values.typed();
        let number = |&bytes: &[u8; 4]| match ty {
            F32 => f32::from_le_bytes(bytes) as i64,
            _ => i64::from(i32::from_le_bytes(bytes)),
        };
        bytes.as_chunks().0.iter().map(number).collect()
    }

    /// The memory of a text of `cells` tokens, in blocks of 4.
    fn bound(cells: usize) -> Bound {
        let be = Backend::new(false, ExecOpts::default()).unwrap();
        let mut list = StateList::new(4);
        list.lane(0, "window", F32, &[3]);
        list.cell(0, "keys", F16, 8);
        Bound::new(&be, &list, cells).unwrap()
    }

    #[test]
    fn a_chunk_has_tokens_and_their_number_says_its_form() {
        let reason = Chunk::new(Position(3), 0).unwrap_err();
        assert_eq!(reason, "a chunk without a token");
        for (tokens, form) in [(1, Form::Step), (8, Form::Step), (9, Form::Large), (2048, Form::Large)] {
            assert_eq!(chunk(3, tokens).form(), form);
        }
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
        assert_eq!(cut(1), [1]);
        assert_eq!(cut(8), [8]);
        assert_eq!(cut(2048), [2048]);
        assert_eq!(cut(4096), [2048, 2048]);
        assert_eq!(cut(4097), [2048, 2048, 1]);
        // A rest of 32 tokens is one chunk, and one of fewer goes in steps.
        assert_eq!(cut(32), [32]);
        assert_eq!(cut(31), [8, 8, 8, 7]);
        assert_eq!(cut(2048 + 32), [2048, 32]);
        assert_eq!(cut(2048 + 17), [2048, 8, 8, 1]);
        assert!(Chunk::cut(Position(0), 0).is_err());
    }

    #[test]
    fn the_places_of_a_chunk_that_cuts_two_blocks() {
        // Tokens 6 to 16: the block 1 began before them, and the block 4 goes on after them.
        let places = Places::new(chunk(6, 11), &bound(24), 4);
        let tokens: Vec<i64> = (6..17).collect();
        assert_eq!(read(&places.positions), tokens);
        assert_eq!(read(&places.cells), tokens);
        assert_eq!(read(&places.first_block), [0; 11]);
        // The first three tokens after the blocks that are complete with the token itself.
        let tail = [4, 8, 8, 8, 8, 12, 12, 12, 12, 16, 16];
        let tail: Vec<i64> = tail.into_iter().flat_map(|first| first..first + 3).collect();
        assert_eq!(read(&places.tail), tail);
        assert_eq!(read(&places.tail_positions), tail);
        assert_eq!(read(&places.keyed_cells), (4..16).collect::<Vec<i64>>());
        assert_eq!(read(&places.keyed_positions), [4, 8, 12]);
        assert_eq!(read(&places.keyed_rows), [1, 2, 3]);
    }

    #[test]
    fn a_step_makes_the_keys_of_all_its_blocks() {
        let text = bound(24);
        for (from, tokens, blocks) in [
            (0, 1, vec![0]),
            (3, 1, vec![0]),
            (23, 1, vec![5]),
            // Two tokens can be in two blocks, so there are always two.
            (3, 2, vec![0, 1]),
            (4, 2, vec![1, 1]),
            (22, 2, vec![5, 5]),
            (2, 5, vec![0, 1]),
            (3, 5, vec![0, 1]),
            (3, 6, vec![0, 1, 2]),
            (4, 6, vec![1, 2, 2]),
            (16, 8, vec![4, 5, 5]),
            (15, 8, vec![3, 4, 5]),
        ] {
            let places = Places::new(chunk(from, tokens), &text, 4);
            let what = format!("{tokens} from {from}");
            let own: Vec<i64> = (from as i64..).take(tokens).collect();
            assert_eq!(read(&places.positions), own, "{what}");
            assert_eq!(read(&places.cells), own, "{what}");
            assert_eq!(read(&places.keyed_rows), blocks, "{what}");
            let firsts: Vec<i64> = blocks.iter().map(|block| 4 * block).collect();
            assert_eq!(read(&places.keyed_positions), firsts, "{what}");
            let cells: Vec<i64> = firsts.iter().flat_map(|first| *first..first + 4).collect();
            assert_eq!(read(&places.keyed_cells), cells, "{what}");
            // The one lane has all rows, and its planes begin with the first.
            let lanes = read(&places.lanes);
            assert_eq!(lanes[..4], [0, 0, tokens as i64, 0], "{what}");
            assert_eq!(lanes[4..], [0; 28], "{what}");
        }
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
        let bound = bound(40);
        let steps = (0..40).map(|from| (from, 1)).chain((0..36).map(|from| (from, 5)));
        for (from, tokens) in steps.chain([
            (0, 40),
            (0, 9),
            (1, 12),
            (2, 9),
            (10, 9),
            (11, 9),
            (12, 9),
            (21, 19),
            (22, 10),
        ]) {
            let Ok(rows) = tables.rows(&text, &bound, chunk(from, tokens));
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
            assert_eq!(rows.places, Places::new(chunk(from, tokens), &bound, 4));
            assert_eq!(rows.chunk(), chunk(from, tokens));
        }
    }
}
