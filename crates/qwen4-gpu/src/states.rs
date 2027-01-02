//! What a text leaves on the device for its next token.
//!
//! A model lists its states once, in a [`StateList`]. There are three kinds:
//!
//! - a [`Lane`] is a running value of fixed size, one for each text: the state and the window of a Gated DeltaNet, the
//!   window of the n-gram embedding;
//! - a [`Cell`] has a row for each token: the keys and the values of the sparse attention, the keys of its indexer;
//! - a [`Block`] has a row for each block of tokens, made from cells: the block keys of the indexer.
//!
//! The kind is in the type of the handle, so a running value cannot be given where a cache is wanted:
//!
//! ```compile_fail,E0308
//! # use inspiral_qwen4_gpu::states::{Cell, Lane, State};
//! fn keys(_: State<Cell>) {}
//! fn wrong(window: State<Lane>) { keys(window); }
//! ```
//!
//! [`Bound`] is the memory of the states of one text. It alone says which row belongs to which token: a [`Position`] in
//! the text is not a [`CellRow`] or a [`BlockRow`], even where the numbers are the same.
//!
//! ```compile_fail,E0308
//! # use inspiral_qwen4_gpu::states::{CellRow, Position};
//! fn row(_: CellRow) {}
//! fn wrong(token: Position) { row(token); }
//! ```

use std::marker::PhantomData;
use std::rc::Rc;

use inspiral_runtime::backend::Backend;
use inspiral_runtime::mem::{Packed, fill, h2d, pack};
use inspiral_runtime::rec::{Desc, Ext};
use inspiral_runtime::tensor::Ty;

/// The kind of a state, as a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A running value.
    Lane,
    /// A row for each token.
    Cell,
    /// A row for each block of tokens.
    Block,
}

/// A running value of fixed size, as the kind of a [`State`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lane {}

/// A row for each token, as the kind of a [`State`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cell {}

/// A row for each block of tokens, as the kind of a [`State`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Block {}

/// A state of a [`StateList`], of the kind `K`. It knows what the list says of it, so the memory of another list does
/// not take it for one of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct State<K> {
    at: usize,
    spec: StateSpec,
    kind: PhantomData<K>,
}

/// What a list says of a state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateSpec {
    /// The layer that has it, counted from 0.
    pub layer: usize,
    /// Its name in the layer.
    pub name: &'static str,
    /// Its kind.
    pub kind: Kind,
    /// All of a running value, or one row of the others.
    pub row: Desc,
}

/// The states of a model, in the order of their memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateList {
    specs: Vec<StateSpec>,
    block: usize,
}

impl StateList {
    /// No states yet, for blocks of `block` tokens.
    ///
    /// # Panics
    ///
    /// Panics if `block` is 0.
    pub fn new(block: usize) -> Self {
        assert!(block > 0, "a block without tokens");
        Self {
            specs: Vec::new(),
            block,
        }
    }

    /// Adds a running value of type `ty` and dims `ne`.
    ///
    /// # Panics
    ///
    /// Panics if `ne` has no dim or more than 4.
    pub fn lane(&mut self, layer: usize, name: &'static str, ty: Ty, ne: &[i64]) -> State<Lane> {
        self.add(layer, name, Kind::Lane, Desc::new(ty, ne))
    }

    /// Adds a state with a row of `width` values of type `ty` for each token.
    pub fn cell(&mut self, layer: usize, name: &'static str, ty: Ty, width: i64) -> State<Cell> {
        self.add(layer, name, Kind::Cell, Desc::new(ty, &[width]))
    }

    /// Adds a state with a row of `width` values of type `ty` for each block.
    pub fn block(&mut self, layer: usize, name: &'static str, ty: Ty, width: i64) -> State<Block> {
        self.add(layer, name, Kind::Block, Desc::new(ty, &[width]))
    }

    fn add<K>(&mut self, layer: usize, name: &'static str, kind: Kind, row: Desc) -> State<K> {
        let spec = StateSpec { layer, name, kind, row };
        self.specs.push(spec);
        State {
            at: self.specs.len() - 1,
            spec,
            kind: PhantomData,
        }
    }

    /// The states, in the order of their memory.
    pub fn specs(&self) -> &[StateSpec] {
        &self.specs
    }

    /// The number of tokens in a block.
    pub fn tokens_per_block(&self) -> usize {
        self.block
    }

    /// The whole of a state in the memory for `cells` tokens.
    fn whole(&self, spec: &StateSpec, cells: usize) -> Desc {
        let rows = match spec.kind {
            Kind::Lane => return spec.row,
            Kind::Cell => cells,
            Kind::Block => cells / self.block,
        };
        Desc::new(spec.row.ty, &[spec.row.ne[0], rows as i64])
    }
}

/// The place of a token in its text, counted from 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Position(pub usize);

/// The row of a token in the states of the kind [`Cell`]. [`Bound::cell`] gives it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CellRow(i32);

impl CellRow {
    /// Its number, as the kernels take it.
    pub fn number(self) -> i32 {
        self.0
    }
}

/// The row of a block of tokens in the states of the kind [`Block`]. [`Bound::block`] gives it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockRow(i32);

impl BlockRow {
    /// Its number, as the kernels take it.
    pub fn number(self) -> i32 {
        self.0
    }
}

/// The most tokens of a text: the kernels have a position in `f32`, which holds the whole numbers up to here.
pub const MOST_CELLS: usize = 1 << 24;

/// The memory of the states of one text of up to [`Bound::cells`] tokens.
///
/// The running values are zero at first, as the model takes them at the start of a text. The rows of the others have no
/// value until a token writes them.
pub struct Bound {
    states: StateList,
    cells: usize,
    tensors: Vec<Ext>,
    block_cells: Ext,
    block_ends: Ext,
    lanes: Packed,
    rows: Packed,
    tables: Packed,
    /// Which memory it is. What the CPU makes for its tokens has it too.
    id: Rc<()>,
}

impl Bound {
    /// Memory for a text of up to `cells` tokens.
    ///
    /// # Errors
    ///
    /// Returns the reason if `cells` is 0, above 2^24 or not a whole number of blocks, if `states` has no running value
    /// or no other, or if the device has no memory for them.
    pub fn new(be: &Backend, states: &StateList, cells: usize) -> Result<Self, String> {
        let block = states.block;
        if cells == 0 || !cells.is_multiple_of(block) {
            return Err(format!("states for {cells} tokens, which are not blocks of {block}"));
        }
        if cells > MOST_CELLS {
            return Err(format!(
                "states for {cells} tokens, and a text has at most {MOST_CELLS}"
            ));
        }
        let region = |lanes: bool, what: &str| {
            let of = states.specs.iter().filter(|spec| (spec.kind == Kind::Lane) == lanes);
            let of: Vec<Desc> = of.map(|spec| states.whole(spec, cells)).collect();
            if of.is_empty() {
                return Err(format!("the list has no state for {what}"));
            }
            be.packed(of, what, true)
        };
        let lanes = region(true, "the running values of a text")?;
        let rows = region(false, "the rows of a text")?;
        // Each region has its states in the order of the list.
        let mut ends = [0; 2];
        let tensors = states.specs.iter().map(|spec| {
            let (of, end) = match spec.kind {
                Kind::Lane => (&lanes, &mut ends[0]),
                Kind::Cell | Kind::Block => (&rows, &mut ends[1]),
            };
            let d = states.whole(spec, cells);
            let tensor = of.ext(*end, d).named(spec.name);
            *end = pack(*end, &d);
            tensor
        });
        let tensors = tensors.collect();
        let [of_cells, of_ends] = [Ty::I32, Ty::F32].map(|ty| Desc::new(ty, &[block as i64, (cells / block) as i64]));
        let tables = be.packed([of_cells, of_ends], "the cells of the blocks", true)?;
        let bound = Self {
            states: states.clone(),
            cells,
            tensors,
            block_cells: tables.ext(0, of_cells).named("block_cells"),
            block_ends: tables.ext(pack(0, &of_cells), of_ends).named("block_ends"),
            lanes,
            rows,
            tables,
            id: Rc::new(()),
        };
        let numbers: Vec<u8> = (0..cells)
            .flat_map(|cell| bound.cell(Position(cell)).number().to_le_bytes())
            .collect();
        h2d(&bound.block_cells, 0, &numbers)?;
        let ends: Vec<u8> = (0..cells)
            .flat_map(|cell| ((cell / block * block + block - 1) as f32).to_le_bytes())
            .collect();
        h2d(&bound.block_ends, 0, &ends)?;
        bound.clear()?;
        Ok(bound)
    }

    /// The row of the token at `position`. Past the end of the memory there is none: such a number may only stand where
    /// the token is masked.
    ///
    /// # Panics
    ///
    /// Panics if `position` is not a number that an `i32` holds.
    pub fn cell(&self, position: Position) -> CellRow {
        CellRow(i32::try_from(position.0).expect("a position of a text"))
    }

    /// The row of the block that the token at `position` is in, with the same limits as [`Bound::cell`].
    ///
    /// # Panics
    ///
    /// Panics if `position` is not a number that an `i32` holds.
    pub fn block(&self, position: Position) -> BlockRow {
        BlockRow(i32::try_from(position.0 / self.states.block).expect("a position of a text"))
    }

    /// The cells of the tokens of each block, I32 [tokens of a block, blocks].
    pub fn block_cells(&self) -> &Ext {
        &self.block_cells
    }

    /// The position of the last token of each block, for each of its tokens, F32 [tokens of a block, blocks].
    pub fn block_ends(&self) -> &Ext {
        &self.block_ends
    }

    /// The running values of layer `index`.
    pub fn lanes(&self, index: usize) -> impl Iterator<Item = &Ext> {
        let lanes = self.states.specs.iter().zip(&self.tensors);
        lanes
            .filter(move |(spec, _)| spec.kind == Kind::Lane && spec.layer == index)
            .map(|(_, tensor)| tensor)
    }

    /// All states of layer `index`.
    pub(crate) fn of_layer(&self, index: usize) -> impl Iterator<Item = &Ext> {
        let states = self.states.specs.iter().zip(&self.tensors);
        states
            .filter(move |(spec, _)| spec.layer == index)
            .map(|(_, tensor)| tensor)
    }

    /// Sets the running values to zero, for a new text. The rows of the last text stay until they are written again.
    ///
    /// # Errors
    ///
    /// Returns the runtime's reason if the device refuses the writes.
    pub fn clear(&self) -> Result<(), String> {
        let lanes = self.states.specs.iter().zip(&self.tensors);
        lanes
            .filter(|(spec, _)| spec.kind == Kind::Lane)
            .try_for_each(|(_, tensor)| fill(tensor, 0, tensor.d.nbytes(), 0))
    }

    /// The tensor of `state`: all of a running value, or the rows of the others, side by side.
    ///
    /// # Panics
    ///
    /// Panics if the list that this memory was made for has not the same state in its place.
    pub fn tensor<K>(&self, state: State<K>) -> &Ext {
        assert_eq!(
            self.states.specs.get(state.at),
            Some(&state.spec),
            "a state of another list"
        );
        &self.tensors[state.at]
    }

    /// Which memory it is.
    pub(crate) fn id(&self) -> &Rc<()> {
        &self.id
    }

    /// The list that this memory was made for.
    pub fn states(&self) -> &StateList {
        &self.states
    }

    /// The most tokens of a text.
    pub fn cells(&self) -> usize {
        self.cells
    }

    /// The bytes of the running values, those of the rows, and those of the two tables of the blocks.
    pub fn bytes(&self) -> [usize; 3] {
        [self.lanes.size(), self.rows.size(), self.tables.size()]
    }
}

#[cfg(test)]
mod tests {
    use inspiral_runtime::backend::{Backend, Checks, ExecOpts};
    use inspiral_runtime::mem::{d2h, h2d};
    use inspiral_runtime::ops::copy::cont;
    use inspiral_runtime::rec::{Desc, Ext, Rec};
    use inspiral_runtime::tensor::Ty::{F16, F32, I32};

    use super::{Bound, Position, StateList};

    fn backend() -> Backend {
        Backend::new(false, ExecOpts::default()).unwrap()
    }

    fn bytes(tensor: &Ext) -> Vec<u8> {
        let mut bytes = vec![0; tensor.d.nbytes()];
        d2h(tensor, 0, &mut bytes).unwrap();
        bytes
    }

    #[test]
    fn each_state_has_its_own_memory() {
        let mut list = StateList::new(4);
        let keys = list.cell(0, "keys", F16, 24);
        let window = list.lane(1, "window", F32, &[3, 10]);
        let blocks = list.block(0, "block_keys", F16, 7);
        let state = list.lane(1, "state", F32, &[5, 5, 2]);
        let bound = Bound::new(&backend(), &list, 12).unwrap();
        let tensors = [
            (bound.tensor(keys), Desc::new(F16, &[24, 12])),
            (bound.tensor(window), Desc::new(F32, &[3, 10])),
            (bound.tensor(blocks), Desc::new(F16, &[7, 3])),
            (bound.tensor(state), Desc::new(F32, &[5, 5, 2])),
        ];
        for (byte, (tensor, d)) in (1..).zip(tensors) {
            assert_eq!(tensor.d, d);
            h2d(tensor, 0, &vec![byte; d.nbytes()]).unwrap();
        }
        for (byte, (tensor, _)) in (1..).zip(tensors) {
            assert!(bytes(tensor).iter().all(|&found| found == byte), "{}", tensor.name);
        }
        // Each tensor is rounded up to 128 bytes.
        assert_eq!(bound.bytes(), [128 + 256, 640 + 128, 128 + 128]);
        assert_eq!(bound.cells(), 12);

        bound.clear().unwrap();
        for (byte, (tensor, _)) in (1..).zip(tensors) {
            let expected = if tensor.at == bound.tensor(window).at || tensor.at == bound.tensor(state).at {
                0
            } else {
                byte
            };
            assert!(bytes(tensor).iter().all(|&found| found == expected), "{}", tensor.name);
        }
    }

    #[test]
    fn a_text_starts_with_running_values_of_zero() {
        let mut list = StateList::new(4);
        let state = list.lane(0, "state", F32, &[5, 5, 2]);
        list.cell(0, "keys", F16, 24);
        // Without a device, memory that nothing wrote has other bytes than 0.
        let bound = Bound::new(&backend(), &list, 4).unwrap();
        assert!(bytes(bound.tensor(state)).iter().all(|&byte| byte == 0));
    }

    #[test]
    #[should_panic(expected = "a state of another list")]
    fn a_state_of_another_list_is_refused() {
        let [mut list, mut other] = [(); 2].map(|()| StateList::new(4));
        list.lane(0, "state", F32, &[5]);
        list.cell(0, "keys", F16, 24);
        other.lane(0, "state", F32, &[5]);
        // The same place, name and kind, in another layer.
        let keys = other.cell(1, "keys", F16, 24);
        Bound::new(&backend(), &list, 4).unwrap().tensor(keys);
    }

    #[test]
    fn a_list_has_running_values_and_rows() {
        let mut list = StateList::new(4);
        list.lane(0, "state", F32, &[5]);
        let reason = Bound::new(&backend(), &list, 4).err();
        assert_eq!(reason.as_deref(), Some("the list has no state for the rows of a text"));
    }

    #[test]
    fn a_plan_can_read_the_states() {
        let mut list = StateList::new(4);
        let window = list.lane(0, "window", F32, &[3, 8]);
        let keys = list.cell(0, "keys", F16, 24);
        // With these checks a plan may read only memory that was declared for it.
        let checks = ExecOpts {
            checks: Checks::Effects,
            ..ExecOpts::default()
        };
        let be = Backend::new(false, checks).unwrap();
        let bound = Bound::new(&be, &list, 4).unwrap();
        for tensor in [bound.tensor(window), bound.tensor(keys)] {
            let r = Rec::new();
            r.out(cont(&r, r.external(tensor)).unwrap());
            be.plan_with(r).unwrap();
        }
    }

    #[test]
    fn the_tables_have_the_cells_and_the_end_of_each_block() {
        let mut list = StateList::new(4);
        let [window, state] = ["window", "state"].map(|name| list.lane(2, name, F32, &[5]));
        list.lane(1, "window", F32, &[5]);
        list.block(2, "block_keys", F16, 7);
        let bound = Bound::new(&backend(), &list, 12).unwrap();
        let (cells, ends) = (bound.block_cells(), bound.block_ends());
        assert_eq!([cells.d, ends.d], [I32, F32].map(|ty| Desc::new(ty, &[4, 3])));
        let words = |tensor: &Ext| -> Vec<[u8; 4]> { bytes(tensor).as_chunks().0.to_vec() };
        let cells: Vec<i32> = words(cells).into_iter().map(i32::from_le_bytes).collect();
        assert_eq!(cells, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
        let ends: Vec<f32> = words(ends).into_iter().map(f32::from_le_bytes).collect();
        assert_eq!(ends, [3.0, 3.0, 3.0, 3.0, 7.0, 7.0, 7.0, 7.0, 11.0, 11.0, 11.0, 11.0]);

        for (position, cell, block) in [(0, 0, 0), (3, 3, 0), (4, 4, 1), (11, 11, 2)] {
            let position = Position(position);
            assert_eq!(bound.cell(position).number(), cell);
            assert_eq!(bound.block(position).number(), block);
        }
        let lanes: Vec<&Ext> = bound.lanes(2).collect();
        assert_eq!(lanes, [bound.tensor(window), bound.tensor(state)]);
        assert_eq!(bound.lanes(0).count(), 0);
    }

    #[test]
    fn a_text_has_whole_blocks() {
        let mut list = StateList::new(4);
        list.lane(0, "state", F32, &[5]);
        list.block(0, "block_keys", F16, 7);
        for cells in [0, 6] {
            let reason = Bound::new(&backend(), &list, cells).err();
            let expected = format!("states for {cells} tokens, which are not blocks of 4");
            assert_eq!(reason, Some(expected));
        }
        let reason = Bound::new(&backend(), &list, (1 << 24) + 4).err();
        let expected = "states for 16777220 tokens, and a text has at most 16777216";
        assert_eq!(reason.as_deref(), Some(expected));
    }
}
