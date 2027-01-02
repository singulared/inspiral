//! The layers of the model over a chunk of a text, and what is before the first and after the last one.
//!
//! A layer adds to the stream twice: the output of its attention, then that of its experts. Each of the two reads the
//! stream through a gated residual. A layer with an n-gram embedding adds that before both.
//!
//! The dense matrices of a chunk go through the library's product in `f16`, but for the small one of the two gates of
//! Gated DeltaNet, which is in `f32`. Those of the pack that are quantized are decoded right before their product, so
//! only one of them has memory at a time. The next chunk decodes them again. The experts' matrices stay as they are:
//! their kernel decodes what it multiplies.

use inspiral_runtime::lk::Eff;
use inspiral_runtime::ops::blas::{dense_gemm, sgemm};
use inspiral_runtime::ops::copy::{copy, set_rows};
use inspiral_runtime::ops::elem::swiglu;
use inspiral_runtime::ops::exl3::exl3_fold;
use inspiral_runtime::ops::kda::{gdn_gate, gdn_scan, kda_conv, kda_keep};
use inspiral_runtime::ops::moe::{Routing, exl3_moe_gemm, moe_combine_gated, softmax_router};
use inspiral_runtime::ops::ngram::{ngram_embedding, ngram_keep};
use inspiral_runtime::ops::norm::{l2_norm_add_eps, rms_norm_gate};
use inspiral_runtime::ops::residual::{
    Branches, gated_residual_mix, gated_residual_read_blas, gated_residual_write, spread, stream_rows,
};
use inspiral_runtime::ops::sparse::{
    Chosen, NormRope, block_choice, chosen_cells, rms_norm_rope, rows_mean, sparse_attn_kv,
};
use inspiral_runtime::rec::{Ext, Mem, Rec, Tn};
use inspiral_runtime::tensor::Ty;

use crate::chunk::{Chunk, HostRows, Places, Value};
use crate::graph::{AttentionStates, DeltaNetStates, Graph, SparseStates};
use crate::states::{Bound, Lane, State};
use crate::weights::{Attention, DeltaNet, Matrix, Moe, Ngram, Sparse, Stack};

/// The bytes of an `f32`.
const F: usize = 4;

/// The epsilon that Gated DeltaNet adds to the sum of squares of a query and of a key. The model has it in its code,
/// not in its configuration.
const UNIT_EPS: f32 = 1e-6;

/// Where the values of an input come from.
enum Input {
    /// The places of the chunk's tokens: these bytes.
    Places(Vec<u8>),
    /// The n-gram embeddings of this layer, from the pack.
    Ngram(usize),
    /// The embeddings of the tokens, from the pack.
    Embedding,
}

/// The places of the chunk's tokens as inputs of the recording: the fields of [`Places`].
#[derive(Clone, Copy)]
struct PlaceInputs {
    positions: Tn,
    cells: Tn,
    first_block: Tn,
    tail: Tn,
    tail_positions: Tn,
    ended_cells: Tn,
    ended_positions: Tn,
    ended_rows: Tn,
}

/// Tensors of a recorded layer, for a check to read. A run gives back those that the recording has as its outputs.
pub struct Parts {
    /// The stream after the n-gram embedding, F32 [hidden, branches, tokens], in a layer that has one.
    pub after_ngram: Option<Tn>,
    /// What the attention reads, F32 [hidden, tokens].
    pub attention_input: Tn,
    /// What it gives, of the same dims.
    pub attention_output: Tn,
    /// The cells that each token attends to, in a layer with a sparse attention.
    pub chosen: Option<Chosen>,
    /// What the experts read, F32 [hidden, tokens].
    pub moe_input: Tn,
    /// What they give, of the same dims.
    pub moe_output: Tn,
    /// The experts of each token.
    pub routing: Routing,
}

/// The layers over one chunk of a text, in one recording. [`Graph::pass`] makes it.
pub struct Pass<'a> {
    graph: &'a Graph,
    r: &'a Rec,
    text: &'a Bound,
    chunk: Chunk,
    places: Option<PlaceInputs>,
    inputs: Vec<(Tn, Input)>,
}

impl<'a> Pass<'a> {
    pub(crate) fn new(graph: &'a Graph, r: &'a Rec, text: &'a Bound, chunk: Chunk) -> Result<Self, String> {
        if text.states() != graph.states() {
            return Err("the memory of a text with other states than the model has".to_owned());
        }
        if chunk.end().0 > text.cells() {
            let (end, cells) = (chunk.end().0, text.cells());
            return Err(format!("a chunk up to token {end}, and the states have {cells} rows"));
        }
        Ok(Self {
            graph,
            r,
            text,
            chunk,
            places: None,
            inputs: Vec::new(),
        })
    }

    /// Records the stream before the first layer: the embedding of each token, in every branch.
    ///
    /// # Errors
    ///
    /// Returns the runtime's reason.
    pub fn embedding(&mut self) -> Result<Branches, String> {
        let hidden = self.graph.hidden() as i64;
        let embedding = self.r.input(Ty::F32, &[hidden, self.chunk.rows()])?;
        self.inputs.push((embedding, Input::Embedding));
        spread(self.r, embedding)
    }

    /// Records what the output head reads for the last `tokens` tokens of the chunk, F32 [hidden, tokens], from the
    /// stream `x` after the last layer.
    ///
    /// # Errors
    ///
    /// Returns the reason if `x` has not so many rows, or 0 are asked for, or the runtime's.
    ///
    /// # Panics
    ///
    /// Can panic if `x` is of another recording.
    pub fn vectors(&self, x: Branches, tokens: usize) -> Result<Tn, String> {
        let r = self.r;
        let d = r.d(x.tensor());
        let (hidden, branches, rows) = (d.ne[0], d.ne[1], d.ne[2]);
        let (wanted, row) = (tokens as i64, d.nb[2]);
        if !(1..=rows).contains(&wanted) {
            return Err(format!("the vectors of {tokens} tokens, from a stream of {rows}"));
        }
        let last = r.view_3d(
            x.tensor(),
            [hidden, branches, wanted],
            d.nb[1],
            row,
            (rows - wanted) as usize * row,
        )?;
        let mixer = self.graph.weights().mixer.of(r, self.graph.eps())?;
        gated_residual_mix(r, stream_rows(r, last)?, &mixer)
    }

    /// Records layer `index` over the stream `x`, and the launches that store what it keeps for the next tokens of the
    /// text. The states must be those after the token before the chunk. A chunk changes them, so it runs once.
    ///
    /// # Errors
    ///
    /// Returns the runtime's reason if there is no kernel for a part of the layer at its size, or the one for an `x`
    /// that has not a row for each token, or for a layer that the recording has already.
    ///
    /// # Panics
    ///
    /// Panics if the model has no layer `index`, and can panic if `x` is of another recording.
    pub fn layer(&mut self, index: usize, x: Branches) -> Result<(Branches, Parts), String> {
        let (r, graph) = (self.r, self.graph);
        let (layer, states) = (&graph.weights().layers[index], &graph.layers()[index]);
        let rows = r.d(x.tensor()).ne[2];
        if rows != self.chunk.rows() {
            return Err(format!("a stream of {rows} rows, for a chunk of {}", self.chunk.rows()));
        }
        // A second time the layer would go on from the states that the first has changed, or from those before it.
        if self.text.of_layer(index).any(|state| self.stored(state)) {
            return Err(format!("layer {index} is in the recording already"));
        }
        let others = || format!("the states of layer {index} are not those of its weights");
        let (x, after_ngram) = match (&layer.ngram, states.ngram) {
            (None, None) => (x, None),
            (Some(weights), Some(window)) => {
                let x = self.ngram(index, weights, window, x)?;
                let after = x.tensor();
                (x, Some(after))
            }
            _ => return Err(others()),
        };
        let residual = layer.attention_residual.of(r, graph.eps())?;
        let (attention_input, site) = gated_residual_read_blas(r, x, &residual)?;
        let (attention_output, chosen) = match (&layer.attention, &states.attention) {
            (Attention::DeltaNet(weights), AttentionStates::DeltaNet(states)) => {
                (self.delta_net(weights, states, attention_input)?, None)
            }
            (Attention::Sparse(weights), AttentionStates::Sparse(states)) => {
                let (output, chosen) = self.sparse(weights, states, attention_input)?;
                (output, Some(chosen))
            }
            _ => return Err(others()),
        };
        let x = gated_residual_write(r, site, attention_output)?;
        let residual = layer.moe_residual.of(r, graph.eps())?;
        let (moe_input, site) = gated_residual_read_blas(r, x, &residual)?;
        let (moe_output, routing) = self.moe(&layer.moe, moe_input)?;
        let x = gated_residual_write(r, site, moe_output)?;
        self.stores_its_states(index)?;
        let parts = Parts {
            after_ngram,
            attention_input,
            attention_output,
            chosen,
            moe_input,
            moe_output,
            routing,
        };
        Ok((x, parts))
    }

    /// The inputs of the recording that the layers made, with their values: the places of the chunk's tokens, and those
    /// of `rows`.
    ///
    /// # Errors
    ///
    /// Returns the reason if `rows` has none for a layer, or rows of another size or of another number of tokens.
    pub fn feeds<'b>(&'b self, rows: &'b HostRows) -> Result<Vec<(Tn, &'b [u8])>, String> {
        let of = |(tensor, input): &'b (Tn, Input)| {
            let bytes = match input {
                Input::Places(bytes) => bytes,
                Input::Embedding => rows.embedding(),
                Input::Ngram(index) => {
                    let missing = || format!("no n-gram embeddings for layer {index}");
                    rows.ngram(*index).ok_or_else(missing)?
                }
            };
            let expected = self.r.d(*tensor).nbytes();
            if bytes.len() != expected {
                return Err(format!("{} bytes, for an input of {expected}", bytes.len()));
            }
            Ok((*tensor, bytes))
        };
        self.inputs.iter().map(of).collect()
    }

    /// An input of the dims `ne` with the places `values`.
    fn places_of<V: Value>(&mut self, ne: &[i64], values: &[V]) -> Result<Tn, String> {
        let tensor = self.r.input(V::TY, ne)?;
        let bytes = values.iter().flat_map(|value| value.bytes()).collect();
        self.inputs.push((tensor, Input::Places(bytes)));
        Ok(tensor)
    }

    /// The places of the chunk's tokens. The first layer that reads them makes the inputs, as a plan refuses an input
    /// that nothing reads.
    fn places(&mut self) -> Result<PlaceInputs, String> {
        if let Some(places) = self.places {
            return Ok(places);
        }
        let block = self.graph.states().tokens_per_block();
        let places = Places::new(self.chunk, self.text, block);
        let (rows, block) = (self.chunk.rows(), block as i64);
        let ended = places.ended_rows.len() as i64;
        let places = PlaceInputs {
            positions: self.places_of(&[rows], &places.positions)?,
            cells: self.places_of(&[rows], &places.cells)?,
            first_block: self.places_of(&[rows], &places.first_block)?,
            tail: self.places_of(&[block - 1, rows], &places.tail)?,
            tail_positions: self.places_of(&[block - 1, rows], &places.tail_positions)?,
            ended_cells: self.places_of(&[block, ended], &places.ended_cells)?,
            ended_positions: self.places_of(&[ended], &places.ended_positions)?,
            ended_rows: self.places_of(&[ended], &places.ended_rows)?,
        };
        self.places = Some(places);
        Ok(places)
    }

    /// The tensor of a running value.
    fn lane(&self, state: State<Lane>) -> Tn {
        self.r.external(self.text.tensor(state))
    }

    /// Records `store`, a launch that writes a running value. Nothing reads its output, so it is a sink. It is pinned
    /// too, to run where it is recorded: what it copies from would else keep its memory until the last layer.
    fn store(&self, store: Tn) {
        self.r.pin(store);
        self.r.sink(store);
    }

    /// Records the launch that writes `rows` to the rows `places` of `state`, and gives all of it with them. It is a
    /// sink although the layer reads what it gives: a chunk without an output does not need all that its last layers
    /// compute, and its rows must still be there for the next chunk.
    ///
    /// # Safety
    ///
    /// In every run, each of `places` is a row of `state`.
    unsafe fn store_rows<K>(&self, state: State<K>, rows: Tn, places: Tn) -> Result<Tn, String> {
        let state = self.r.external(self.text.tensor(state));
        // SAFETY: the caller's condition is that of the builder.
        let stored = unsafe { set_rows(self.r, state, rows, places)? };
        self.r.sink(stored);
        Ok(stored)
    }

    /// Whether a sink of the recording writes to `state`.
    fn stored(&self, state: &Ext) -> bool {
        let r = self.r;
        let state = r.external(state);
        let root = |t: Tn| match r.mem(t) {
            Mem::View { root, .. } => root,
            _ => t,
        };
        r.sinks().iter().any(|&sink| {
            let node = r.recorded(sink);
            let mut sources = node.src.iter().zip(node.eff);
            sources.any(|(source, eff)| {
                matches!(eff, Eff::Out | Eff::OutPart | Eff::InOut) && source.map(root) == Some(state)
            })
        })
    }

    /// An `Err` unless the recording stores each state of layer `index`, whatever its outputs are. Without that the
    /// next chunk would read what was there before this one, and its output would only be a little wrong.
    fn stores_its_states(&self, index: usize) -> Result<(), String> {
        match self.text.of_layer(index).find(|state| !self.stored(state)) {
            Some(state) => Err(format!("layer {index} does not store its state {:?}", state.name)),
            None => Ok(()),
        }
    }

    /// The product of `x` F32 [inputs, tokens] with a matrix in `f16`, [inputs, outputs]: F32 [outputs, tokens].
    fn product(&self, weight: Tn, x: Tn) -> Result<Tn, String> {
        // SAFETY: the builder holds both tensors to the sizes of the product that it asks the library for, and the
        // library reads and writes no more than those.
        unsafe { dense_gemm(self.r, weight, self.half(x)?) }
    }

    /// `x` in `f16`, once for all the products that read it. It is pinned, to run before the decode of the first matrix
    /// that it is multiplied with, which would else have its memory while all of `x` is made.
    fn half(&self, x: Tn) -> Result<Tn, String> {
        let x = self.r.cast_f16(x)?;
        self.r.pin(x);
        Ok(x)
    }

    /// The product of `x` with a quantized matrix, which is decoded for it with its scales folded in.
    fn quantized(&self, matrix: &Matrix, x: Tn) -> Result<Tn, String> {
        self.half(x)?;
        // SAFETY: the builder refuses a matrix of other bits than its kernels take and one that they cannot cut in
        // whole blocks, and `Exl3Matrix` holds the tensors of the matrix to one another.
        let weight = unsafe { exl3_fold(self.r, matrix.of(self.r)?)? };
        self.product(weight, x)
    }

    /// The stream after the n-gram embedding of layer `index`.
    fn ngram(&mut self, index: usize, w: &Ngram, window: State<Lane>, x: Branches) -> Result<Branches, String> {
        let (r, rows) = (self.r, self.chunk.rows());
        let [embed, outputs, ..] = w.key_value.d.ne;
        let embedding = r.input(Ty::F32, &[embed, rows])?;
        self.inputs.push((embedding, Input::Ngram(index)));
        // The key and the value are one product, the key's outputs first.
        let product = self.product(r.external(&w.key_value), embedding)?;
        let (width, row) = (w.key_norm.d.ne[0], outputs as usize * F);
        let key = r.view_2d(product, width, rows, row, 0)?;
        let value = r.view_2d(product, outputs - width, rows, row, width as usize * F)?;
        let (weights, window) = (w.of(r, self.graph.eps())?, self.lane(window));
        let (x, packed) = ngram_embedding(r, x, key, value, &weights, window)?;
        self.store(ngram_keep(r, &packed, window, rows)?);
        Ok(x)
    }

    /// The output of a Gated DeltaNet for its input `x`.
    fn delta_net(&self, w: &DeltaNet, states: &DeltaNetStates, x: Tn) -> Result<Tn, String> {
        let (r, rows) = (self.r, self.chunk.rows());
        let (window, state) = (self.lane(states.window), self.lane(states.state));
        let ([key, value, heads, _], channels) = (r.d(state).ne, w.conv.d.ne[1]);
        // The channels are the queries and the keys of all key heads, then the values of all heads.
        let key_heads = (channels - heads * value) / (2 * key);
        let (head, row) = (value as usize * F, (heads * value) as usize * F);
        let keys = (2 * key_heads * key) as usize * F;

        let mixed = self.quantized(&w.qkv, x)?;
        // SAFETY: the builders hold the tensors to one another's sizes, and the kernels take no index from a tensor.
        let conv = unsafe { kda_conv(r, mixed, window, r.external(&w.conv))? };
        // SAFETY: as above; `conv` has read the window before this one's store writes it.
        let after = unsafe { kda_keep(r, mixed, window, conv, rows)? };
        self.store(copy(r, after, window)?);

        // A key head serves several heads: a dim at a stride of 0 reads its query and its key again for each.
        let ne = [key, heads / key_heads, 2 * key_heads, rows];
        let units = r.view_4d(conv, ne, [0, key as usize * F, channels as usize * F], 0)?;
        let units = l2_norm_add_eps(r, units, UNIT_EPS)?;
        let (unit, units_row) = (key as usize * F, (heads * key) as usize * F);
        let query = r.view_3d(units, [key, heads, rows], unit, 2 * units_row, 0)?;
        let key = r.view_3d(units, [key, heads, rows], unit, 2 * units_row, units_row)?;
        let values = r.view_3d(conv, [value, heads, rows], head, channels as usize * F, keys)?;

        // Both gates are one product, the decay's rows first.
        // SAFETY: the builder holds both tensors to the sizes of the product.
        let gates = unsafe { sgemm(r, r.external(&w.gates), x)? };
        let (half, both) = (heads as usize * F, 2 * heads as usize * F);
        let decay = r.view_2d(gates, heads, rows, both, 0)?;
        let rate = r.view_2d(gates, heads, rows, both, half)?;
        let gates = gdn_gate(r, decay, r.external(&w.dt_bias), r.external(&w.decay), rate, value)?;
        let decay = r.view_3d(gates, [value, heads, rows], head, row, 0)?;
        let rate = r.view_3d(gates, [1, heads, rows], F, half, row * rows as usize)?;

        // SAFETY: as for the convolution.
        let scores = unsafe { gdn_scan(r, query, key, values, decay, rate, state, 1)? };
        // After the rows of the tokens lies the state after the last one.
        let d = r.d(state);
        let after = r.view_3d(
            scores,
            [d.ne[0], d.ne[1], d.ne[2]],
            d.nb[1],
            d.nb[2],
            row * rows as usize,
        )?;
        self.store(copy(r, after, state)?);

        let scores = r.view_3d(scores, [value, heads, rows], head, row, 0)?;
        let gate = self.quantized(&w.z, x)?;
        let gate = r.view_3d(gate, [value, heads, rows], head, row, 0)?;
        let y = rms_norm_gate(r, scores, r.external(&w.norm), gate, self.graph.eps())?;
        self.quantized(&w.out, r.view_2d(y, heads * value, rows, row, 0)?)
    }

    /// The output of a sparse attention for its input `x`, and the cells that each token attended to.
    fn sparse(&mut self, w: &Sparse, states: &SparseStates, x: Tn) -> Result<(Tn, Chosen), String> {
        let places = self.places()?;
        let (r, rows, graph) = (self.r, self.chunk.rows(), self.graph);
        let rates = r.external(&graph.weights().rates);
        let norm = |w: &Ext| NormRope::new(r, r.external(w), rates, graph.eps());
        let head = w.q_norm.d.ne[0];
        let (heads, head_bytes) = (w.o.suh.d.ne[0] / head, head as usize * F);

        // Each head has its query and then its gate.
        let product = self.quantized(&w.q, x)?;
        let row = 2 * heads as usize * head_bytes;
        let query = r.view_3d(product, [head, heads, rows], 2 * head_bytes, row, 0)?;
        let gate = r.view_3d(product, [head, heads, rows], 2 * head_bytes, row, head_bytes)?;
        let query = rms_norm_rope(r, query, &norm(&w.q_norm)?, places.positions)?;

        let width = w.k.svh.d.ne[0];
        let product = self.quantized(&w.k, x)?;
        let key = r.view_3d(product, [head, width / head, rows], head_bytes, width as usize * F, 0)?;
        let key = rms_norm_rope(r, key, &norm(&w.k_norm)?, places.positions)?;
        let key = r.view_2d(key, width, rows, width as usize * F, 0)?;
        let value = self.quantized(&w.v, x)?;
        // SAFETY: each run has the rows of the chunk's tokens here, by the condition of `Graph::pass`, and `Pass::new`
        // holds those to the rows that the states have.
        let keys = unsafe { self.store_rows(states.keys, key, places.cells)? };
        // SAFETY: as above.
        let values = unsafe { self.store_rows(states.values, value, places.cells)? };

        // The heads of the indexer's queries, and as the last head its key.
        let index_head = w.indexer.q_norm.d.ne[0];
        let (head_bytes, width) = (index_head as usize * F, w.indexer.qk.svh.d.ne[0]);
        let (heads, row) = (width / index_head - 1, width as usize * F);
        let product = self.quantized(&w.indexer.qk, x)?;
        let query_index = r.view_3d(product, [index_head, heads, rows], head_bytes, row, 0)?;
        let query_index = rms_norm_rope(r, query_index, &norm(&w.indexer.q_norm)?, places.positions)?;
        let key_index = r.view_2d(product, index_head, rows, row, heads as usize * head_bytes)?;
        // SAFETY: as above.
        let index_keys = unsafe { self.store_rows(states.index_keys, key_index, places.cells)? };
        // The key of each block that is complete now: the mean of its tokens' keys, at the place of its first token.
        // SAFETY: as above. The cells are of blocks that end in the chunk, so they are rows of the cache, and the chunk
        // or one before it wrote them.
        let mean = unsafe { rows_mean(r, index_keys, places.ended_cells)? };
        let ended = r.d(mean).ne[1];
        let mean = r.view_3d(mean, [index_head, 1, ended], head_bytes, head_bytes, 0)?;
        let key_block = rms_norm_rope(r, mean, &norm(&w.indexer.k_norm)?, places.ended_positions)?;
        let key_block = r.view_2d(key_block, index_head, ended, head_bytes, 0)?;
        // SAFETY: as above, with the rows of those blocks.
        let block_keys = unsafe { self.store_rows(states.block_keys, key_block, places.ended_rows)? };

        // No token of the chunk sees a later block than the last complete one, so the others need no score.
        let blocks = self.chunk.end().0 / graph.states().tokens_per_block();
        let most = graph.blocks_a_token().min(blocks) as u32;
        let (positions, first) = (places.positions, places.first_block);
        // SAFETY: as above, each run has 0 in `first`, where the text's rows begin. They are as many as the states have
        // blocks, and `blocks` are no more than those.
        let choice = unsafe { block_choice(r, query_index, block_keys, positions, first, blocks as i64, most)? };
        let [cells, ends] = [self.text.block_cells(), self.text.block_ends()].map(|e| r.external(e));
        let chosen = chosen_cells(r, &choice, cells, ends, None, places.tail, places.tail_positions)?;
        // SAFETY: as above, the cells are of the text's blocks and of the tokens after them. Of those only the ones up to
        // the token itself are not masked, which are rows of the caches.
        let y = unsafe { sparse_attn_kv(r, query, gate, keys, values, &chosen)? };
        let (width, row) = (r.d(y).ne[0] * r.d(y).ne[1], r.d(y).nb[2]);
        Ok((self.quantized(&w.o, r.view_2d(y, width, rows, row, 0)?)?, chosen))
    }

    /// The output of the experts for their input `x`, and the experts of each token.
    fn moe(&self, w: &Moe, x: Tn) -> Result<(Tn, Routing), String> {
        let (r, rows) = (self.r, self.chunk.rows());
        let [hidden, outputs, ..] = w.router_f16.d.ne;
        // One product gives the logits of the experts and, as its last output, the gate of the shared expert.
        let product = self.product(r.external(&w.router_f16), x)?;
        let (experts, row) = (outputs - 1, outputs as usize * F);
        let logits = r.view_2d(product, experts, rows, row, 0)?;
        let gate = r.view_2d(product, 1, rows, row, experts as usize * F)?;
        let routing = softmax_router(r, logits, self.graph.experts_a_token() as i64)?;

        // SAFETY: the ids are the routing's, which are below the number of its logits, the experts of the stack. The
        // builder holds the other sizes to one another.
        let stack = |stack: &Stack, x: Tn| unsafe { exl3_moe_gemm(r, x, routing.ids(), stack.of(r)?, false) };
        let each = r.view_3d(x, [hidden, 1, rows], hidden as usize * F, hidden as usize * F, 0)?;
        let inner = swiglu(r, stack(&w.gate, each)?, stack(&w.up, each)?, f32::INFINITY)?;
        let chosen = stack(&w.down, inner)?;

        let [shared_gate, up, down] = &w.shared;
        let inner = swiglu(
            r,
            self.quantized(shared_gate, x)?,
            self.quantized(up, x)?,
            f32::INFINITY,
        )?;
        let shared = self.quantized(down, inner)?;
        let y = moe_combine_gated(r, chosen, &routing, shared, gate)?;
        Ok((y, routing))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::fmt::Write;
    use std::fs;
    use std::path::Path;

    use inspiral_runtime::backend::{Backend, ExecOpts};
    use inspiral_runtime::lk::Eff;
    use inspiral_runtime::ops::copy::copy;
    use inspiral_runtime::ops::residual::{Branches, stream_rows};
    use inspiral_runtime::rec::{Desc, Effects, Ext, Leaf, Mem, Name, Op, Planned, Rec, Tn};
    use inspiral_runtime::tensor::Ty::{F32, I32};

    use super::{Input, Parts, Pass, PlaceInputs};
    use crate::chunk::{Chunk, HostRows};
    use crate::graph::{AttentionStates, CHUNK_ROWS, Graph};
    use crate::states::{Bound, Kind, Position, StateList};
    use crate::weights::published::{config, weights};
    use crate::weights::{Attention, GatedResidual, Matrix, Mixer, Stack};

    /// A backend without a device, the graph of the published pack, and the memory of a text. The weights have
    /// addresses and no memory, so a plan can be made of them and not run.
    fn published(cells: usize) -> (Backend, Graph, Bound) {
        let be = Backend::new(false, ExecOpts::default()).unwrap();
        let graph = Graph::new(&be, weights(), &config(|_| ())).unwrap();
        let text = Bound::new(&be, graph.states(), cells).unwrap();
        (be, graph, text)
    }

    fn chunk(from: usize, tokens: usize) -> Chunk {
        Chunk::new(Position(from), tokens).unwrap()
    }

    fn begin<'a>(graph: &'a Graph, r: &'a Rec, text: &'a Bound, chunk: Chunk) -> Result<Pass<'a>, String> {
        // SAFETY: the tests have no device, so none of them runs a plan.
        unsafe { graph.pass(r, text, chunk) }
    }

    fn stream(r: &Rec, rows: usize) -> Branches {
        stream_rows(r, r.input(F32, &[2048, 4, rows as i64]).unwrap()).unwrap()
    }

    /// The names of the weights of all layers and of the states of `text`, by their addresses.
    fn names(graph: &Graph, text: &Bound) -> HashMap<u64, String> {
        let mut names = HashMap::new();
        let mut name = |e: &Ext, what: String| {
            let before = names.insert(e.at.0.get(), what);
            assert_eq!(before, None, "two tensors at one address");
        };
        let matrix = |name: &mut dyn FnMut(&Ext, String), m: &Matrix, what: String| {
            let parts = [(&m.trellis, "trellis"), (&m.suh, "suh"), (&m.svh, "svh")];
            parts
                .into_iter()
                .for_each(|(e, part)| name(e, format!("{what}.{part}")));
        };
        let stack = |name: &mut dyn FnMut(&Ext, String), m: &Stack, what: String| {
            let parts = [(&m.trellis, "trellis"), (&m.suh, "suh"), (&m.svh, "svh")];
            parts
                .into_iter()
                .for_each(|(e, part)| name(e, format!("{what}.{part}")));
        };
        let residual = |name: &mut dyn FnMut(&Ext, String), m: &GatedResidual, what: String| {
            let mixer = &m.mixer;
            let parts = [(&mixer.norm, "norm"), (&mixer.down, "down"), (&mixer.up, "up")];
            parts
                .into_iter()
                .for_each(|(e, part)| name(e, format!("{what}.{part}")));
            name(&m.inject, format!("{what}.inject"));
        };
        for (index, layer) in graph.weights().layers.iter().enumerate() {
            let of = |what: &str| format!("layer {index} {what}");
            if let Some(ngram) = &layer.ngram {
                name(&ngram.key_value, of("ngram.key_value"));
                name(&ngram.query_norm, of("ngram.query_norm"));
                name(&ngram.key_norm, of("ngram.key_norm"));
                name(&ngram.conv_norm, of("ngram.conv_norm"));
                name(&ngram.conv, of("ngram.conv"));
            }
            residual(&mut name, &layer.attention_residual, of("attention_residual"));
            residual(&mut name, &layer.moe_residual, of("moe_residual"));
            match &layer.attention {
                Attention::DeltaNet(net) => {
                    matrix(&mut name, &net.qkv, of("qkv"));
                    matrix(&mut name, &net.z, of("z"));
                    matrix(&mut name, &net.out, of("out"));
                    name(&net.gates, of("gates"));
                    name(&net.conv, of("conv"));
                    name(&net.dt_bias, of("dt_bias"));
                    name(&net.decay, of("decay"));
                    name(&net.norm, of("norm"));
                }
                Attention::Sparse(sparse) => {
                    matrix(&mut name, &sparse.q, of("q"));
                    matrix(&mut name, &sparse.k, of("k"));
                    matrix(&mut name, &sparse.v, of("v"));
                    matrix(&mut name, &sparse.o, of("o"));
                    name(&sparse.q_norm, of("q_norm"));
                    name(&sparse.k_norm, of("k_norm"));
                    matrix(&mut name, &sparse.indexer.qk, of("indexer.qk"));
                    name(&sparse.indexer.q_norm, of("indexer.q_norm"));
                    name(&sparse.indexer.k_norm, of("indexer.k_norm"));
                }
            }
            name(&layer.moe.router, of("router"));
            name(&layer.moe.router_f16, of("router_f16"));
            stack(&mut name, &layer.moe.gate, of("experts.gate"));
            stack(&mut name, &layer.moe.up, of("experts.up"));
            stack(&mut name, &layer.moe.down, of("experts.down"));
            for (shared, part) in layer.moe.shared.iter().zip(["gate", "up", "down"]) {
                matrix(&mut name, shared, of(&format!("shared.{part}")));
            }
            let states = &graph.layers()[index];
            if let Some(window) = states.ngram {
                name(text.tensor(window), of("state ngram_window"));
            }
            match states.attention {
                AttentionStates::DeltaNet(states) => {
                    name(text.tensor(states.window), of("state window"));
                    name(text.tensor(states.state), of("state state"));
                }
                AttentionStates::Sparse(states) => {
                    name(text.tensor(states.keys), of("state keys"));
                    name(text.tensor(states.values), of("state values"));
                    name(text.tensor(states.index_keys), of("state index_keys"));
                    name(text.tensor(states.block_keys), of("state block_keys"));
                }
            }
        }
        let weights = graph.weights();
        let Mixer { norm, down, up } = &weights.mixer;
        name(norm, "mixer.norm".to_owned());
        name(down, "mixer.down".to_owned());
        name(up, "mixer.up".to_owned());
        matrix(&mut name, &weights.head, "head".to_owned());
        name(&weights.rates, "rates".to_owned());
        name(text.block_cells(), "block_cells".to_owned());
        name(text.block_ends(), "block_ends".to_owned());
        names
    }

    /// The names of the inputs of `pass`.
    fn inputs(pass: &Pass, x: Tn) -> HashMap<Tn, &'static str> {
        let mut names = HashMap::from([(x, "the stream")]);
        names.extend(pass.inputs.iter().filter_map(|(tensor, input)| match input {
            Input::Embedding => Some((*tensor, "the embeddings")),
            Input::Ngram(_) => Some((*tensor, "the n-gram embeddings")),
            Input::Places(_) => None,
        }));
        if let Some(PlaceInputs {
            positions,
            cells,
            first_block,
            tail,
            tail_positions,
            ended_cells,
            ended_positions,
            ended_rows,
        }) = pass.places
        {
            names.extend([
                (positions, "positions"),
                (cells, "cells"),
                (first_block, "first_block"),
                (tail, "tail"),
                (tail_positions, "tail_positions"),
                (ended_cells, "ended_cells"),
                (ended_positions, "ended_positions"),
                (ended_rows, "ended_rows"),
            ]);
        }
        names
    }

    /// The plan of `r`, held to what its launches say that they read and write.
    fn held(r: &Rec) -> Planned {
        let mut planned = Planned::default();
        r.finish(None, &mut planned).unwrap();
        r.effects(&planned, &mut Effects::default()).unwrap();
        planned
    }

    /// The launches of a plan as text, in their order: each with its parameters, its output and what it reads. A source
    /// is an input or a weight by its name, or the number of the launch that made it, or the number of a scratch
    /// tensor. A view has its offset in bytes, its dims and its strides too.
    fn launches(
        r: &Rec,
        persistent: &HashMap<u64, String>,
        inputs: &HashMap<Tn, &'static str>,
        parts: &[(&str, Option<Tn>)],
    ) -> String {
        let planned = held(r);
        let mut made = HashMap::new();
        let mut scratch = Vec::new();
        let mut text = String::new();
        let dims = |d: &Desc| {
            let last = d.ne.iter().rposition(|&n| n != 1).unwrap_or(0);
            (format!("{:?} {:?}", d.ty, &d.ne[..=last]), last)
        };
        for &t in planned.order() {
            let node = r.recorded(t);
            let Op::Launch(launch) = node.op else { continue };
            let mut source = |s: Tn| {
                let mut of = |root: Tn| match (made.get(&root), r.recorded(root).op) {
                    (Some(number), _) => format!("%{number}"),
                    (_, Op::Leaf(Leaf::Input)) => inputs[&root].to_owned(),
                    (_, Op::Leaf(Leaf::Scratch)) => {
                        let seen = scratch.iter().position(|&t| t == root);
                        let number = seen.unwrap_or_else(|| {
                            scratch.push(root);
                            scratch.len() - 1
                        });
                        format!("scratch {number}")
                    }
                    _ => match persistent.get(&r.ext(root).unwrap().at.0.get()) {
                        Some(name) => name.clone(),
                        // The runtime gives nobody the tensor of these counters, so they have its name for them.
                        None if r.recorded(root).name == Name::new("exl3.counters") => "the counters".to_owned(),
                        None => panic!("a tensor without a name: {:?}", r.recorded(root)),
                    },
                };
                match (made.get(&s), r.mem(s)) {
                    (None, Mem::View { root, offs }) => {
                        let (d, last) = (r.d(s), dims(&r.d(s)).1);
                        format!("{}+{offs} {} by {:?}", of(root), dims(&d).0, &d.nb[..=last])
                    }
                    _ => of(s),
                }
            };
            let sources = node
                .src
                .iter()
                .zip(node.eff)
                .filter_map(|(s, eff)| Some((source((*s)?), eff)));
            let sources: Vec<String> = sources
                .map(|(source, eff)| match eff {
                    Eff::In => source,
                    other => format!("{source} ({other:?})"),
                })
                .collect();
            let number = made.len();
            writeln!(text, "%{number} {launch:?} {}", dims(&node.d).0).unwrap();
            for source in sources {
                writeln!(text, "    {source}").unwrap();
            }
            made.insert(t, number);
        }
        for (name, part) in parts {
            if let Some(part) = part {
                writeln!(text, "{name}: %{}", made[part]).unwrap();
            }
        }
        text
    }

    /// The plan of layer `index` over 64 tokens that begin within a block, without the layer's number.
    fn plan(graph: &Graph, text: &Bound, names: &HashMap<u64, String>, index: usize) -> String {
        let r = Rec::new();
        let mut pass = begin(graph, &r, text, chunk(30, 64)).unwrap();
        let input = r.input(F32, &[2048, 4, 64]).unwrap();
        let (x, parts) = pass.layer(index, stream_rows(&r, input).unwrap()).unwrap();
        r.out(x.tensor());
        let Parts {
            after_ngram,
            attention_input,
            attention_output,
            chosen,
            moe_input,
            moe_output,
            routing,
        } = &parts;
        let parts = [
            ("after_ngram", *after_ngram),
            ("attention_input", Some(*attention_input)),
            ("attention_output", Some(*attention_output)),
            ("the chosen cells", chosen.as_ref().map(|chosen| chosen.cells())),
            ("their mask", chosen.as_ref().map(|chosen| chosen.mask())),
            ("moe_input", Some(*moe_input)),
            ("moe_output", Some(*moe_output)),
            ("the experts", Some(routing.ids())),
        ];
        let text = launches(&r, names, &inputs(&pass, input), &parts);
        text.replace(&format!("layer {index} "), "")
    }

    /// The plan of what is around the layers, without a layer: the stream from the embeddings of 64 tokens, and the
    /// logits of the last two.
    fn plan_around(graph: &Graph, text: &Bound, names: &HashMap<u64, String>) -> String {
        let r = Rec::new();
        let mut pass = begin(graph, &r, text, chunk(30, 64)).unwrap();
        let x = pass.embedding().unwrap();
        let stream = x.tensor();
        let vectors = pass.vectors(x, 2).unwrap();
        r.out(graph.head(&r, vectors).unwrap());
        let parts = [("the stream", Some(stream)), ("the vectors", Some(vectors))];
        launches(&r, names, &inputs(&pass, Tn::default()), &parts)
    }

    #[test]
    fn the_plans_of_the_layers_are_as_frozen() {
        let (_, graph, text) = published(96);
        let names = names(&graph, &text);
        let plans: Vec<String> = (0..40).map(|index| plan(&graph, &text, &names, index)).collect();
        for (index, plan) in plans.iter().enumerate() {
            // A tensor of another layer still has that layer's number.
            assert!(
                !plan.contains("layer "),
                "layer {index} reads another layer's tensor:\n{plan}"
            );
            let same = match index {
                1 => 1,
                _ if index % 4 == 3 => 3,
                _ => 0,
            };
            assert!(*plan == plans[same], "layer {index} has another plan than layer {same}");
        }
        let found = [
            ("a Gated DeltaNet", 0),
            ("a Gated DeltaNet after the n-gram embedding", 1),
            ("a sparse attention", 3),
        ];
        let mut found = found
            .map(|(what, index)| format!("# The layer with {what}\n{}", plans[index]))
            .to_vec();
        let around = plan_around(&graph, &text, &names);
        found.push(format!("# Before the first layer and after the last one\n{around}"));
        let found = found.join("\n");
        let crate_ = Path::new(env!("CARGO_MANIFEST_DIR"));
        let frozen = fs::read_to_string(crate_.join("goldens/layers.txt")).unwrap_or_default();
        if found != frozen {
            let new = crate_.join("target/goldens-new");
            fs::create_dir_all(&new).unwrap();
            fs::write(new.join("layers.txt"), &found).unwrap();
            let mut lines = found.lines().zip(frozen.lines()).enumerate();
            let first = lines.find(|(_, (found, frozen))| found != frozen);
            panic!("another plan than goldens/layers.txt, from {first:?} on; it is in target/goldens-new/layers.txt");
        }
    }

    #[test]
    fn a_layer_that_does_not_store_its_state_is_refused() {
        let (_, graph, text) = published(64);
        let r = Rec::new();
        let pass = begin(&graph, &r, &text, chunk(0, 16)).unwrap();
        // Before a layer is recorded, nothing stores its states.
        let reason = |index| pass.stores_its_states(index).unwrap_err();
        assert_eq!(reason(0), "layer 0 does not store its state \"window\"");
        assert_eq!(reason(1), "layer 1 does not store its state \"ngram_window\"");
        assert_eq!(reason(3), "layer 3 does not store its state \"keys\"");
        // One of the two alone is not enough.
        let window = r.external(text.lanes(0).next().unwrap());
        let value = r.input(F32, &[3, 8192]).unwrap();
        pass.store(copy(&r, value, window).unwrap());
        assert_eq!(reason(0), "layer 0 does not store its state \"state\"");
        assert_eq!(reason(2), "layer 2 does not store its state \"window\"");
    }

    #[test]
    fn a_chunk_that_does_not_fit_is_refused() {
        let (_, graph, text) = published(32);
        let r = Rec::new();
        let reason = begin(&graph, &r, &text, chunk(20, 13)).err().unwrap();
        assert_eq!(reason, "a chunk up to token 33, and the states have 32 rows");
        let mut pass = begin(&graph, &r, &text, chunk(20, 12)).unwrap();
        let reason = pass.layer(0, stream(&r, 13)).err().unwrap();
        assert_eq!(reason, "a stream of 13 rows, for a chunk of 12");
    }

    #[test]
    fn a_text_with_other_blocks_is_refused() {
        let (be, graph, _) = published(32);
        // The same states but for the tokens of a block.
        let mut list = StateList::new(8);
        for spec in graph.states().specs() {
            let (ty, ne) = (spec.row.ty, spec.row.ne);
            match spec.kind {
                Kind::Lane => drop(list.lane(spec.layer, spec.name, ty, &ne)),
                Kind::Cell => drop(list.cell(spec.layer, spec.name, ty, ne[0])),
                Kind::Block => drop(list.block(spec.layer, spec.name, ty, ne[0])),
            }
        }
        assert_eq!(list.specs(), graph.states().specs());
        let text = Bound::new(&be, &list, 32).unwrap();
        let reason = begin(&graph, &Rec::new(), &text, chunk(0, 32)).err().unwrap();
        assert_eq!(reason, "the memory of a text with other states than the model has");
    }

    #[test]
    fn a_recording_has_each_layer_once() {
        let (_, graph, text) = published(64);
        let r = Rec::new();
        let mut first = begin(&graph, &r, &text, chunk(0, 16)).unwrap();
        let mut second = begin(&graph, &r, &text, chunk(16, 16)).unwrap();
        for index in [0, 1, 3] {
            let _ = first.layer(index, stream(&r, 16)).unwrap();
            for pass in [&mut first, &mut second] {
                let reason = pass.layer(index, stream(&r, 16)).err().unwrap();
                assert_eq!(reason, format!("layer {index} is in the recording already"));
            }
        }
    }

    #[test]
    fn the_vectors_are_of_tokens_of_the_chunk() {
        let (_, graph, text) = published(32);
        let r = Rec::new();
        let pass = begin(&graph, &r, &text, chunk(0, 12)).unwrap();
        let vectors = pass.vectors(stream(&r, 12), 12).unwrap();
        assert_eq!(r.d(vectors).ne, [2048, 12, 1, 1]);
        for tokens in [0, 13] {
            let reason = pass.vectors(stream(&r, 12), tokens).err().unwrap();
            assert_eq!(reason, format!("the vectors of {tokens} tokens, from a stream of 12"));
        }
    }

    #[test]
    fn a_run_gets_the_places_of_the_tokens() {
        let (_, graph, text) = published(32);
        let r = Rec::new();
        let mut pass = begin(&graph, &r, &text, chunk(6, 11)).unwrap();
        let x = r.input(F32, &[2048, 4, 11]).unwrap();
        let _ = pass.layer(3, stream_rows(&r, x).unwrap()).unwrap();
        let (rows, names) = (HostRows::given(1, Vec::new()), inputs(&pass, x));
        let feeds = pass.feeds(&rows).unwrap();
        let found: HashMap<_, _> = feeds
            .iter()
            .map(|(tensor, bytes)| {
                let values = bytes.as_chunks().0.iter().map(|&bytes| match r.d(*tensor).ty {
                    I32 => i64::from(i32::from_le_bytes(bytes)),
                    _ => f32::from_le_bytes(bytes) as i64,
                });
                (names[tensor], (r.d(*tensor).ty, values.collect::<Vec<_>>()))
            })
            .collect();
        let tail = [4, 8, 8, 8, 8, 12, 12, 12, 12, 16, 16];
        let tail: Vec<i64> = tail.into_iter().flat_map(|first| first..first + 3).collect();
        let expected = HashMap::from([
            ("positions", (F32, (6..17).collect())),
            ("cells", (I32, (6..17).collect())),
            ("first_block", (I32, vec![0; 11])),
            ("tail", (I32, tail.clone())),
            ("tail_positions", (F32, tail)),
            ("ended_cells", (I32, (4..16).collect())),
            ("ended_positions", (F32, vec![4, 8, 12])),
            ("ended_rows", (I32, vec![1, 2, 3])),
        ]);
        assert_eq!(found, expected);
    }

    #[test]
    fn a_text_needs_memory_for_a_chunk() {
        let (be, graph, _) = published(64);
        let text = graph.text(&be, 32).unwrap();
        assert_eq!((text.cells(), text.bytes()[1]), (32, 32 * 23_680));
        // The smallest chunk has 9 tokens.
        let reason = graph.text(&be, 8).err().unwrap().to_string();
        assert_eq!(reason, "the runtime: a text of 8 tokens, and the smallest chunk has 9");
    }

    #[test]
    fn a_run_needs_the_rows_of_the_pack() {
        let (_, graph, text) = published(32);
        let r = Rec::new();
        let mut pass = begin(&graph, &r, &text, chunk(0, 12)).unwrap();
        let mut x = stream(&r, 12);
        for index in 0..8 {
            (x, _) = pass.layer(index, x).unwrap();
        }
        let reason = |rows: HostRows| pass.feeds(&rows).err().unwrap();
        assert_eq!(
            reason(HostRows::given(0, Vec::new())),
            "no n-gram embeddings for layer 1"
        );
        let reason = reason(HostRows::given(1, vec![0; 4 * 2048 * 11]));
        assert_eq!(reason, "90112 bytes, for an input of 98304");
        // The embeddings, and the eight places once for the two sparse attentions.
        let rows = HostRows::given(1, vec![0; 4 * 2048 * 12]);
        assert_eq!(pass.feeds(&rows).unwrap().len(), 1 + 8);
    }

    #[test]
    fn a_whole_chunk_is_planned_in_little_memory() {
        let (be, graph, text) = published(2 * CHUNK_ROWS);
        let r = Rec::new();
        let mut pass = begin(&graph, &r, &text, chunk(CHUNK_ROWS, CHUNK_ROWS)).unwrap();
        let mut x = stream(&r, CHUNK_ROWS);
        for index in 0..40 {
            (x, _) = pass.layer(index, x).unwrap();
        }
        r.out(x.tensor());
        held(&r);
        // No layer leaves anything but the stream for the next one.
        let whole = be.measure(&r).unwrap();
        let alone = |index| {
            let r = Rec::new();
            let mut pass = begin(&graph, &r, &text, chunk(CHUNK_ROWS, CHUNK_ROWS)).unwrap();
            let (x, _) = pass.layer(index, stream(&r, CHUNK_ROWS)).unwrap();
            r.out(x.tensor());
            be.measure(&r).unwrap()
        };
        let most = [0, 1, 3].map(alone).into_iter().max().unwrap();
        println!("{} MiB for all layers, {} for one", whole >> 20, most >> 20);
        assert!(whole <= most + most / 8, "{whole} bytes, and {most} for a layer alone");
    }
}
