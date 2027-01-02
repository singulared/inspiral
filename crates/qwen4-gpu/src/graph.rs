//! The graph of the model: its weights with the states that its layers have, and the launches of its parts.
//!
//! Before the first chunk the library needs [`Graph::tune`], and a text its memory, which [`Graph::text`] gives. Then
//! each chunk is one recording: [`Graph::pass`] has the layers. Steps with the same number of tokens can share one.

use std::collections::BTreeMap;
use std::path::Path;

use inspiral_kernel_abi::ngram_embedding::row;
use inspiral_qwen4::config::Config;
use inspiral_runtime::backend::Backend;
use inspiral_runtime::blaslt::{Shape, Untuned, tune_in_model};
use inspiral_runtime::funnel::issue_on;
use inspiral_runtime::kernels::{exl3_counters, exl3_fold2};
use inspiral_runtime::ops::counters::Exl3Counters;
use inspiral_runtime::ops::exl3::exl3_linear;
use inspiral_runtime::ops::residual::stream_rows;
use inspiral_runtime::rec::{Ext, Rec, Tn};
use inspiral_runtime::tensor::Ty;

use crate::chunk::Chunk;
use crate::error::Error;
use crate::layer::Pass;
use crate::states::{Block, Bound, Cell, Lane, Position, State, StateList};
use crate::weights::{Attention, DeltaNet, Layer, Matrix, Ngram, Sparse, Weights};

/// The most rows of a step: those that the kernels of the quantized matrices take at once.
pub const STEP_ROWS: usize = 8;

/// The most tokens of a chunk that the library is tuned for.
pub const CHUNK_ROWS: usize = 2048;

/// The numbers of rows at which [`Graph::tune`] times the library's algorithms. Another number takes the algorithm of
/// the nearest one.
const TUNED_ROWS: [u64; 6] = [64, 128, 256, 512, 1024, CHUNK_ROWS as u64];

/// The states of a Gated DeltaNet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaNetStates {
    /// The last inputs of the convolution, F32 [taps − 1, channels].
    pub window: State<Lane>,
    /// The state, F32 [values of a key, values of a value, heads].
    pub state: State<Lane>,
}

/// The states of a sparse attention, all F16.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseStates {
    /// The keys.
    pub keys: State<Cell>,
    /// The values.
    pub values: State<Cell>,
    /// The indexer's key of each token.
    pub index_keys: State<Cell>,
    /// The indexer's key of each block.
    pub block_keys: State<Block>,
}

/// The states of the attention of a layer.
#[expect(clippy::large_enum_variant, reason = "a model has some tens of them")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionStates {
    /// Those of a Gated DeltaNet.
    DeltaNet(DeltaNetStates),
    /// Those of a sparse attention.
    Sparse(SparseStates),
}

/// The states of a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerStates {
    /// The last rows of the n-gram embedding before its convolution, F32 [tokens, d + 8], in the layers that have one:
    /// for each token its d values, and for each of the 4 branches the scale and the gate that it has there.
    pub ngram: Option<State<Lane>>,
    /// Those of the attention.
    pub attention: AttentionStates,
}

impl LayerStates {
    /// Adds the states of layer `index` to `list`.
    fn new(list: &mut StateList, index: usize, layer: &Layer, config: &Config) -> Self {
        Self {
            ngram: layer
                .ngram
                .as_ref()
                .map(|ngram| Self::ngram(list, index, ngram, config)),
            attention: match &layer.attention {
                Attention::DeltaNet(weights) => {
                    AttentionStates::DeltaNet(Self::delta_net(list, index, weights, config))
                }
                Attention::Sparse(weights) => AttentionStates::Sparse(Self::sparse(list, index, weights)),
            },
        }
    }

    fn ngram(list: &mut StateList, index: usize, weights: &Ngram, config: &Config) -> State<Lane> {
        // The convolution reads every `ngram_size`-th token before the token itself.
        let tokens = (weights.conv.d.ne[0] - 1) * config.ngram_size() as i64;
        list.lane(
            index,
            "ngram_window",
            Ty::F32,
            &[tokens, i64::from(row(config.hidden() as u32))],
        )
    }

    fn delta_net(list: &mut StateList, index: usize, weights: &DeltaNet, config: &Config) -> DeltaNetStates {
        let [taps, channels, ..] = weights.conv.d.ne;
        let (value, heads) = (weights.norm.d.ne[0], weights.decay.d.ne[0]);
        // The channels are those of the queries, the keys and the values.
        let key = (channels - heads * value) / 2 / config.gated_delta_net().key_heads as i64;
        DeltaNetStates {
            window: list.lane(index, "window", Ty::F32, &[taps - 1, channels]),
            state: list.lane(index, "state", Ty::F32, &[key, value, heads]),
        }
    }

    fn sparse(list: &mut StateList, index: usize, weights: &Sparse) -> SparseStates {
        let indexer = weights.indexer.k_norm.d.ne[0];
        SparseStates {
            keys: list.cell(index, "keys", Ty::F16, weights.k.svh.d.ne[0]),
            values: list.cell(index, "values", Ty::F16, weights.v.svh.d.ne[0]),
            index_keys: list.cell(index, "index_keys", Ty::F16, indexer),
            block_keys: list.block(index, "block_keys", Ty::F16, indexer),
        }
    }
}

/// The counters that the widest product of a step needs, where each token uses `used` experts.
fn counters(weights: &Weights, used: usize) -> usize {
    let of = |trellis: &Ext, rows: usize| exl3_counters(trellis.d.ne[1] as u32, rows as u32);
    let layers = weights.layers.iter();
    let matrices = layers.flat_map(|layer| layer.attention.matrices().into_iter().chain(&layer.moe.shared));
    let matrices = matrices
        .chain([&weights.head])
        .map(|matrix| of(&matrix.trellis, STEP_ROWS));
    // In a product with experts, each expert of each token counts for itself.
    let stacks = weights
        .layers
        .iter()
        .flat_map(|layer| [&layer.moe.gate, &layer.moe.up, &layer.moe.down]);
    let stacks = stacks.map(|stack| used * STEP_ROWS * of(&stack.trellis, 1));
    matrices.chain(stacks).max().unwrap_or(0)
}

/// The matrices that the library multiplies, one of each size, by their inputs and outputs: with the quantized one that
/// is decoded for it, or none for a matrix that a product reads as it is.
fn products(weights: &Weights) -> BTreeMap<[i64; 2], Option<&Matrix>> {
    let size = |e: &Ext| [e.d.ne[0], e.d.ne[1]];
    let mut products = BTreeMap::new();
    for layer in &weights.layers {
        for matrix in layer.attention.matrices().into_iter().chain(&layer.moe.shared) {
            let size = [matrix.suh.d.ne[0], matrix.svh.d.ne[0]];
            products.insert(size, Some(matrix));
        }
        let residuals = [&layer.attention_residual.mixer, &layer.moe_residual.mixer];
        let dense = residuals.into_iter().flat_map(|mixer| [&mixer.down, &mixer.up]);
        let dense = dense.chain([&layer.moe.router_f16]);
        for matrix in dense.chain(layer.ngram.as_ref().map(|ngram| &ngram.key_value)) {
            products.entry(size(matrix)).or_insert(None);
        }
    }
    products
}

/// What the kernel that decodes `matrix` takes beside its tensors: its inputs and its outputs in blocks of 16, and the
/// bits of a weight. An `Err` if the tensors are not those of one matrix.
fn blocks(matrix: &Matrix) -> Result<[u32; 3], String> {
    matrix.of(&Rec::new())?;
    let [words, outputs, inputs, _] = matrix.trellis.d.ne.map(|n| n as u32);
    Ok([inputs, outputs, words / 16])
}

/// A product of `k` inputs and `n` outputs for the tuning, with the quantized matrix that is decoded for it.
fn shape([k, n]: [i64; 2], matrix: Option<&Matrix>) -> Result<Shape<'_>, String> {
    let of = match matrix {
        Some(matrix) => Some((matrix, blocks(matrix)?)),
        None => None,
    };
    Ok(Shape {
        k: k as u64,
        n: n as u64,
        dequant: Box::new(move |weight, stream| {
            let Some((Matrix { trellis, suh, svh }, [inputs, outputs, bits])) = of else {
                return Ok(());
            };
            let at = |e: &Ext| e.at.0.get() as usize;
            let (trellis, suh, svh) = (at(trellis) as *const u16, at(suh) as *const f32, at(svh) as *const f32);
            let launch = exl3_fold2(trellis, suh, svh, weight.cast(), inputs, outputs, bits);
            // SAFETY: `blocks` holds the three tensors to one another, and they are in the memory of the weights, which
            // the borrow of the matrix keeps. The tuning gives memory for a matrix of `k` by `n`, the sizes of these
            // scales, and waits for the launch on its stream.
            unsafe { issue_on(stream, launch) }
        }),
    })
}

/// The model on the device.
pub struct Graph {
    weights: Weights,
    states: StateList,
    layers: Vec<LayerStates>,
    counters: Exl3Counters,
    hidden: usize,
    branches: usize,
    eps: f32,
    experts_a_token: usize,
    blocks_a_token: usize,
}

impl Graph {
    /// The graph of `weights`, which are those of a model with the configuration `config`.
    ///
    /// # Errors
    ///
    /// Returns an [`Error::Runtime`] if the device has no memory for the counters of the quantized products.
    pub fn new(be: &Backend, weights: Weights, config: &Config) -> Result<Self, Error> {
        let mut states = StateList::new(config.indexer().block);
        let layers = weights.layers.iter().enumerate();
        let layers = layers.map(|(index, layer)| LayerStates::new(&mut states, index, layer, config));
        Ok(Self {
            layers: layers.collect(),
            counters: Exl3Counters::new(be, counters(&weights, config.top_k()))?,
            states,
            weights,
            hidden: config.hidden(),
            branches: config.gated_residual().branches,
            eps: config.norm_eps(),
            experts_a_token: config.top_k(),
            blocks_a_token: config.indexer().budget / config.indexer().block,
        })
    }

    /// Times the library's algorithms for each size of a chunk's products, and takes the fastest of each. The choices
    /// are in the file `cache`, so the next start only reads them. Without a tuning no chunk runs. Returns a line for
    /// each size and number of rows.
    ///
    /// # Errors
    ///
    /// Returns the library's reason, or the one for a matrix whose tensors do not fit together.
    pub fn tune(&self, cache: &Path) -> Result<Vec<String>, String> {
        let shapes = products(&self.weights).into_iter();
        let shapes: Vec<Shape> = shapes
            .map(|(size, matrix)| shape(size, matrix))
            .collect::<Result<_, _>>()?;
        tune_in_model(&shapes, &TUNED_ROWS, Untuned::Nearest, cache)
    }

    /// The memory of a text of up to `cells` tokens. It also records every layer as a step and, if the memory has
    /// more tokens than a step, as a larger chunk. Both are over the last tokens of that memory, where a token has the
    /// most blocks to choose from. So a model with sizes that the kernels do not have is refused here, and not at a
    /// chunk of the text.
    ///
    /// # Errors
    ///
    /// Returns an [`Error::Model`] with the builder's reason for such a model, and an [`Error::Runtime`] if the device
    /// has no memory, or if `cells` is not a whole number of blocks.
    pub fn text(&self, be: &Backend, cells: usize) -> Result<Bound, Error> {
        let text = Bound::new(be, &self.states, cells)?;
        for tokens in [STEP_ROWS, STEP_ROWS + 1].map(|tokens| tokens.min(cells)) {
            let (r, chunk) = (Rec::new(), Chunk::new(Position(cells - tokens), tokens)?);
            // SAFETY: this recording ends here, and no plan is made of it.
            let mut pass = unsafe { self.pass(&r, &text, chunk)? };
            let x = r.input(Ty::F32, &[self.hidden as i64, self.branches as i64, chunk.rows()])?;
            let mut x = stream_rows(&r, x).map_err(Error::Model)?;
            for index in 0..self.layers.len() {
                let refused = |reason| Error::Model(format!("layer {index}: {reason}"));
                (x, _) = pass.layer(index, x).map_err(refused)?;
            }
        }
        Ok(text)
    }

    /// The layers over the tokens of `chunk`, in the recording `r`. `text` has the states of the tokens before them. A
    /// recording takes one pass: two of them would read and write the same states in no certain order.
    ///
    /// # Errors
    ///
    /// Returns the reason if `text` was made for another list of states than [`Graph::states`], or if it has no rows for
    /// all tokens up to the end of the chunk.
    ///
    /// # Safety
    ///
    /// Each run of a plan of `r` feeds the inputs that the parts of the pass make, and feeds them with what
    /// [`Inputs::feeds`] of this pass gives for that run. Some of them are rows in the memory of the states. The
    /// kernels read and write there without a check.
    ///
    /// Nothing else decides where the kernels read, so no launch that the caller adds to `r` writes to those inputs, or
    /// to the cells and the mask of [`Parts::chosen`]. And nobody writes to [`Bound::block_cells`] or
    /// [`Bound::block_ends`].
    ///
    /// [`Inputs::feeds`]: crate::layer::Inputs::feeds
    /// [`Parts::chosen`]: crate::layer::Parts::chosen
    pub unsafe fn pass<'a>(&'a self, r: &'a Rec, text: &'a Bound, chunk: Chunk) -> Result<Pass<'a>, String> {
        Pass::new(self, r, text, chunk)
    }

    /// The size of the vector of a token in a branch.
    pub fn hidden(&self) -> usize {
        self.hidden
    }

    /// The epsilon of the model's norms.
    pub(crate) fn eps(&self) -> f32 {
        self.eps
    }

    /// The number of experts that each token takes.
    pub(crate) fn experts_a_token(&self) -> usize {
        self.experts_a_token
    }

    /// The most blocks that the indexer chooses for a token.
    pub(crate) fn blocks_a_token(&self) -> usize {
        self.blocks_a_token
    }

    /// The weights.
    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    /// What a text leaves on the device for its next token.
    pub fn states(&self) -> &StateList {
        &self.states
    }

    /// The states of each layer, in the order of the layers.
    pub fn layers(&self) -> &[LayerStates] {
        &self.layers
    }

    /// Records the output head: the logits F32 [vocabulary, rows] of 1 to [`STEP_ROWS`] vectors `x`, F32 [hidden,
    /// rows].
    ///
    /// # Errors
    ///
    /// Returns the runtime's reason if `x` is not such a tensor of `r`.
    pub fn head(&self, r: &Rec, x: Tn) -> Result<Tn, String> {
        self.few(r, &self.weights.head, x)
    }

    /// The product of 1 to [`STEP_ROWS`] rows `x` with a quantized matrix as it is.
    pub(crate) fn few(&self, r: &Rec, matrix: &Matrix, x: Tn) -> Result<Tn, String> {
        let matrix = matrix.of(r)?;
        // SAFETY: the builder asks for counters of zero, which `Exl3Counters` makes and which every launch leaves. It
        // refuses an `x` of another form, a matrix of other bits and too few counters, and `Exl3Matrix` holds the
        // tensors of the matrix to one another.
        unsafe { exl3_linear(r, x, matrix, &self.counters) }
    }

    /// The counters of the products of quantized matrices.
    pub(crate) fn counters(&self) -> &Exl3Counters {
        &self.counters
    }
}

#[cfg(test)]
mod tests {
    use inspiral_runtime::backend::{Backend, ExecOpts};
    use inspiral_runtime::rec::{Desc, Rec};
    use inspiral_runtime::tensor::Ty::{self, F16, F32};

    use super::{AttentionStates, Graph, STEP_ROWS, blocks, counters, products};
    use crate::states::{Bound, Kind};
    use crate::weights::published::{config, list, weights, weights_of};

    /// A backend without a device, and the graph of the published pack.
    fn published() -> (Backend, Graph) {
        let be = Backend::new(false, ExecOpts::default()).unwrap();
        let graph = Graph::new(&be, weights(), &config(|_| ())).unwrap();
        (be, graph)
    }

    #[test]
    fn a_layer_has_the_states_of_its_parts() {
        let (be, graph) = published();
        let list = graph.states();
        assert_eq!(list.tokens_per_block(), 4);
        let mut expected = Vec::new();
        for layer in 0..40 {
            let mut add = |name, kind, ty: Ty, ne: &[i64]| expected.push((layer, name, kind, Desc::new(ty, ne)));
            if layer == 1 {
                add("ngram_window", Kind::Lane, F32, &[9, 2056]);
            }
            if layer % 4 == 3 {
                add("keys", Kind::Cell, F16, &[512]);
                add("values", Kind::Cell, F16, &[512]);
                add("index_keys", Kind::Cell, F16, &[128]);
                add("block_keys", Kind::Block, F16, &[128]);
            } else {
                add("window", Kind::Lane, F32, &[3, 8192]);
                add("state", Kind::Lane, F32, &[128, 128, 32]);
            }
        }
        let specs = list.specs().iter();
        let found: Vec<_> = specs.map(|spec| (spec.layer, spec.name, spec.kind, spec.row)).collect();
        assert_eq!(found, expected);
        // The running values of a text take 63 MiB, and each token 23.125 KiB more.
        let lanes = 30 * (3 * 8192 + 128 * 128 * 32) * 4 + 9 * 2056 * 4;
        let bound = Bound::new(&be, list, 128).unwrap();
        let tables = 2 * 128 * 4;
        assert_eq!(
            bound.bytes(),
            [usize::next_multiple_of(lanes, 128), 128 * 23_680, tables]
        );
        for (index, layer) in graph.layers().iter().enumerate() {
            assert_eq!(layer.ngram.is_some(), index == 1);
            assert_eq!(matches!(layer.attention, AttentionStates::Sparse(_)), index % 4 == 3);
        }
    }

    #[test]
    fn the_library_is_tuned_for_each_size_of_a_product() {
        let weights = weights();
        let found: Vec<_> = products(&weights).into_iter().collect();
        let sizes: Vec<_> = found.iter().map(|(size, matrix)| (*size, matrix.is_some())).collect();
        let expected = [
            ([256, 8192], false),   // the gated residual, up
            ([512, 2048], true),    // the shared expert, down
            ([2048, 257], false),   // the router
            ([2048, 512], true),    // the keys, the values and the shared expert, up
            ([2048, 640], true),    // the indexer
            ([2048, 4096], true),   // the gate of a Gated DeltaNet
            ([2048, 8192], true),   // the queries, keys and values of a Gated DeltaNet
            ([2048, 10240], false), // the n-gram embedding
            ([4096, 2048], true),   // the output of an attention
            ([8192, 256], false),   // the gated residual, down
        ];
        assert_eq!(sizes, expected);
        for ([inputs, outputs], matrix) in found {
            let Some(matrix) = matrix else { continue };
            let of = [inputs / 16, outputs / 16].map(|n| n as u32);
            assert_eq!(blocks(matrix).unwrap(), [of[0], of[1], 8]);
        }
    }

    #[test]
    fn a_matrix_of_other_scales_is_not_decoded() {
        let mut weights = weights();
        let [gate, _, down] = &mut weights.layers[0].moe.shared;
        std::mem::swap(&mut gate.svh, &mut down.svh);
        assert!(blocks(gate).is_err() && blocks(down).is_err());
    }

    #[test]
    fn a_model_without_a_kernel_is_refused_with_the_text() {
        // The kernel chooses up to 512 blocks. A short text has no more, and a longer one has them at its end only.
        let be = Backend::new(false, ExecOpts::default()).unwrap();
        let wide = config(|config| config["text_config"]["indexer_budget"] = 4096.into());
        let graph = Graph::new(&be, weights(), &wide).unwrap();
        graph.text(&be, 2048).unwrap();
        let reason = graph.text(&be, 2052).err().unwrap().to_string();
        assert!(
            reason.starts_with("the model: layer 3: ") && reason.contains("513"),
            "{reason}"
        );
    }

    #[test]
    fn there_are_counters_for_the_widest_product() {
        // One for each 512 outputs, twice for more than 4 rows: the head.
        assert_eq!(counters(&weights(), 8), 2 * 248_320_usize.div_ceil(512));
        // Without so wide a head, 64 experts of 2,048 outputs, or the queries, keys and values of a layer.
        let mut list = list();
        let mut outputs = |name: &str, tiles: usize| {
            list.get_mut(&format!("{name}.trellis")).unwrap().1[1] = tiles;
            list.get_mut(&format!("{name}.svh")).unwrap().1[0] = 16 * tiles;
        };
        outputs("lm_head", 32);
        outputs("model.language_model.layers.38.linear_attn.in_proj_qkv", 1024);
        let weights = weights_of(&list);
        assert_eq!(counters(&weights, 8), 8 * 8 * 4);
        assert_eq!(counters(&weights, 1), 2 * 32);
    }

    #[test]
    fn a_step_has_the_logits_of_each_row() {
        let (be, graph) = published();
        for rows in [1, STEP_ROWS as i64] {
            let r = Rec::new();
            let logits = graph.head(&r, r.input(F32, &[2048, rows]).unwrap()).unwrap();
            assert_eq!(r.d(logits), Desc::new(F32, &[248_320, rows]));
            r.out(logits);
            be.plan_with(r).unwrap();
        }
        for ne in [[2048, 9], [1024, 1], [2048, 0]] {
            let r = Rec::new();
            let x = r.input(F32, &ne);
            assert!(x.and_then(|x| graph.head(&r, x)).is_err(), "{ne:?}");
        }
    }
}
