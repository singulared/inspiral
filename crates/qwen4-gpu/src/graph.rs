//! The graph of the model: its weights with the states that its layers have, and the launches of its parts.

use inspiral_kernel_abi::ngram_embedding::row;
use inspiral_qwen4::config::Config;
use inspiral_runtime::backend::Backend;
use inspiral_runtime::kernels::exl3_counters;
use inspiral_runtime::ops::counters::Exl3Counters;
use inspiral_runtime::ops::exl3::exl3_linear;
use inspiral_runtime::rec::{Ext, Rec, Tn};
use inspiral_runtime::tensor::Ty;

use crate::error::Error;
use crate::states::{Block, Cell, Lane, State, StateList};
use crate::weights::{Attention, DeltaNet, Layer, Ngram, Sparse, Weights};

/// The most rows of a step: those that the kernels of the quantized matrices take at once.
pub const STEP_ROWS: usize = 8;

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

/// The model on the device.
pub struct Graph {
    weights: Weights,
    states: StateList,
    layers: Vec<LayerStates>,
    counters: Exl3Counters,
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
        })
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
        let head = self.weights.head.of(r)?;
        // SAFETY: the builder asks for counters of zero, which `Exl3Counters` makes and which every launch leaves. It
        // refuses an `x` of another form, a matrix of other bits and too few counters, and `Exl3Matrix` holds the
        // tensors of the matrix to one another.
        unsafe { exl3_linear(r, x, head, &self.counters) }
    }
}

#[cfg(test)]
mod tests {
    use inspiral_runtime::backend::{Backend, ExecOpts};
    use inspiral_runtime::rec::{Desc, Rec};
    use inspiral_runtime::tensor::Ty::{self, F16, F32};

    use super::{AttentionStates, Graph, STEP_ROWS, counters};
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
        assert_eq!(bound.bytes(), [usize::next_multiple_of(lanes, 128), 128 * 23_680]);
        for (index, layer) in graph.layers().iter().enumerate() {
            assert_eq!(layer.ngram.is_some(), index == 1);
            assert_eq!(matches!(layer.attention, AttentionStates::Sparse(_)), index % 4 == 3);
        }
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
