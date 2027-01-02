//! The whole model over a text: from the ids of its tokens to the logits of the next one.
//!
//! ```no_run
//! # use std::path::Path;
//! # use inspiral_qwen4::checkpoint::CheckpointSource;
//! # use inspiral_qwen4_gpu::Error;
//! # use inspiral_qwen4_gpu::model::Model;
//! # use inspiral_runtime::backend::{Backend, ExecOpts};
//! # fn write(prompt: &[i64], choose: impl Fn(&[f32]) -> Option<i64>) -> Result<(), Error> {
//! let source = CheckpointSource::open("the directory of the pack")?;
//! let be = Backend::new(true, ExecOpts::default())?;
//! let model = Model::load(be, &source, Path::new("a file for the choices of the tuning"))?;
//! let mut text = model.text(32_768)?;
//! let mut logits = model.prefill(&mut text, prompt)?;
//! while let Some(token) = choose(&logits) {
//!     model.step(&mut text, token, &mut logits)?;
//! }
//! # Ok(())
//! # }
//! ```

use std::path::Path;
use std::rc::Rc;

use inspiral_loader::LoaderError;
use inspiral_qwen4::checkpoint::{CheckpointRows, CheckpointSource};
use inspiral_qwen4::rows::Rows;
use inspiral_runtime::backend::Backend;
use inspiral_runtime::plan::{Plan, Scratch};
use inspiral_runtime::rec::Rec;
use inspiral_runtime::tensor::Ty;

use crate::chunk::{Chunk, Tables, bytes};
use crate::error::Error;
use crate::graph::{CHUNK_ROWS, Graph, STEP_ROWS};
use crate::layer::{Inputs, Pass};
use crate::states::{Bound, Position};
use crate::weights::WeightPlan;

/// The model on the device, with the tables that the CPU reads for it.
pub struct Model<T = CheckpointRows> {
    be: Backend,
    graph: Graph,
    tables: Tables<T>,
    /// Which model it is. Its texts have it too.
    id: Rc<()>,
}

/// The plan that gives the logits after one more token, wherever that is in the text.
struct One {
    plan: Plan,
    inputs: Inputs,
}

/// A text on the device: its tokens so far, and what they leave for the next one.
pub struct Text {
    states: Bound,
    one: One,
    /// The memory of a chunk while it runs, enough for each. That of `one` is in it too.
    scratch: Scratch,
    tokens: Vec<i64>,
    /// Whether the states are those after `tokens`. A chunk that fails may have written some of them.
    whole: bool,
    /// The model that made it.
    of: Rc<()>,
}

impl Text {
    /// The tokens so far.
    pub fn tokens(&self) -> &[i64] {
        &self.tokens
    }

    /// The most tokens of the text.
    pub fn cells(&self) -> usize {
        self.states.cells()
    }

    /// The bytes of its memory: of the states, and of a chunk while it runs.
    pub fn bytes(&self) -> [usize; 2] {
        [self.states.bytes().iter().sum(), self.scratch.bytes()]
    }

    /// Makes it an empty text again, also after an error of the runtime.
    ///
    /// # Errors
    ///
    /// Returns the runtime's reason if the device refuses the writes. The text then takes no token.
    pub fn clear(&mut self) -> Result<(), Error> {
        self.whole = false;
        self.tokens.clear();
        self.states.clear()?;
        self.whole = true;
        Ok(())
    }

    /// The plan that it has already for `chunk`: for one token whose logits are wanted.
    fn kept(&self, chunk: Chunk, wanted: Wanted) -> Option<&One> {
        (chunk.tokens() == 1 && wanted == Wanted::Logits).then_some(&self.one)
    }

    /// An `Err` unless `tokens`, of a vocabulary of `vocabulary`, can go on with the text as chunks of the model `of`.
    fn takes(&self, tokens: &[i64], vocabulary: usize, of: &Rc<()>) -> Result<(), Error> {
        let (before, more, cells) = (self.tokens.len(), tokens.len(), self.cells());
        let known = |token: i64| usize::try_from(token).is_ok_and(|token| token < vocabulary);
        let reason = if !Rc::ptr_eq(&self.of, of) {
            "another model made it".to_owned()
        } else if !self.whole {
            "an error stopped a chunk of it, so it has to be cleared".to_owned()
        } else if more == 0 {
            "no token to go on with".to_owned()
        } else if more > cells - before {
            format!("{more} tokens more after {before}, and it has memory for {cells}")
        } else if let Some(token) = tokens.iter().find(|&&token| !known(token)) {
            format!("the token {token}, and the vocabulary has {vocabulary}")
        } else {
            return Ok(());
        };
        Err(Error::Text(reason))
    }
}

/// What a chunk gives back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Wanted {
    /// Nothing: it only leaves its states for the next one.
    States,
    /// The logits of its last token.
    Logits,
    /// What the output head reads, for each token.
    Vectors,
}

impl Wanted {
    /// What `chunk` gives in a prefill up to the token before `end`: only the last chunk has an output.
    fn in_prefill(chunk: Chunk, end: Position) -> Self {
        if chunk.end() == end { Self::Logits } else { Self::States }
    }
}

impl Model {
    /// Puts the pack that `source` opened on the device of `be`, and tunes the library for its products. The choices of
    /// the tuning are in the file `cache`, as [`Graph::tune`] has them.
    ///
    /// # Errors
    ///
    /// Returns the error of a read, of a pack that the kernels do not take, or of the runtime.
    pub fn load(be: Backend, source: &CheckpointSource, cache: &Path) -> Result<Self, Error> {
        let weights = WeightPlan::new(source)?.load(&be)?;
        let graph = Graph::new(&be, weights, source.config())?;
        graph.tune(cache)?;
        let tables = Tables::new(source)?;
        let id = Rc::new(());
        Ok(Self { be, graph, tables, id })
    }
}

impl<T: Rows<Error = LoaderError>> Model<T> {
    /// An empty text of up to `cells` tokens, with all the memory that its chunks need.
    ///
    /// # Errors
    ///
    /// Returns an error if the device has no memory, if the kernels do not have a size of the model, or if `cells` is
    /// not a whole number of blocks.
    pub fn text(&self, cells: usize) -> Result<Text, Error> {
        let states = self.graph.text(&self.be, cells)?;
        let mut most: Option<(usize, Rec)> = None;
        // The most tokens at the end of the memory, where there are the most blocks to choose from. A step needs less
        // in each memory that was tried, but nothing says that it has to.
        for tokens in [CHUNK_ROWS, STEP_ROWS].map(|tokens| tokens.min(cells)) {
            let chunk = Chunk::new(Position(cells - tokens), tokens)?;
            for wanted in [Wanted::States, Wanted::Logits, Wanted::Vectors] {
                let r = Rec::new();
                // SAFETY: the recording is only measured, and no run has its plan.
                unsafe { self.record(&r, &states, chunk, wanted)? };
                let need = self.be.measure(&r)?;
                if most.as_ref().is_none_or(|(most, _)| need > *most) {
                    most = Some((need, r));
                }
            }
        }
        let (_, r) = most.expect("six recordings");
        let scratch = self.be.reserve(&r)?;

        let r = Rec::new();
        // SAFETY: `run` alone runs the plan, each time with the feeds of these inputs for that run.
        let inputs = unsafe { self.record(&r, &states, Chunk::new(Position(0), 1)?, Wanted::Logits)? }.into_inputs();
        let mut plan = self.be.plan_with(r)?;
        self.be.place_in(&scratch, &mut [&mut plan])?;
        Ok(Text {
            states,
            one: One { plan, inputs },
            scratch,
            tokens: Vec::new(),
            whole: true,
            of: Rc::clone(&self.id),
        })
    }

    /// Adds `tokens` to `text` and gives the logits of the last one: a number for each token of the vocabulary that can
    /// be the next.
    ///
    /// # Errors
    ///
    /// Returns an [`Error::Text`] if the tokens cannot go on with the text, or if another model made it. The text is
    /// then as it was. Any other error can stop a chunk halfway. The text then takes no more tokens until
    /// [`Text::clear`].
    pub fn prefill(&self, text: &mut Text, tokens: &[i64]) -> Result<Vec<f32>, Error> {
        let mut logits = Vec::new();
        self.advance_to(text, tokens, &mut logits)?;
        Ok(logits)
    }

    /// Adds one token to `text` and leaves its logits in `logits`, in place of what is there. It is a
    /// [`Model::prefill`] of that token, without new memory for the logits.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Model::prefill`].
    pub fn step(&self, text: &mut Text, token: i64, logits: &mut Vec<f32>) -> Result<(), Error> {
        self.advance_to(text, &[token], logits)
    }

    /// Adds `tokens` to `text`, as [`Model::prefill`] does, but gives what the output head reads, [`Graph::hidden`]
    /// numbers for each of `tokens`. Of these [`Model::logits`] makes the logits.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Model::prefill`].
    pub fn vectors(&self, text: &mut Text, tokens: &[i64]) -> Result<Vec<f32>, Error> {
        let hidden = self.graph.hidden();
        let mut vectors = vec![0.0; hidden * tokens.len()];
        let mut rest = &mut vectors[..];
        self.advance(text, tokens, |this, text, chunk, _| {
            let (out, after) = std::mem::take(&mut rest).split_at_mut(hidden * chunk.tokens());
            rest = after;
            this.run(text, chunk, Wanted::Vectors, out)
        })?;
        Ok(vectors)
    }

    /// The logits of 1 to [`STEP_ROWS`] tokens, from what [`Model::vectors`] gives for them.
    ///
    /// # Errors
    ///
    /// Returns the runtime's reason, also for another number of values.
    pub fn logits(&self, vectors: &[f32]) -> Result<Vec<f32>, Error> {
        let hidden = self.graph.hidden();
        if !vectors.len().is_multiple_of(hidden) {
            return Err(Error::Runtime(format!(
                "{} values, in vectors of {hidden}",
                vectors.len()
            )));
        }
        let r = Rec::new();
        let x = r.input(Ty::F32, &[hidden as i64, (vectors.len() / hidden) as i64])?;
        r.out(self.graph.head(&r, x)?);
        let (mut logits, _) = self.be.compute_full_with(&r, &[(x, &bytes(vectors))])?;
        Ok(logits.remove(0))
    }

    /// The graph, whose layers a check can also record alone.
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// The tables that stay in the pack.
    pub fn tables(&self) -> &Tables<T> {
        &self.tables
    }

    /// The backend of the model's memory, on which all its plans run.
    pub fn backend(&self) -> &Backend {
        &self.be
    }

    /// Adds `tokens` to `text` and leaves the logits of the last one in `logits`.
    fn advance_to(&self, text: &mut Text, tokens: &[i64], logits: &mut Vec<f32>) -> Result<(), Error> {
        logits.resize(self.graph.weights().head.svh.d.ne[0] as usize, 0.0);
        self.advance(text, tokens, |this, text, chunk, end| {
            this.run(text, chunk, Wanted::in_prefill(chunk, end), logits)
        })
    }

    /// Adds `tokens` to `text` and gives each of their chunks to `run`, with the end of the last one.
    fn advance(
        &self,
        text: &mut Text,
        tokens: &[i64],
        mut run: impl FnMut(&Self, &Text, Chunk, Position) -> Result<(), Error>,
    ) -> Result<(), Error> {
        text.takes(tokens, self.tables.vocabulary(), &self.id)?;
        let from = Position(text.tokens.len());
        let chunks = Chunk::cut(from, tokens.len())?;
        text.whole = false;
        text.tokens.extend(tokens);
        let end = Position(text.tokens.len());
        for chunk in chunks {
            run(self, text, chunk, end)?;
        }
        text.whole = true;
        Ok(())
    }

    /// Runs the model over `chunk`, whose tokens `text` has already, with the states of the tokens before it. What is
    /// wanted goes to `out`, which stays as it is where that is nothing.
    fn run(&self, text: &Text, chunk: Chunk, wanted: Wanted, out: &mut [f32]) -> Result<(), Error> {
        let rows = self.tables.rows(&text.tokens, &text.states, chunk)?;
        if let Some(One { plan, inputs }) = text.kept(chunk, wanted) {
            return Ok(self.be.run_into(plan, &inputs.feeds(&rows)?, &mut [out])?);
        }
        let r = Rec::new();
        // SAFETY: the one run of this recording is the one below, with the feeds of this pass.
        let inputs = unsafe { self.record(&r, &text.states, chunk, wanted)? }.into_inputs();
        let feeds = inputs.feeds(&rows)?;
        let mut outs: Vec<&mut [f32]> = match wanted {
            Wanted::States => Vec::new(),
            Wanted::Logits | Wanted::Vectors => vec![out],
        };
        let run = self.be.compute_in_into(&text.scratch, &r, &feeds, &mut outs)?;
        run.map_err(|short| Error::Runtime(short.to_string()))
    }

    /// Records the whole model over `chunk`, with the output `wanted`.
    ///
    /// # Safety
    ///
    /// The condition of [`Graph::pass`], with the pass that this gives.
    unsafe fn record<'a>(
        &'a self,
        r: &'a Rec,
        states: &'a Bound,
        chunk: Chunk,
        wanted: Wanted,
    ) -> Result<Pass<'a>, String> {
        // SAFETY: the caller's condition.
        let mut pass = unsafe { self.graph.pass(r, states, chunk)? };
        let mut x = pass.embedding()?;
        for index in 0..self.graph.layers().len() {
            (x, _) = pass
                .layer(index, x)
                .map_err(|reason| format!("layer {index}: {reason}"))?;
        }
        match wanted {
            Wanted::States => {}
            Wanted::Logits => r.out(self.graph.head(r, pass.vectors(x, 1)?)?),
            Wanted::Vectors => r.out(pass.vectors(x, chunk.tokens())?),
        }
        Ok(pass)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::rc::Rc;

    use inspiral_loader::LoaderError;
    use inspiral_qwen4::ngram_embedding::{NgramHash, NgramHashWeights};
    use inspiral_qwen4::rows::Rows;
    use inspiral_runtime::backend::{Backend, ExecOpts};
    use inspiral_runtime::lk::Eff;
    use inspiral_runtime::mem::{d2h, fill};
    use inspiral_runtime::rec::{Effects, Mem, Planned, Rec, Tn};
    use ndarray::{Array1, Array2};

    use super::{Model, Text, Wanted};
    use crate::chunk::{Chunk, Tables};
    use crate::error::Error;
    use crate::graph::Graph;
    use crate::states::Position;
    use crate::weights::published::{config, weights};

    const VOCABULARY: usize = 248_320;
    const KINDS: [Wanted; 3] = [Wanted::States, Wanted::Logits, Wanted::Vectors];

    /// A table without memory: the values of a row are its number.
    struct Numbers {
        rows: usize,
        width: usize,
    }

    impl Rows for Numbers {
        type Error = LoaderError;

        fn size(&self) -> (usize, usize) {
            (self.rows, self.width)
        }

        fn gather(&self, indices: &[usize]) -> Result<Array2<f32>, LoaderError> {
            Ok(Array2::from_shape_fn((indices.len(), self.width), |(row, _)| {
                indices[row] as f32
            }))
        }
    }

    /// The published model with the weights nowhere, on a backend without a device. It plans, but cannot run.
    fn published() -> Model<Numbers> {
        let be = Backend::new(false, ExecOpts::default()).unwrap();
        let graph = Graph::new(&be, weights(), &config(|_| ())).unwrap();
        // 16 heads of 128 numbers, with 10 rows each.
        let hash = NgramHashWeights {
            multipliers: Array1::from_vec(vec![3, 1_000_003, 77_777]),
            sizes: Array1::from_elem(16, 10),
            offsets: (0..16).map(|head| 10 * head).collect(),
            table: Numbers { rows: 160, width: 128 },
        };
        let embedding = Numbers {
            rows: VOCABULARY,
            width: 2048,
        };
        let tables = Tables::given(embedding, vec![(1, NgramHash::new(hash, 0).unwrap())]);
        let id = Rc::new(());
        Model { be, graph, tables, id }
    }

    fn reason<T>(result: Result<T, Error>) -> String {
        match result {
            Ok(_) => panic!("not refused"),
            Err(error) => error.to_string(),
        }
    }

    fn chunk(from: usize, tokens: usize) -> Chunk {
        Chunk::new(Position(from), tokens).unwrap()
    }

    /// The number of launches in the plan of `chunk`, each held to what it says that it reads and writes, and the
    /// states that none of them writes.
    fn plan(model: &Model<Numbers>, text: &Text, chunk: Chunk, wanted: Wanted) -> (usize, Vec<String>) {
        let r = Rec::new();
        // SAFETY: there is no device, so no plan runs.
        let pass = unsafe { model.record(&r, &text.states, chunk, wanted).unwrap() };
        let rows = model.tables.rows(&vec![7; chunk.end().0], &text.states, chunk);
        pass.into_inputs().feeds(&rows.unwrap()).unwrap();
        let mut planned = Planned::default();
        r.finish(None, &mut planned).unwrap();
        r.effects(&planned, &mut Effects::default()).unwrap();
        let mut written = Vec::new();
        for &t in planned.order() {
            let node = r.recorded(t);
            let sources = node.src.iter().zip(node.eff);
            let sources = sources.filter(|(_, eff)| matches!(eff, Eff::Out | Eff::OutPart | Eff::InOut));
            written.extend(sources.filter_map(|(source, _)| source.map(|source| root(&r, source))));
        }
        let mut missing = Vec::new();
        for index in 0..40 {
            let states = text.states.of_layer(index);
            let states = states.filter(|state| !written.contains(&r.external(state)));
            missing.extend(states.map(|state| format!("{} of layer {index}", state.name)));
        }
        (planned.order().len(), missing)
    }

    #[test]
    fn every_chunk_leaves_all_states() {
        let model = published();
        let text = model.text(128).unwrap();
        for chunk in [chunk(0, 1), chunk(5, 1), chunk(61, 8), chunk(0, 9), chunk(30, 64)] {
            let launches = KINDS.map(|wanted| {
                let (launches, missing) = plan(&model, &text, chunk, wanted);
                assert!(missing.is_empty(), "{wanted:?} of {chunk:?} does not write {missing:?}");
                launches
            });
            // Without an output the last layer has less to do.
            assert!(launches[0] < launches[1], "{launches:?}");
        }
    }

    /// What `t` is a view of, or itself.
    fn root(r: &Rec, t: Tn) -> Tn {
        match r.mem(t) {
            Mem::View { root, .. } => root,
            _ => t,
        }
    }

    /// The launches that `from` needs, itself too.
    fn needed(r: &Rec, from: Tn) -> HashSet<Tn> {
        let (mut found, mut next) = (HashSet::new(), vec![from]);
        while let Some(t) = next.pop() {
            let t = root(r, t);
            if found.insert(t) {
                next.extend(r.recorded(t).src.iter().flatten());
            }
        }
        found
    }

    #[test]
    fn each_layer_reads_what_the_layer_before_it_made() {
        let model = published();
        let text = model.text(64).unwrap();
        // Without an output nothing needs the experts of the last layer.
        let passes = [64, 8, 1].map(|tokens| [(tokens, Wanted::Logits), (tokens, Wanted::Vectors)]);
        for (tokens, wanted) in passes.into_iter().flatten() {
            let r = Rec::new();
            // SAFETY: there is no device, so no plan runs.
            unsafe { model.record(&r, &text.states, chunk(0, tokens), wanted).unwrap() };
            let mut planned = Planned::default();
            r.finish(None, &mut planned).unwrap();
            // The product with a layer's router needs all that the layer reads from the stream before its experts.
            let routers = model.graph.weights().layers.iter().map(|layer| {
                let router = match tokens {
                    64 => &layer.moe.router_f16,
                    _ => &layer.moe.router,
                };
                let router = r.external(router);
                let reads = |&t: &Tn| {
                    let mut sources = r.recorded(t).src.into_iter().flatten();
                    sources.any(|source| root(&r, source) == router)
                };
                let found: Vec<Tn> = planned.order().iter().copied().filter(reads).collect();
                assert_eq!(found.len(), 1);
                found[0]
            });
            let routers: Vec<Tn> = routers.collect();
            for (index, pair) in routers.windows(2).enumerate() {
                let after = needed(&r, pair[1]).contains(&pair[0]);
                assert!(after, "{wanted:?}: layer {} does not need layer {index}", index + 1);
            }
            let outs = r.outs();
            assert_eq!(outs.len(), 1);
            assert!(needed(&r, outs[0]).contains(&routers[39]), "{wanted:?}");
        }
    }

    #[test]
    fn the_chunks_of_a_call_go_on_where_the_text_ends() {
        let model = published();
        let mut text = model.text(4096).unwrap();
        let mut advance = |tokens: usize| {
            let mut chunks = Vec::new();
            let run = |_: &Model<Numbers>, text: &Text, chunk: Chunk, end| {
                // The CPU's part of a chunk needs its tokens, and a text with an error in its chunks is not whole.
                assert!(text.tokens().len() >= chunk.end().0 && !text.whole);
                chunks.push((chunk.from().0, chunk.tokens(), Wanted::in_prefill(chunk, end)));
                Ok(())
            };
            model.advance(&mut text, &vec![1; tokens], run).unwrap();
            assert!(text.whole);
            (chunks, text.tokens().len())
        };
        let first = vec![(0, 2048, Wanted::States), (2048, 1, Wanted::Logits)];
        assert_eq!(advance(2049), (first, 2049));
        assert_eq!(advance(1), (vec![(2049, 1, Wanted::Logits)], 2050));
        let steps = vec![(2050, 8, Wanted::States), (2058, 2, Wanted::Logits)];
        assert_eq!(advance(10), (steps, 2060));
        assert_eq!(advance(2036), (vec![(2060, 2036, Wanted::Logits)], 4096));
    }

    #[test]
    fn an_empty_text_has_nothing_of_the_last_one() {
        let model = published();
        let mut text = model.text(32).unwrap();
        model.advance(&mut text, &[1; 9], |_, _, _, _| Ok(())).unwrap();
        // What the running values are after a chunk.
        for tensor in (0..40).flat_map(|index| text.states.lanes(index)) {
            fill(tensor, 0, tensor.d.nbytes(), 1).unwrap();
        }
        text.clear().unwrap();
        for tensor in (0..40).flat_map(|index| text.states.lanes(index)) {
            let mut bytes = vec![1; tensor.d.nbytes()];
            d2h(tensor, 0, &mut bytes).unwrap();
            assert!(bytes.iter().all(|&byte| byte == 0), "{}", tensor.name);
        }
        assert!(text.whole && text.tokens().is_empty());
    }

    #[test]
    fn a_text_of_another_model_stays_as_it_was() {
        let (model, other) = (published(), published());
        let mut text = other.text(32).unwrap();
        other.advance(&mut text, &[1; 9], |_, _, _, _| Ok(())).unwrap();
        assert_eq!(
            reason(model.prefill(&mut text, &[1; 9])),
            "the text: another model made it"
        );
        assert!(text.whole && text.tokens().len() == 9);
    }

    #[test]
    fn a_text_has_the_memory_for_each_chunk() {
        let steps = || (1..=8).map(|tokens| (0, tokens));
        let long = [
            (0, 9),
            (0, 2048),
            (2048, 2048),
            (2049, 2047),
            (4087, 9),
            (3000, 1025),
            (2000, 1500),
        ];
        let passes = [
            (4096, steps().chain(long).collect::<Vec<_>>()),
            (12, steps().chain([(0, 9), (0, 12), (4, 8)]).collect()),
        ];
        let model = published();
        for (cells, passes) in passes {
            let text = model.text(cells).unwrap();
            let [states, scratch] = text.bytes();
            println!("{} MiB of states, {} for a chunk", states >> 20, scratch >> 20);
            for ((from, tokens), wanted) in passes.into_iter().flat_map(|pass| KINDS.map(|wanted| (pass, wanted))) {
                let r = Rec::new();
                // SAFETY: as above.
                unsafe { model.record(&r, &text.states, chunk(from, tokens), wanted).unwrap() };
                let need = model.be.measure(&r).unwrap();
                assert!(
                    need <= scratch,
                    "{need} bytes for {tokens} tokens from {from}, and {scratch}"
                );
            }
        }
    }

    #[test]
    fn tokens_that_do_not_go_on_with_a_text_are_refused() {
        let model = published();
        let mut text = model.text(32).unwrap();
        for (tokens, expected) in [
            (vec![], "the text: no token to go on with"),
            (
                vec![1; 33],
                "the text: 33 tokens more after 0, and it has memory for 32",
            ),
            (
                [vec![1; 9], vec![-1]].concat(),
                "the text: the token -1, and the vocabulary has 248320",
            ),
            (
                [vec![1; 9], vec![248_320]].concat(),
                "the text: the token 248320, and the vocabulary has 248320",
            ),
        ] {
            assert_eq!(reason(model.prefill(&mut text, &tokens)), expected);
            assert_eq!(reason(model.vectors(&mut text, &tokens)), expected);
        }
        // Nothing of that changed the text. The next tokens are taken, and there is no device to run them.
        assert!(text.whole && text.tokens().is_empty());
        let no_device = "the runtime: a launch with no stream: a CPU backend";
        assert_eq!(reason(model.prefill(&mut text, &[1; 9])), no_device);
        let stopped = "the text: an error stopped a chunk of it, so it has to be cleared";
        assert_eq!(reason(model.prefill(&mut text, &[1; 9])), stopped);
        text.clear().unwrap();
        // The same for one token, whose plan the text has already.
        let mut logits = vec![1.0];
        assert_eq!(
            reason(model.step(&mut text, -1, &mut logits)),
            "the text: the token -1, and the vocabulary has 248320"
        );
        assert!(text.whole);
        assert_eq!(reason(model.step(&mut text, 1, &mut logits)), no_device);
        assert_eq!(text.tokens(), [1]);
        assert_eq!(logits.len(), VOCABULARY);
        assert_eq!(reason(model.step(&mut text, 1, &mut logits)), stopped);
        text.clear().unwrap();
        assert!(text.tokens().is_empty());
        assert_eq!(reason(model.vectors(&mut text, &[1; 32])), no_device);
    }

    #[test]
    fn a_text_keeps_the_plan_for_the_logits_of_one_token() {
        let model = published();
        let text = model.text(32).unwrap();
        for (from, wanted) in [0, 7, 31]
            .into_iter()
            .flat_map(|from| KINDS.map(|wanted| (from, wanted)))
        {
            let kept = text.kept(chunk(from, 1), wanted).is_some();
            assert_eq!(kept, wanted == Wanted::Logits, "{wanted:?}");
        }
        for tokens in [2, 8, 9] {
            assert!(text.kept(chunk(0, tokens), Wanted::Logits).is_none());
        }
    }

    #[test]
    fn logits_are_of_whole_vectors() {
        let model = published();
        let wrong = reason(model.logits(&[0.0; 2049]));
        assert_eq!(wrong, "the runtime: 2049 values, in vectors of 2048");
        for rows in [0, 9] {
            let wrong = reason(model.logits(&vec![0.0; 2048 * rows]));
            assert!(wrong.contains("x F32 [in, 1..=8]"), "{rows} rows: {wrong}");
        }
    }
}
