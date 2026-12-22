//! The mixtures of experts of a pass, with experts of two precisions.

use std::path::Path;

use inspiral_qwen4::checkpoint::{CheckpointRows, ExpertSource, SourceError};
use inspiral_qwen4::config::Config;
use inspiral_qwen4::model::{Layer, Place};
use inspiral_qwen4::moe::{Moe, Routing};
use ndarray::{Array2, Array3, ArrayView2, ArrayView3, ArrayViewMut2, Axis, Zip, s};

use crate::args::json;

/// The tokens that go through a mixture of experts at a time. The outputs of the chosen experts of these tokens are in
/// memory, 64 KiB for each token and precision with the sizes of the published model. A token's result does not depend
/// on the other tokens.
const TOKENS: usize = 4096;

/// The experts that stay those of the model: for each layer, whether each expert does.
#[derive(Debug, PartialEq)]
pub struct Keep(Vec<Vec<bool>>);

impl Keep {
    /// No expert stays.
    pub fn none(config: &Config) -> Self {
        Self(vec![vec![false; config.experts()]; config.layers().len()])
    }

    /// Reads a table: a JSON array that has, for each layer, an array of numbers of experts.
    pub fn read(path: &Path, config: &Config) -> Result<Self, String> {
        let wrong = |what: String| format!("{}: {what}", path.display());
        let layers: Vec<Vec<usize>> = json(path)?;
        if layers.len() != config.layers().len() {
            let (found, expected) = (layers.len(), config.layers().len());
            return Err(wrong(format!(
                "the table has {found} layers, and the model has {expected}"
            )));
        }
        let mut keep = Self::none(config);
        for (index, (layer, keep)) in layers.iter().zip(&mut keep.0).enumerate() {
            for &expert in layer {
                let stays = keep.get_mut(expert);
                *stays.ok_or_else(|| wrong(format!("{expert} is not an expert of layer {index}")))? = true;
            }
        }
        Ok(keep)
    }
}

/// What the routers of all layers did for the tokens of one sequence. The arrays have shape `[tokens, layers, top_k]`.
pub struct Routed {
    /// The chosen experts.
    pub experts: Array3<u16>,
    /// The router's weights for them.
    pub weights: Array3<f32>,
    /// The norm of the difference between the outputs of the two experts, in a pass with experts of two precisions.
    pub change: Option<Array3<f32>>,
}

/// Computes the mixtures of experts of a pass, and keeps what the routers did.
pub struct Experts {
    low: Option<ExpertSource>,
    keep: Keep,
    /// The block of the last layer asked for with the experts of the low precision, and the number of the layer.
    block: Option<(usize, Moe)>,
    routed: Vec<Routed>,
}

impl Experts {
    /// For a pass of `sequences` through the model of `config`. With `low`, the experts of the main rows come from it,
    /// but for those that `keep` names.
    pub fn new(low: Option<ExpertSource>, keep: Keep, sequences: &[&[i64]], config: &Config) -> Self {
        let routed = sequences.iter().map(|tokens| {
            let shape = (tokens.len(), config.layers().len(), config.top_k());
            Routed {
                experts: Array3::zeros(shape),
                weights: Array3::zeros(shape),
                change: low.is_some().then(|| Array3::zeros(shape)),
            }
        });
        Self {
            routed: routed.collect(),
            low,
            keep,
            block: None,
        }
    }

    /// What the routers did for each sequence.
    pub fn into_routed(self) -> Vec<Routed> {
        self.routed
    }

    /// The output of the mixture of experts at `place` for the input `x`.
    pub fn output(
        &mut self,
        place: Place,
        layer: &Layer<CheckpointRows>,
        x: ArrayView2<'_, f32>,
    ) -> Result<Array2<f32>, SourceError> {
        let mut output = Array2::zeros(x.dim());
        let blocks = output
            .axis_chunks_iter_mut(Axis(0), TOKENS)
            .zip(x.axis_chunks_iter(Axis(0), TOKENS));
        if place.retry {
            blocks.for_each(|(mut output, x)| output.assign(&layer.moe.forward(x)));
            return Ok(output);
        }
        if let Some(low) = &self.low
            && self.block.as_ref().is_none_or(|(index, _)| *index != place.layer)
        {
            // The last layer's experts go before the next ones come: they are the largest part of the memory.
            self.block = None;
            let [gate_up, down] = low.layer(place.layer)?;
            let block = layer.moe.with_experts(gate_up, down);
            self.block = Some((
                place.layer,
                block.expect("the experts were checked against the configuration"),
            ));
        }
        let low = self.block.as_ref().map(|(_, block)| block);
        let keep = &self.keep.0[place.layer];
        let routed = &mut self.routed[place.sequence];
        for (number, (output, x)) in blocks.enumerate() {
            let first = number * TOKENS;
            let place = s![first..first + x.nrows(), place.layer, ..];
            let routing = layer.moe.route(x);
            let chosen = routing
                .indices
                .mapv(|expert| u16::try_from(expert).expect("a layer has fewer than 65,536 experts"));
            routed.experts.slice_mut(place).assign(&chosen);
            routed.weights.slice_mut(place).assign(&routing.weights);
            let change = routed.change.as_mut().map(|change| change.slice_mut(place));
            mixed(&layer.moe, low.zip(change), keep, x, &routing, output);
        }
        Ok(output)
    }
}

/// Writes the output of a block for the tokens `x` to `output`. With `low`, the same block with the experts of the low
/// precision, those experts compute it but for the ones that `keep` names, and the norm of the difference between the
/// two outputs of each chosen expert goes to the array beside it.
fn mixed(
    moe: &Moe,
    low: Option<(&Moe, ArrayViewMut2<'_, f32>)>,
    keep: &[bool],
    x: ArrayView2<'_, f32>,
    routing: &Routing,
    mut output: ArrayViewMut2<'_, f32>,
) {
    let mut outputs = moe.expert_outputs(x, routing);
    if let Some((low, mut change)) = low {
        let lows = low.expert_outputs(x, routing);
        change.assign(&norms(outputs.view(), lows.view()));
        for ((place, expert), low) in routing.indices.indexed_iter().zip(lows.lanes(Axis(2))) {
            if !keep[*expert] {
                outputs.slice_mut(s![place.0, place.1, ..]).assign(&low);
            }
        }
    }
    output.assign(&moe.combine(x, routing, outputs.view()));
}

/// The norm of the difference between each vector of `a` and the one of `b`.
fn norms(a: ArrayView3<'_, f32>, b: ArrayView3<'_, f32>) -> Array2<f32> {
    Zip::from(a.lanes(Axis(2))).and(b.lanes(Axis(2))).map_collect(|a, b| {
        let squares = a.iter().zip(b).map(|(a, b)| f64::from(a - b).powi(2));
        squares.sum::<f64>().sqrt() as f32
    })
}
