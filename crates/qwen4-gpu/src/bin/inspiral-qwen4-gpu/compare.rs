//! `compare`: how far the GPU is from the CPU reference.
//!
//! Both give the logits of each token of a text. The distance of the two at a token is the Kullback-Leibler divergence
//! of the GPU's probabilities for the next token from those of the reference. And for each token whose next one is in
//! the text there are two losses, the negative logarithms of the probabilities of that next token. A single difference
//! of them can be chance. Their root mean square over a text says how much the GPU changes the model there.

use std::fmt::{self, Display, Formatter};
use std::num::NonZero;
use std::path::Path;
use std::thread;
use std::time::Instant;

use inspiral_qwen4::checkpoint::{CheckpointSource, SourceError};
use inspiral_qwen4::model::{LayerSource, vectors};
use inspiral_qwen4::rows::Rows;
use inspiral_qwen4_gpu::graph::STEP_ROWS;
use ndarray::linalg::general_mat_mul;
use ndarray::{Array2, ArrayView2, Axis, s};

use crate::{Pack, Result, gpu, say, text};

/// The tokens that are judged at once. Their logits are 64 MB, once for the GPU and once for the reference.
const ROWS: usize = 64;

/// Compares the two over the first `tokens` tokens of `file`.
pub fn compare(pack: &Path, file: &Path, tokens: usize) -> Result<()> {
    let mut pack = Pack::open(pack)?;
    let ids = pack.ids(file, tokens)?;
    // The reference takes long, so a machine without a GPU is found before it.
    let be = gpu()?;
    let reference = Reference::new(&mut pack.source, &ids)?;
    let model = pack.load(be)?;
    let mut text = text(&model, tokens)?;

    let found = model.vectors(&mut text, &ids)?;
    let width = model.graph().hidden();
    let mut chunks = Vec::with_capacity(tokens);
    for found in found.chunks(ROWS * width) {
        let logits: std::result::Result<Vec<_>, _> = found
            .chunks(STEP_ROWS * width)
            .map(|vectors| model.logits(vectors))
            .collect();
        reference.judge(0, &logits?.concat(), &mut chunks)?;
    }

    let half = tokens / 2;
    text.clear()?;
    let mut logits = model.prefill(&mut text, &ids[..half])?;
    let (mut steps, mut found) = (Vec::with_capacity(tokens - half), Vec::new());
    for (at, &id) in ids.iter().enumerate().skip(half) {
        model.step(&mut text, id, &mut logits)?;
        found.extend_from_slice(&logits);
        if (at + 1 - half).is_multiple_of(ROWS) || at + 1 == tokens {
            reference.judge(half, &found, &mut steps)?;
            found.clear();
        }
    }

    say(&format!("{tokens} tokens in chunks: {}", Summary::of(&chunks)))?;
    say(&format!(
        "the last {} one at a time: {}",
        tokens - half,
        Summary::of(&steps)
    ))
}

/// What the CPU reference has for a text.
struct Reference<'a> {
    ids: &'a [i64],
    /// What the output head reads for each token.
    vectors: Array2<f32>,
    /// The output head.
    head: Array2<f32>,
}

impl<'a> Reference<'a> {
    fn new(source: &mut CheckpointSource, ids: &'a [i64]) -> Result<Self> {
        let start = Instant::now();
        let layers = LayerSource::layers(source);
        let mut all = vectors(source, &[ids], |place, layer, x| {
            eprintln!(
                "the CPU reference: layer {} of {layers} at {:.0} s",
                place.layer + 1,
                start.elapsed().as_secs_f64()
            );
            Ok::<_, SourceError>(layer.moe.forward(x))
        })?;
        let head = source.head();
        let rows: Vec<usize> = (0..head.size().0).collect();
        Ok(Self {
            ids,
            vectors: all.remove(0),
            head: head.gather(&rows)?,
        })
    }

    /// The logits of `rows` tokens from the one at `from` on.
    fn logits(&self, from: usize, rows: usize) -> Array2<f32> {
        let x = self.vectors.slice(s![from..from + rows, ..]);
        let mut logits = Array2::zeros((rows, self.head.nrows()));
        let outputs = self.head.nrows().div_ceil(threads());
        let parts = logits.axis_chunks_iter_mut(Axis(1), outputs);
        thread::scope(|scope| {
            for (mut logits, head) in parts.zip(self.head.axis_chunks_iter(Axis(0), outputs)) {
                scope.spawn(move || general_mat_mul(1.0, &x, &head.t(), 0.0, &mut logits));
            }
        });
        logits
    }

    /// Adds to `places` what the GPU's logits `found` give for the next tokens. `first` is the token of the first
    /// place.
    fn judge(&self, first: usize, found: &[f32], places: &mut Vec<Place>) -> Result<()> {
        let from = first + places.len();
        let outputs = self.head.nrows();
        let found = ArrayView2::from_shape((found.len() / outputs, outputs), found)?;
        let expected = self.logits(from, found.nrows());
        let mut judged = vec![None; found.nrows()];
        let rows = judged.len().div_ceil(threads());
        thread::scope(|scope| {
            for (part, judged) in judged.chunks_mut(rows).enumerate() {
                let (found, expected, first) = (&found, &expected, part * rows);
                scope.spawn(move || {
                    for (at, judged) in judged.iter_mut().enumerate() {
                        let (row, next) = (first + at, self.ids.get(from + first + at + 1));
                        let pair = [expected.row(row), found.row(row)].map(|row| row.to_vec());
                        *judged = Some(Place::new(&pair[0], &pair[1], next.map(|&id| id as usize)));
                    }
                });
            }
        });
        for (row, place) in judged.into_iter().flatten().enumerate() {
            if !place.divergence.is_finite() {
                return Err(format!("the logits of the token {} are not all finite", from + row).into());
            }
            places.push(place);
        }
        Ok(())
    }
}

fn threads() -> usize {
    thread::available_parallelism().map_or(1, NonZero::get)
}

/// How the GPU and the reference differ at one token.
#[derive(Debug, Clone, Copy)]
struct Place {
    /// The Kullback-Leibler divergence of the GPU's probabilities from the reference's.
    divergence: f64,
    /// The losses for the next token, where there is one: the reference's and the GPU's.
    losses: Option<[f64; 2]>,
    /// Whether the likeliest next token is the same.
    same: bool,
}

impl Place {
    /// From the logits of the reference and of the GPU, and the next token.
    fn new(expected: &[f32], found: &[f32], next: Option<usize>) -> Self {
        let [p, q] = [expected, found].map(log_probabilities);
        let first = |x: &[f64]| (1..x.len()).fold(0, |best, at| if x[at] > x[best] { at } else { best });
        Self {
            divergence: p.iter().zip(&q).map(|(p, q)| p.exp() * (p - q)).sum(),
            losses: next.map(|next| [-p[next], -q[next]]),
            same: first(&p) == first(&q),
        }
    }
}

fn log_probabilities(logits: &[f32]) -> Vec<f64> {
    let most = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let logits = logits.iter().map(|&logit| f64::from(logit) - f64::from(most));
    let sum = logits.clone().map(f64::exp).sum::<f64>().ln();
    logits.map(|logit| logit - sum).collect()
}

/// What the places of a text say together.
#[derive(Debug, PartialEq)]
struct Summary {
    /// The mean, the median and the largest of the divergences.
    divergence: [f64; 3],
    /// The root mean square of the changes of the losses.
    change: f64,
    /// The share of the places with the same likeliest next token.
    same: f64,
    /// The perplexities: the reference's and the GPU's.
    perplexity: [f64; 2],
}

impl Summary {
    /// Of `places`, at least one of which has losses.
    fn of(places: &[Place]) -> Self {
        let mean = |values: &mut dyn Iterator<Item = f64>| {
            let (sum, count) = values.fold((0.0, 0), |(sum, count), value| (sum + value, count + 1));
            sum / f64::from(count)
        };
        let losses = || places.iter().filter_map(|place| place.losses);
        let mut sorted: Vec<f64> = places.iter().map(|place| place.divergence).collect();
        sorted.sort_by(f64::total_cmp);
        Self {
            divergence: [
                mean(&mut sorted.iter().copied()),
                sorted[sorted.len() / 2],
                sorted[sorted.len() - 1],
            ],
            change: mean(&mut losses().map(|[expected, found]| (found - expected).powi(2))).sqrt(),
            same: mean(&mut places.iter().map(|place| f64::from(u8::from(place.same)))),
            perplexity: [0, 1].map(|of| mean(&mut losses().map(|losses| losses[of])).exp()),
        }
    }
}

impl Display for Summary {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let [mean, median, most] = self.divergence;
        let [expected, found] = self.perplexity;
        write!(
            f,
            "KL {mean:.5} on average, {median:.5} in the middle, {most:.3} at most; the losses change by {:.4} (rms); \
             the same first choice at {:.1} %; perplexity {found:.4}, the reference {expected:.4}",
            self.change,
            100.0 * self.same,
        )
    }
}

#[cfg(test)]
mod tests {
    use ndarray::Array2;

    use super::{Place, ROWS, Reference, Summary};

    /// The logits of a token whose next one has the probabilities `p`, moved by `by`, which changes nothing.
    fn logits(p: [f64; 3], by: f64) -> Vec<f32> {
        p.map(|p| (p.ln() + by) as f32).to_vec()
    }

    #[track_caller]
    fn near(found: f64, expected: f64) {
        assert!((found - expected).abs() < 1e-6, "{found}, not {expected}");
    }

    #[test]
    fn a_place_has_the_divergence_and_the_losses_of_its_probabilities() {
        let place = Place::new(
            &logits([0.5, 0.25, 0.25], 7.0),
            &logits([0.125, 0.75, 0.125], -30.0),
            Some(1),
        );
        // 0.5 ln 4 + 0.25 ln (1/3) + 0.25 ln 2. In the other direction it is another number.
        near(place.divergence, 1.25 * 2f64.ln() - 0.25 * 3f64.ln());
        let [expected, found] = place.losses.unwrap();
        near(expected, 4f64.ln());
        near(found, (4f64 / 3.0).ln());
        assert!(!place.same);

        // The same first choice, and another last one.
        let place = Place::new(&logits([0.5, 0.3, 0.2], 0.0), &logits([0.5, 0.2, 0.3], 0.0), None);
        assert!(place.same && place.losses.is_none());

        // The exponential of these logits is no f64.
        let same = Place::new(
            &logits([0.5, 0.25, 0.25], 800.0),
            &logits([0.5, 0.25, 0.25], 900.0),
            None,
        );
        assert!(same.divergence.abs() < 1e-4, "{}", same.divergence);
    }

    #[test]
    fn a_summary_is_over_all_places() {
        let place = |divergence, losses, same| Place {
            divergence,
            losses,
            same,
        };
        let places = [
            place(0.3, Some([1.0, 1.5]), true),
            place(0.1, Some([2.0, 1.0]), false),
            place(0.2, Some([3.0, 3.0]), true),
            place(0.6, None, true),
        ];
        let Summary {
            divergence: [mean, median, most],
            change,
            same,
            perplexity: [expected, found],
        } = Summary::of(&places);
        near(mean, 0.3);
        near(median, 0.3);
        near(most, 0.6);
        near(change, (1.25f64 / 3.0).sqrt());
        near(same, 0.75);
        near(expected, 2f64.exp());
        near(found, (5.5f64 / 3.0).exp());
    }

    #[test]
    fn a_summary_names_its_numbers() {
        let summary = Summary {
            divergence: [0.01, 0.002, 0.5],
            change: 0.15,
            same: 0.964,
            perplexity: [6.25, 6.5],
        };
        assert_eq!(
            summary.to_string(),
            "KL 0.01000 on average, 0.00200 in the middle, 0.500 at most; the losses change by 0.1500 (rms); the same \
             first choice at 96.4 %; perplexity 6.5000, the reference 6.2500"
        );
    }

    /// A reference whose logits are the vectors of its tokens: the head is the unit matrix.
    fn reference(ids: &[i64], outputs: usize) -> Reference<'_> {
        Reference {
            ids,
            vectors: Array2::from_shape_fn((ids.len(), outputs), |(row, column)| {
                ((row * 7 + column * 3) % 5) as f32
            }),
            head: Array2::eye(outputs),
        }
    }

    #[test]
    fn each_row_of_the_gpu_is_judged_against_its_own_token() {
        let tokens = ROWS + 20;
        let ids: Vec<i64> = (0..tokens as i64).map(|at| at * at % 11).collect();
        let reference = reference(&ids, 11);
        // The GPU has half of each logit, so the losses differ and the first choices do not.
        let halves = reference.vectors.mapv(|logit| logit / 2.0);
        let probabilities = |row: usize, by: f64| {
            let row = reference.vectors.row(row).mapv(|logit| (f64::from(logit) * by).exp());
            let sum = row.sum();
            row.mapv(|value| value / sum)
        };
        for first in [0, 5] {
            let mut places = Vec::new();
            for rows in [first..first + ROWS, first + ROWS..tokens] {
                let found: Vec<f32> = halves.slice(ndarray::s![rows, ..]).iter().copied().collect();
                reference.judge(first, &found, &mut places).unwrap();
            }
            assert_eq!(places.len(), tokens - first);
            for (at, place) in (first..).zip(&places) {
                let [p, q] = [1.0, 0.5].map(|by| probabilities(at, by));
                near(place.divergence, p.iter().zip(&q).map(|(p, q)| p * (p / q).ln()).sum());
                assert!(place.same, "{at}");
                assert_eq!(place.losses.is_none(), at + 1 == tokens, "{at}");
                if let Some([expected, found]) = place.losses {
                    let next = ids[at + 1] as usize;
                    near(expected, -p[next].ln());
                    near(found, -q[next].ln());
                }
            }
        }
    }

    #[test]
    fn logits_that_are_not_finite_are_refused() {
        let ids = [0, 1, 2, 3];
        let reference = reference(&ids, 11);
        for wrong in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut found = reference.logits(1, 3).into_raw_vec_and_offset().0;
            found[11 + 4] = wrong;
            let refused = reference.judge(1, &found, &mut Vec::new()).unwrap_err();
            assert_eq!(
                refused.to_string(),
                "the logits of the token 2 are not all finite",
                "{wrong}"
            );
        }
    }
}
