//! `time`: how long the GPU takes.

use std::path::Path;
use std::time::Instant;

use crate::{Pack, Result, gpu, say, text, together};

/// Measures a prompt of `prompt` tokens and then `tokens` steps, twice, over the first tokens of `file`.
pub fn time(pack: &Path, file: &Path, prompt: usize, tokens: usize) -> Result<()> {
    let pack = Pack::open(pack)?;
    let ids = pack.ids(file, together(prompt, tokens)?)?;
    let be = gpu()?;
    let start = Instant::now();
    let model = pack.load(be)?;
    say(&format!("loaded in {:.1} s", start.elapsed().as_secs_f64()))?;
    let mut text = text(&model, ids.len())?;
    let [states, scratch] = text.bytes().map(mib);
    let weights = mib(model.graph().weights().bytes());
    say(&format!(
        "GPU memory: weights {weights:.0} MiB, the text {states:.0} MiB, a chunk while it runs {scratch:.0} MiB"
    ))?;

    let (mut logits, mut steps) = (Vec::new(), Vec::with_capacity(tokens));
    for turn in ["first ", "second"] {
        text.clear()?;
        steps.clear();
        let start = Instant::now();
        model.prefill(&mut text, &ids[..prompt])?;
        let seconds = start.elapsed().as_secs_f64();
        for &id in &ids[prompt..] {
            let start = Instant::now();
            model.step(&mut text, id, &mut logits)?;
            steps.push(start.elapsed().as_secs_f64() * 1e3);
        }
        let speed = 1e3 * tokens as f64 / steps.iter().sum::<f64>();
        steps.sort_by(f64::total_cmp);
        say(&format!(
            "{turn}: prompt of {prompt} tokens {seconds:.3} s, {:.0} tokens/s; {tokens} steps, {speed:.1} tokens/s, \
             {:.2} ms in the middle, {:.2} ms at most",
            prompt as f64 / seconds,
            steps[tokens / 2],
            steps[tokens - 1],
        ))?;
    }
    Ok(())
}

fn mib(bytes: usize) -> f64 {
    bytes as f64 / f64::from(1 << 20)
}
