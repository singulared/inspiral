//! `write`: the text that follows a prompt.

use std::io::{Read, Write, stdin, stdout};
use std::path::Path;
use std::time::Instant;

use inspiral_tokenizer::{Tokenizer, qwen4};

use crate::{Pack, Result, gpu, output, text, together};

/// The control tokens after which nothing follows: the end of a turn, and the end of a text.
const ENDS: [&str; 2] = ["<|im_end|>", "<|endoftext|>"];

/// Writes up to `most` tokens after the prompt of the standard input. With `chat` the prompt is a question.
pub fn write(pack: &Path, chat: bool, most: usize) -> Result<()> {
    let pack = Pack::open(pack)?;
    let mut prompt = String::new();
    let read = stdin().read_to_string(&mut prompt);
    read.map_err(|error| format!("the standard input: {error}"))?;
    let ids = ids(&pack.tokenizer, &prompt, chat)?;
    let tokens = together(ids.len(), most)?;
    let ends = ENDS.map(|name| pack.tokenizer.control(name));

    let model = pack.load(gpu()?)?;
    let mut text = text(&model, tokens)?;
    let start = Instant::now();
    let logits = model.prefill(&mut text, &ids)?;
    let read = start.elapsed().as_secs_f64();

    let mut out = stdout().lock();
    let start = Instant::now();
    let put = |token| {
        // A character can have several tokens, so the output gets bytes.
        let bytes = pack.tokenizer.decode(&[token])?;
        let done = out.write_all(&bytes).and_then(|()| out.flush());
        Ok(done.map_err(|error| output(&error))?)
    };
    let step = |token, logits: &mut _| Ok(model.step(&mut text, i64::from(token), logits)?);
    let written = follow(logits, most, &ends, put, step)?;
    let took = start.elapsed().as_secs_f64();
    eprintln!("\n{}", report(ids.len(), read, &written, took));
    Ok(())
}

/// The tokens of `prompt`, as a text or as a question.
fn ids(tokenizer: &Tokenizer, prompt: &str, chat: bool) -> Result<Vec<i64>> {
    let prompt = without_line_end(prompt);
    if prompt.is_empty() {
        return Err("the prompt is empty".into());
    }
    let ids = if chat {
        qwen4::question(tokenizer, prompt)?
    } else {
        tokenizer.encode_text(prompt)?
    };
    Ok(ids.into_iter().map(i64::from).collect())
}

/// `text` without the line break at its end, which a shell puts there and nobody means.
fn without_line_end(text: &str) -> &str {
    let text = text.strip_suffix('\n').unwrap_or(text);
    text.strip_suffix('\r').unwrap_or(text)
}

/// How a text went on.
#[derive(Debug, PartialEq)]
struct Written {
    /// The tokens after the prompt.
    tokens: usize,
    /// The tokens that ran through the model for it. The prompt gives the first token already.
    steps: usize,
    /// Whether the model ended the text.
    ended: bool,
}

/// Gives the likeliest tokens to `put`, one after another: `most` of them, or those before one of `ends`. The first is
/// that of `logits`, and `step` replaces them by those after the token that it gets.
fn follow(
    mut logits: Vec<f32>,
    most: usize,
    ends: &[Option<u32>],
    mut put: impl FnMut(u32) -> Result<()>,
    mut step: impl FnMut(u32, &mut Vec<f32>) -> Result<()>,
) -> Result<Written> {
    let (mut tokens, mut steps) = (0, 0);
    loop {
        let token = likeliest(&logits)?;
        let ended = ends.contains(&Some(token));
        if !ended {
            put(token)?;
            tokens += 1;
        }
        if ended || tokens == most {
            return Ok(Written { tokens, steps, ended });
        }
        step(token, &mut logits)?;
        steps += 1;
    }
}

/// The token with the largest of `logits`, and the first one of several.
fn likeliest(logits: &[f32]) -> Result<u32> {
    let mut best = (0, f32::NEG_INFINITY);
    for (token, &logit) in logits.iter().enumerate() {
        if logit.is_nan() {
            return Err(format!("the logit of the token {token} is not a number").into());
        }
        if logit > best.1 {
            best = (token, logit);
        }
    }
    if !best.1.is_finite() {
        return Err(format!("the largest logit is {}", best.1).into());
    }
    Ok(u32::try_from(best.0)?)
}

/// What the program says at the end: a prompt of `prompt` tokens took `read` seconds, and `written` took `took`.
fn report(prompt: usize, read: f64, written: &Written, took: f64) -> String {
    let speed = match written.steps {
        0 => String::new(),
        steps => format!(", {:.1} tokens/s", steps as f64 / took),
    };
    let end = if written.ended {
        "the model ended the text"
    } else {
        "the number of tokens is reached (`--tokens`)"
    };
    format!(
        "prompt: {prompt} tokens in {read:.2} s, {:.0} tokens/s; written: {} tokens{speed}; {end}",
        prompt as f64 / read,
        written.tokens,
    )
}

#[cfg(test)]
mod tests {
    use std::fs;

    use inspiral_tokenizer::qwen4;

    use super::{ENDS, Written, follow, ids, likeliest, report, without_line_end};

    #[test]
    fn a_prompt_is_a_text_or_a_question() {
        let file = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tokenizer/tests/data/qwen4/tiktoken.model"
        );
        let tokenizer = qwen4::tokenizer(&fs::read_to_string(file).unwrap()).unwrap();
        let wide = |ids: Vec<u32>| ids.into_iter().map(i64::from).collect::<Vec<_>>();
        let text = "Why <think>?";
        let [as_text, as_question] = [false, true].map(|chat| ids(&tokenizer, "Why <think>?\n", chat).unwrap());
        assert_eq!(as_text, wide(tokenizer.encode_text(text).unwrap()));
        assert_eq!(as_question, wide(qwen4::question(&tokenizer, text).unwrap()));
        assert_ne!(as_text, as_question);
        assert!(ids(&tokenizer, "\n", true).is_err());
        assert!(ENDS.iter().all(|name| tokenizer.control(name).is_some()));
    }

    /// Follows a model of ten tokens in which each token's successor is the next number, from the token 3 on.
    fn count(most: usize, ends: &[Option<u32>]) -> (Vec<u32>, Vec<u32>, Written) {
        let after = |token: u32| (0..10).map(|other| f32::from(other == token)).collect::<Vec<_>>();
        let (mut put, mut ran) = (Vec::new(), Vec::new());
        let written = follow(
            after(3),
            most,
            ends,
            |token| {
                put.push(token);
                Ok(())
            },
            |token, logits| {
                ran.push(token);
                *logits = after(token + 1);
                Ok(())
            },
        );
        (put, ran, written.unwrap())
    }

    #[test]
    fn a_text_ends_at_an_end_or_at_the_most_tokens() {
        let written = |tokens, steps, ended| Written { tokens, steps, ended };
        // The end itself is not written, and the last token that was asked for does not run.
        assert_eq!(
            count(9, &[Some(8), Some(6)]),
            (vec![3, 4, 5], vec![3, 4, 5], written(3, 3, true))
        );
        assert_eq!(
            count(3, &[Some(6), None]),
            (vec![3, 4, 5], vec![3, 4], written(3, 2, false))
        );
        assert_eq!(count(1, &[]), (vec![3], vec![], written(1, 0, false)));
        assert_eq!(count(1, &[Some(3)]), (vec![], vec![], written(0, 0, true)));
    }

    #[test]
    fn the_speed_is_that_of_the_steps() {
        let written = |tokens, steps, ended| Written { tokens, steps, ended };
        assert_eq!(
            report(100, 0.5, &written(21, 20, false), 0.8),
            "prompt: 100 tokens in 0.50 s, 200 tokens/s; written: 21 tokens, 25.0 tokens/s; the number of tokens is \
             reached (`--tokens`)"
        );
        assert_eq!(
            report(100, 0.5, &written(0, 0, true), 0.0),
            "prompt: 100 tokens in 0.50 s, 200 tokens/s; written: 0 tokens; the model ended the text"
        );
    }

    #[test]
    fn the_likeliest_token_is_the_first_of_the_largest() {
        assert_eq!(likeliest(&[-3.0, -1.0, -2.0, -1.0]).unwrap(), 1);
        assert_eq!(likeliest(&[f32::NEG_INFINITY, -1e30]).unwrap(), 1);
        for wrong in [
            &[][..],
            &[f32::NEG_INFINITY],
            &[1.0, f32::INFINITY],
            &[1.0, f32::NAN],
            &[f32::NAN, 1.0],
        ] {
            assert!(likeliest(wrong).is_err(), "{wrong:?}");
        }
    }

    #[test]
    fn one_line_break_at_the_end_is_dropped() {
        for (text, expected) in [
            ("a\n", "a"),
            ("a\r\n", "a"),
            ("a\n\n", "a\n"),
            ("a ", "a "),
            ("\n", ""),
            ("", ""),
        ] {
            assert_eq!(without_line_end(text), expected);
        }
    }
}
