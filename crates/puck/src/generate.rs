//! Extending a prompt one token at a time.

use crate::error::Error;
use crate::model::Model;
use crate::ops::softmax_rows;
use crate::weights::Tensor;

/// Extend `ids` by `count` tokens, always taking the most likely one.
///
/// Only the last `context_length` tokens are fed to the model. Greedy decoding
/// needs no random numbers, so the parity test can compare it with Python.
///
/// The result starts with `ids`, so it holds `ids.len() + count` tokens.
///
/// # Errors
///
/// Returns [`Error::EmptyPrompt`] if `ids` is empty and `count` is not zero,
/// [`Error::NoLogits`] if the model returns no scores, and otherwise the same
/// errors as [`Model::forward`].
pub fn greedy(model: &Model, ids: &[usize], count: usize) -> Result<Vec<usize>, Error> {
    if ids.is_empty() && count != 0 {
        return Err(Error::EmptyPrompt);
    }

    let mut ids = ids.to_vec();
    for _ in 0..count {
        let next = argmax(&last_logits(model, &ids)?).ok_or(Error::NoLogits)?;
        ids.push(next);
    }

    Ok(ids)
}

/// Extend `ids` by up to `count` tokens, each drawn from the model's odds.
///
/// The scores are divided by `temperature` before the softmax, so values below
/// 1 favour the likeliest tokens and values above 1 flatten the odds. At 0 the
/// likeliest token always wins, as in [`greedy`]. Draws come from `rng`, so the
/// same seed gives the same tokens. Python's sampler follows the same rules, but
/// its random numbers differ, so only a temperature of 0 matches it token for
/// token.
///
/// If `stop` is not empty, generation ends once the new tokens end with it, and
/// the stop tokens are left out of the result. A match that reaches back into
/// `ids` does not count.
///
/// The result starts with `ids`, followed by the new tokens.
///
/// # Errors
///
/// Returns [`Error::InvalidTemperature`] if `temperature` is negative or not a
/// finite number, and otherwise the same errors as [`greedy`].
pub fn sample(
    model: &Model,
    ids: &[usize],
    count: usize,
    temperature: f32,
    stop: &[usize],
    rng: &mut Rng,
) -> Result<Vec<usize>, Error> {
    if temperature.is_nan() || temperature.is_infinite() || temperature < 0.0 {
        return Err(Error::InvalidTemperature(temperature));
    }
    if ids.is_empty() && count != 0 {
        return Err(Error::EmptyPrompt);
    }

    let mut ids = ids.to_vec();
    let prompt_length = ids.len();
    for _ in 0..count {
        let row = last_logits(model, &ids)?;
        let next = if temperature <= 0.0 {
            argmax(&row)
        } else {
            draw(&row, temperature, rng)
        };
        ids.push(next.ok_or(Error::NoLogits)?);

        if !stop.is_empty() && ids.len() - prompt_length >= stop.len() && ids.ends_with(stop) {
            ids.truncate(ids.len() - stop.len());
            break;
        }
    }

    Ok(ids)
}

/// A small, seedable source of random numbers (`SplitMix64`).
///
/// It exists so the crate needs no dependency to sample, and compiles to Wasm.
/// It is for choosing tokens, not for anything that must be unpredictable.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    /// A generator whose numbers are fixed by `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// The next number, at least 0 and below 1.
    pub fn next_unit(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;

        // The top 32 bits convert to `f64` exactly.
        let top = u32::try_from(z >> 32).unwrap_or(u32::MAX);
        f64::from(top) / 4_294_967_296.0
    }
}

/// The scores for the token after `ids`, looking at the last `context_length`.
fn last_logits(model: &Model, ids: &[usize]) -> Result<Vec<f32>, Error> {
    let context_length = model.config().context_length;
    let vocab_size = model.config().vocab_size;

    let window = &ids[ids.len().saturating_sub(context_length)..];
    let logits = model.forward(window)?;
    Ok(logits.data[logits.data.len().saturating_sub(vocab_size)..].to_vec())
}

/// A token picked in proportion to `softmax(row / temperature)`.
///
/// `None` for an empty row. `temperature` must be above 0.
fn draw(row: &[f32], temperature: f32, rng: &mut Rng) -> Option<usize> {
    if row.is_empty() {
        return None;
    }

    let scaled = Tensor {
        shape: vec![1, row.len()],
        data: row.iter().map(|score| score / temperature).collect(),
    };
    let odds = softmax_rows(&scaled);

    let target = rng.next_unit();
    let mut total = 0.0;
    for (id, &odd) in odds.data.iter().enumerate() {
        total += f64::from(odd);
        if target < total {
            return Some(id);
        }
    }

    // The odds can sum to a hair under 1, so the target can pass them all.
    Some(row.len() - 1)
}

/// The position of the largest value in `row`, the first one if several tie.
///
/// `None` for an empty row.
fn argmax(row: &[f32]) -> Option<usize> {
    if row.is_empty() {
        return None;
    }

    let mut best = 0;
    let mut best_value = row[best];
    for (i, &value) in row.iter().enumerate() {
        if value > best_value {
            best = i;
            best_value = value;
        }
    }

    Some(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_finds_the_largest_value() {
        assert_eq!(argmax(&[0.5, 2.0, -1.0, 1.5]), Some(1));
        assert_eq!(argmax(&[-3.0, -2.0, -2.5]), Some(1));
        assert_eq!(argmax(&[7.0]), Some(0));
    }

    #[test]
    fn argmax_takes_the_first_of_equal_values() {
        // `PyTorch` also returns the first index on a tie.
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), Some(1));
        assert_eq!(argmax(&[0.0, 0.0, 0.0]), Some(0));
    }

    #[test]
    fn argmax_of_an_empty_row_is_none() {
        assert_eq!(argmax(&[]), None);
    }
}
