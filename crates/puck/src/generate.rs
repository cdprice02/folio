//! Extending a prompt one token at a time.

use crate::error::Error;
use crate::model::Model;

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

    let context_length = model.config().context_length;
    let vocab_size = model.config().vocab_size;
    for _ in 0..count {
        let window = &ids[ids.len().saturating_sub(context_length)..];
        let logits = model.forward(window)?;

        let last = &logits.data[logits.data.len().saturating_sub(vocab_size)..];
        ids.push(argmax(last).ok_or(Error::NoLogits)?);
    }

    Ok(ids)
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
