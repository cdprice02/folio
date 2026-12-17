//! How the forward pass reports input it cannot run.
//!
//! Both checks happen in the embedding step, before any block runs.

mod common;

use common::{TestResult, model};
use puck::Error;

#[test]
fn an_input_longer_than_the_context_reports_both_lengths() -> TestResult {
    let model = model()?;
    let limit = model.config().context_length;
    let result = model.forward_trace(&vec![0; limit + 1]);
    assert!(matches!(
        result,
        Err(Error::ContextTooLong { length, limit: found }) if length == limit + 1 && found == limit
    ));
    Ok(())
}

#[test]
fn an_input_of_exactly_the_context_length_is_accepted() -> TestResult {
    let model = model()?;
    let limit = model.config().context_length;
    assert!(model.forward_trace(&vec![0; limit]).is_ok());
    Ok(())
}

#[test]
fn an_id_outside_the_vocabulary_is_reported() -> TestResult {
    let model = model()?;
    let bad = model.config().vocab_size;
    let result = model.forward_trace(&[0, bad]);
    assert!(matches!(result, Err(Error::UnknownId(id)) if id == bad));
    Ok(())
}

#[test]
fn an_empty_input_gives_no_rows_of_logits() -> TestResult {
    let model = model()?;
    let logits = model.forward(&[])?;
    assert_eq!(logits.shape, [0, model.config().vocab_size]);
    assert_eq!(logits.data.len(), 0);
    Ok(())
}
