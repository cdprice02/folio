//! How the forward pass reports input it cannot run.
//!
//! Both checks happen in the embedding step, before any block runs.

use std::error::Error as StdError;
use std::fs;
use std::path::PathBuf;

use puck::weights::read_tensors;
use puck::{Config, Error, Model};

type TestResult = Result<(), Box<dyn StdError>>;

fn fixture_model() -> Result<Model, Box<dyn StdError>> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny");
    let config = Config::from_json(&fs::read_to_string(dir.join("config.json"))?)?;
    let tensors = read_tensors(&fs::read(dir.join("model.safetensors"))?)?;
    Ok(Model::new(config, tensors)?)
}

#[test]
fn an_input_longer_than_the_context_reports_both_lengths() -> TestResult {
    let model = fixture_model()?;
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
    let model = fixture_model()?;
    let limit = model.config().context_length;
    assert!(model.forward_trace(&vec![0; limit]).is_ok());
    Ok(())
}

#[test]
fn an_id_outside_the_vocabulary_is_reported() -> TestResult {
    let model = fixture_model()?;
    let bad = model.config().vocab_size;
    let result = model.forward_trace(&[0, bad]);
    assert!(matches!(result, Err(Error::UnknownId(id)) if id == bad));
    Ok(())
}
