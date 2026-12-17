//! How `greedy` extends a prompt, apart from matching Python (see `parity.rs`).

use std::error::Error as StdError;
use std::fs;
use std::path::PathBuf;

use puck::generate::greedy;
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
fn the_result_starts_with_the_prompt_and_adds_count_tokens() -> TestResult {
    let model = fixture_model()?;
    let prompt = [2, 3, 4];
    let out = greedy(&model, &prompt, 5)?;
    assert_eq!(out.len(), prompt.len() + 5);
    assert_eq!(out[..3], prompt);
    assert!(out.iter().all(|&id| id < model.config().vocab_size));
    Ok(())
}

#[test]
fn a_count_of_zero_returns_the_prompt() -> TestResult {
    let model = fixture_model()?;
    assert_eq!(greedy(&model, &[2, 3], 0)?, [2, 3]);
    Ok(())
}

#[test]
fn a_prompt_longer_than_the_context_is_cropped_not_rejected() -> TestResult {
    let model = fixture_model()?;
    let prompt = vec![1; model.config().context_length + 4];
    let out = greedy(&model, &prompt, 2)?;
    assert_eq!(out.len(), prompt.len() + 2);
    assert_eq!(out[..prompt.len()], prompt[..]);
    Ok(())
}

#[test]
fn each_token_depends_only_on_the_window_before_it() -> TestResult {
    // Two calls of 3 tokens must equal one call of 6, because the second call's
    // prompt is the first call's output.
    let model = fixture_model()?;
    let once = greedy(&model, &[2, 3], 6)?;
    let twice = greedy(&model, &greedy(&model, &[2, 3], 3)?, 3)?;
    assert_eq!(once, twice);
    Ok(())
}

#[test]
fn an_empty_prompt_is_reported() -> TestResult {
    let model = fixture_model()?;
    assert!(matches!(greedy(&model, &[], 3), Err(Error::EmptyPrompt)));
    Ok(())
}

#[test]
fn an_id_outside_the_vocabulary_is_reported() -> TestResult {
    let model = fixture_model()?;
    let bad = model.config().vocab_size;
    assert!(matches!(greedy(&model, &[bad], 1), Err(Error::UnknownId(id)) if id == bad));
    Ok(())
}
