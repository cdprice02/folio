//! Checks the forward pass against Python's outputs for the tiny fixture.
//!
//! `uv run python -m folio.fixture` regenerates the fixture.

mod common;

use std::error::Error;
use std::fs;

use common::{TestResult, fixture, model as load_model};
use puck::Tensor;
use serde::Deserialize;

/// Summation order differs between `PyTorch` and these loops, so values are
/// close, not equal.
const TOLERANCE: f32 = 1e-4;

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    ids: Vec<usize>,
    embeddings: Vec<Vec<f32>>,
    blocks: Vec<Vec<Vec<f32>>>,
    norm: Vec<Vec<f32>>,
    logits: Vec<Vec<f32>>,
    greedy: Vec<usize>,
}

fn load_cases() -> Result<Vec<Case>, Box<dyn Error>> {
    let text = fs::read_to_string(fixture("reference.json"))?;
    let reference: Reference = serde_json::from_str(&text)?;
    Ok(reference.cases)
}

fn assert_close(stage: &str, actual: &Tensor, expected: &[Vec<f32>]) {
    let expected: Vec<f32> = expected.iter().flatten().copied().collect();
    assert_eq!(actual.data.len(), expected.len(), "{stage}: element count");
    for (index, (a, e)) in actual.data.iter().zip(&expected).enumerate() {
        assert!(
            (a - e).abs() <= TOLERANCE,
            "{stage}: element {index} is {a}, Python has {e}"
        );
    }
}

#[test]
fn embeddings_match_python() -> TestResult {
    let model = load_model()?;
    for case in load_cases()? {
        let trace = model.forward_trace(&case.ids)?;
        assert_close("embeddings", &trace.embeddings, &case.embeddings);
    }
    Ok(())
}

#[test]
fn every_block_matches_python() -> TestResult {
    let model = load_model()?;
    for case in load_cases()? {
        let trace = model.forward_trace(&case.ids)?;
        assert_eq!(trace.blocks.len(), case.blocks.len());
        for (index, (actual, expected)) in trace.blocks.iter().zip(&case.blocks).enumerate() {
            assert_close(&format!("block {index}"), actual, expected);
        }
    }
    Ok(())
}

/// `forward` is the path generation runs; `forward_trace` is the one checked stage by
/// stage. They must give the same logits, to the last bit, whatever `forward` skips.
#[test]
fn forward_gives_exactly_the_traced_logits() -> TestResult {
    let model = load_model()?;
    for case in load_cases()? {
        let traced = model.forward_trace(&case.ids)?;
        let plain = model.forward(&case.ids)?;
        assert_eq!(plain.shape, traced.logits.shape);
        assert_eq!(plain.data, traced.logits.data);
    }
    Ok(())
}

#[test]
fn logits_match_python() -> TestResult {
    let model = load_model()?;
    for case in load_cases()? {
        let trace = model.forward_trace(&case.ids)?;
        assert_close("norm", &trace.norm, &case.norm);
        assert_close("logits", &trace.logits, &case.logits);
    }
    Ok(())
}

#[test]
fn greedy_continuation_matches_python() -> TestResult {
    let model = load_model()?;
    for case in load_cases()? {
        let count = case.greedy.len() - case.ids.len();
        let continued = puck::generate::greedy(&model, &case.ids, count)?;
        assert_eq!(continued, case.greedy);
    }
    Ok(())
}
