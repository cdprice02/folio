//! Checks the forward pass against Python's outputs for the tiny fixture.
//!
//! `uv run python -m folio.fixture` regenerates the fixture. Each test is
//! ignored until the code it covers exists: remove its `ignore` as you go.

use std::error::Error;
use std::fs;
use std::path::PathBuf;

use puck::weights::read_tensors;
use puck::{Config, Model, Tensor, Vocabulary};
use serde::Deserialize;

type TestResult = Result<(), Box<dyn Error>>;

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

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tiny")
        .join(name)
}

fn load_model() -> Result<Model, Box<dyn Error>> {
    let config = Config::from_json(&fs::read_to_string(fixture("config.json"))?)?;
    let tensors = read_tensors(&fs::read(fixture("model.safetensors"))?)?;
    Ok(Model::new(config, tensors)?)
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
#[ignore = "implement Vocabulary"]
fn vocabulary_round_trips_non_ascii_text() -> TestResult {
    let vocabulary = Vocabulary::from_json(&fs::read_to_string(fixture("vocab.json"))?)?;
    let ids = vocabulary.encode("ab\u{e9}\n")?;
    assert_eq!(ids, [2, 3, 10, 0]);
    assert_eq!(vocabulary.decode(&ids)?, "ab\u{e9}\n");
    assert!(vocabulary.encode("z").is_err());
    Ok(())
}

#[test]
fn read_tensors_reads_every_fixture_tensor() -> TestResult {
    let tensors = read_tensors(&fs::read(fixture("model.safetensors"))?)?;

    // layers * (3 * heads + 10) + 6
    assert_eq!(tensors.len(), 38);
    let table = tensors.get("token_table.weight").ok_or("missing")?;
    assert_eq!(table.shape, [11, 8]);
    assert_eq!(table.data.len(), 88);
    // Values printed by `safetensors.torch.load_file` in Python.
    assert!((table.data[0] - -1.125_839_8).abs() < 1e-7);
    let bias = tensors.get("blocks.1.norm2.bias").ok_or("missing")?;
    assert!((bias.data[7] - 0.148_755_4).abs() < 1e-7);
    Ok(())
}

#[test]
fn read_tensors_rejects_a_file_that_is_not_safetensors() {
    assert!(read_tensors(b"not a safetensors file").is_err());
}

#[test]
fn every_weight_is_present_with_the_right_shape() -> TestResult {
    load_model()?;
    Ok(())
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

#[test]
fn input_longer_than_the_context_is_an_error() -> TestResult {
    let model = load_model()?;
    let too_long = vec![0; model.config().context_length + 1];
    assert!(model.forward(&too_long).is_err());
    Ok(())
}
