//! Checks a recorded run against Python, on the machine that has its weights.
//!
//! A run's weights live in Git LFS, which CI does not fetch, so these tests are
//! ignored by default and fail loudly when the weights are missing. After
//! `uv run python -m folio.parity.reference runs/<stamp>`, run
//! `cargo test -p puck -- --ignored recorded_run`.

mod common;

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use common::{TestResult, assert_close};
use puck::generate::greedy;
use puck::tokenizer::{data_file, from_json};
use puck::weights::read_tensors;
use puck::{Config, Model, Tokenizer};
use serde::Deserialize;

/// The same tolerance as the fixture.
const TOLERANCE: f32 = 1e-4;

#[derive(Deserialize)]
struct Case {
    prompt: String,
    ids: Vec<usize>,
    logits: Vec<Vec<f32>>,
    greedy: Vec<usize>,
    text: String,
}

struct Run {
    directory: PathBuf,
    model: Model,
    tokenizer: Box<dyn Tokenizer>,
    case: Case,
}

/// Every run that has a `reference.json`, loaded; an error if none does.
fn recorded_runs() -> Result<Vec<Run>, Box<dyn Error>> {
    let runs = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runs");
    let mut loaded = Vec::new();
    for entry in fs::read_dir(&runs)? {
        let directory = entry?.path();
        let reference = directory.join("reference.json");
        if !reference.is_file() {
            continue;
        }

        let weights = fs::read(directory.join("model.safetensors"))?;
        if weights.starts_with(b"version https://git-lfs") {
            return Err(format!(
                "{}: weights are an LFS pointer; run `git lfs pull`",
                directory.display()
            )
            .into());
        }
        let config_json = fs::read_to_string(directory.join("config.json"))?;
        let config = Config::from_json(&config_json)?;
        let tokenizer_json = fs::read_to_string(directory.join(data_file(&config_json)?))?;
        let tokenizer = from_json(&config_json, &tokenizer_json, config.vocab_size)?;
        let model = Model::new(config, read_tensors(&weights)?)?;
        let case = serde_json::from_str(&fs::read_to_string(reference)?)?;
        loaded.push(Run {
            directory,
            model,
            tokenizer,
            case,
        });
    }

    if loaded.is_empty() {
        return Err(
            "no run has a reference.json; run `uv run python -m folio.parity.reference runs/<stamp>`"
                .into(),
        );
    }
    Ok(loaded)
}

#[test]
#[ignore = "needs a run's LFS weights; see the module docs"]
fn recorded_run_encodes_the_prompt_like_python() -> TestResult {
    for run in recorded_runs()? {
        let ids = run.tokenizer.encode(&run.case.prompt)?;
        assert_eq!(ids, run.case.ids, "{}", run.directory.display());
    }
    Ok(())
}

#[test]
#[ignore = "needs a run's LFS weights; see the module docs"]
fn recorded_run_logits_match_python() -> TestResult {
    for run in recorded_runs()? {
        let logits = run.model.forward(&run.case.ids)?;
        assert_close(
            &run.directory.display().to_string(),
            &logits,
            &run.case.logits,
            TOLERANCE,
        );
    }
    Ok(())
}

#[test]
#[ignore = "needs a run's LFS weights; see the module docs"]
fn recorded_run_continues_the_prompt_like_python() -> TestResult {
    for run in recorded_runs()? {
        let count = run.case.greedy.len() - run.case.ids.len();
        let continued = greedy(&run.model, &run.case.ids, count)?;
        assert_eq!(continued, run.case.greedy, "{}", run.directory.display());
        assert_eq!(run.tokenizer.decode(&continued)?, run.case.text);
    }
    Ok(())
}
