//! Loading the tiny fixture, shared by the integration tests.

// Each test crate includes this module but uses only some of the helpers.
#![allow(dead_code)]

use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::path::PathBuf;

use puck::weights::read_tensors;
use puck::{Config, Model, Tensor};

pub type TestResult = Result<(), Box<dyn Error>>;

/// A file of the fixture written by `folio.fixture`.
pub fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tiny")
        .join(name)
}

/// The fixture's config (11 tokens, context 8, width 8, 2 heads, 2 layers)
/// and its 38 tensors.
pub fn parts() -> Result<(Config, HashMap<String, Tensor>), Box<dyn Error>> {
    let config = Config::from_json(&fs::read_to_string(fixture("config.json"))?)?;
    let tensors = read_tensors(&fs::read(fixture("model.safetensors"))?)?;
    Ok((config, tensors))
}

pub fn model() -> Result<Model, Box<dyn Error>> {
    let (config, tensors) = parts()?;
    Ok(Model::new(config, tensors)?)
}
