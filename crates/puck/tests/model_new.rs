//! How `Model::new` reports weights that do not fit the config.
//!
//! Each test starts from the tiny fixture and breaks one thing. They are
//! ignored until `Model::new` exists: remove each `ignore` as you go.

use std::collections::HashMap;
use std::error::Error as StdError;
use std::fs;
use std::path::PathBuf;

use puck::weights::read_tensors;
use puck::{Config, Error, Model, Tensor};

type TestResult = Result<(), Box<dyn StdError>>;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tiny")
        .join(name)
}

/// The fixture's config (11 tokens, context 8, width 8, 2 heads, 2 layers)
/// and its 38 tensors.
fn parts() -> Result<(Config, HashMap<String, Tensor>), Box<dyn StdError>> {
    let config = Config::from_json(&fs::read_to_string(fixture("config.json"))?)?;
    let tensors = read_tensors(&fs::read(fixture("model.safetensors"))?)?;
    Ok((config, tensors))
}

#[test]
fn new_accepts_the_fixture() -> TestResult {
    let (config, tensors) = parts()?;
    Model::new(config, tensors)?;
    Ok(())
}

#[test]
fn new_reports_a_missing_tensor() -> TestResult {
    let (config, mut tensors) = parts()?;
    tensors.remove("output.bias");
    let result = Model::new(config, tensors);
    assert!(matches!(result, Err(Error::MissingTensor(name)) if name == "output.bias"));
    Ok(())
}

#[test]
fn new_reports_a_wrong_shape() -> TestResult {
    let (config, mut tensors) = parts()?;
    // Transposed: the same 88 values, but (8, 11) instead of (11, 8).
    let table = tensors
        .get_mut("token_table.weight")
        .ok_or("fixture has no token_table.weight")?;
    table.shape = vec![8, 11];
    let result = Model::new(config, tensors);
    assert!(matches!(
        result,
        Err(Error::Shape { name, expected, found })
            if name == "token_table.weight" && expected == [11, 8] && found == [8, 11]
    ));
    Ok(())
}

#[test]
fn new_reports_a_tensor_the_config_does_not_account_for() -> TestResult {
    let (config, mut tensors) = parts()?;
    tensors.insert(
        "blocks.0.mystery".to_string(),
        Tensor {
            shape: vec![1],
            data: vec![0.0],
        },
    );
    let result = Model::new(config, tensors);
    assert!(matches!(result, Err(Error::UnexpectedTensor(name)) if name == "blocks.0.mystery"));
    Ok(())
}

#[test]
fn new_reports_weights_for_more_layers_than_the_config_has() -> TestResult {
    let (config, tensors) = parts()?;
    let config = Config {
        num_layers: 1,
        ..config
    };
    let result = Model::new(config, tensors);
    assert!(matches!(result, Err(Error::UnexpectedTensor(_))));
    Ok(())
}

#[test]
fn new_reports_a_config_with_more_layers_than_the_weights() -> TestResult {
    let (config, tensors) = parts()?;
    let config = Config {
        num_layers: 3,
        ..config
    };
    let result = Model::new(config, tensors);
    assert!(matches!(result, Err(Error::MissingTensor(name)) if name.starts_with("blocks.2.")));
    Ok(())
}

#[test]
fn new_rejects_a_config_that_cannot_describe_a_model() -> TestResult {
    let (config, tensors) = parts()?;
    // 8 does not divide by 3, and 0 heads would divide by zero.
    for num_heads in [3, 0] {
        let config = Config {
            num_heads,
            ..config.clone()
        };
        let result = Model::new(config, tensors.clone());
        assert!(
            matches!(result, Err(Error::InvalidConfig(_))),
            "num_heads {num_heads}"
        );
    }
    Ok(())
}

/// The recorded run's export, if Git LFS has fetched it (CI does not).
#[test]
fn new_accepts_the_recorded_run_when_its_weights_are_present() -> TestResult {
    let run = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../runs/20261217T011608Z");
    let bytes = fs::read(run.join("model.safetensors"))?;
    if bytes.starts_with(b"version https://git-lfs") {
        return Ok(());
    }
    let config = Config::from_json(&fs::read_to_string(run.join("config.json"))?)?;
    let tensors = read_tensors(&bytes)?;
    assert_eq!(tensors.len(), 94);
    Model::new(config, tensors)?;
    Ok(())
}
