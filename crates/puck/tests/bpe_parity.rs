//! Checks byte-pair encoding against Python's pieces and token ids.
//!
//! `uv run python -m folio.parity.bpe_fixture` regenerates the fixture. The
//! tests are ignored until `pretokenize`, `Bpe::encode` and `Bpe::decode` exist.

mod common;

use std::error::Error;
use std::fs;
use std::path::PathBuf;

use common::TestResult;
use puck::{Bpe, pretokenize};
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    text: String,
    pieces: Vec<String>,
    ids: Vec<usize>,
}

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

fn read_fixture() -> Result<String, Box<dyn Error>> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bpe/reference.json");
    Ok(fs::read_to_string(path)?)
}

fn load() -> Result<(Bpe, Vec<Case>), Box<dyn Error>> {
    let json = read_fixture()?;
    // The file is a merges file with the cases added, so it loads as one.
    let bpe = Bpe::from_json(&json)?;
    let reference: Reference = serde_json::from_str(&json)?;
    Ok((bpe, reference.cases))
}

#[test]
fn the_fixture_loads_as_a_vocabulary_of_512_tokens() -> TestResult {
    let (bpe, cases) = load()?;
    assert_eq!(bpe.len(), 512);
    assert!(cases.len() > 300);
    Ok(())
}

#[test]
#[ignore = "implement pretokenize"]
fn pieces_match_python() -> TestResult {
    let (_, cases) = load()?;
    for case in cases {
        assert_eq!(pretokenize(&case.text), case.pieces, "{:?}", case.text);
    }
    Ok(())
}

#[test]
#[ignore = "implement Bpe::encode"]
fn encoding_matches_python() -> TestResult {
    let (bpe, cases) = load()?;
    for case in cases {
        assert_eq!(bpe.encode(&case.text), case.ids, "{:?}", case.text);
    }
    Ok(())
}

#[test]
#[ignore = "implement Bpe::decode"]
fn decoding_gives_the_text_back() -> TestResult {
    let (bpe, cases) = load()?;
    for case in cases {
        assert_eq!(bpe.decode(&case.ids)?, case.text);
    }
    Ok(())
}
