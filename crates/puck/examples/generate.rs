//! Continue a prompt with a recorded run's model.
//!
//! ```text
//! cargo run --release -p puck --example generate -- runs/<stamp> "ROMEO:" 200
//! ```
//!
//! The arguments are the run directory (`model.safetensors`, `config.json` and
//! the tokenizer's `vocab.json` or `merges.json`), a prompt, and how many tokens to add; the last two default to
//! `ROMEO:` and 200. Decoding is greedy, so the same prompt gives the same reply.

use std::env;
use std::error::Error;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use puck::generate::greedy;
use puck::tokenizer::{data_file, from_json};
use puck::weights::read_tensors;
use puck::{Config, Model};

const DEFAULT_PROMPT: &str = "ROMEO:";
const DEFAULT_TOKENS: usize = 200;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let Some(directory) = args.next().map(PathBuf::from) else {
        return Err("usage: generate <run directory> [prompt] [tokens]".into());
    };
    let prompt = args.next().unwrap_or_else(|| DEFAULT_PROMPT.to_owned());
    let count = args
        .next()
        .map_or(Ok(DEFAULT_TOKENS), |text| text.parse())?;

    let config_json = fs::read_to_string(directory.join("config.json"))?;
    let config = Config::from_json(&config_json)?;
    let tokenizer_json = fs::read_to_string(directory.join(data_file(&config_json)?))?;
    let tokenizer = from_json(&config_json, &tokenizer_json, config.vocab_size)?;
    let weights = fs::read(directory.join("model.safetensors"))?;
    if weights.starts_with(b"version https://git-lfs") {
        return Err("the weights are a Git LFS pointer; run `git lfs pull`".into());
    }
    let model = Model::new(config, read_tensors(&weights)?)?;

    let ids = tokenizer.encode(&prompt)?;
    let reply = greedy(&model, &ids, count)?;
    println!("{}", tokenizer.decode_lossy(&reply)?);
    Ok(())
}
