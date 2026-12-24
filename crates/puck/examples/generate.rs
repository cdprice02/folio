//! Continue a prompt with a recorded run's model; the twin of `python -m folio.sample`.
//!
//! ```text
//! cargo run --release -p puck --example generate -- runs/<stamp> "ROMEO:" --tokens 200
//! ```
//!
//! The arguments are the run directory (`model.safetensors`, `config.json` and
//! the tokenizer's `vocab.json` or `merges.json`), an optional prompt, and the
//! same options as the Python sampler, with the same defaults:
//!
//! - `--tokens N`: the most tokens to add (default 100000, which the stop ends
//!   long before).
//! - `--temperature T`: below 1 favours likely tokens, above 1 flattens the
//!   odds, 0 is greedy (default 0.8).
//! - `--seed N`: the random draws (default 0).
//! - `--stop TEXT`: end the reply before this text (default a blank line).
//! - `--no-stop`: keep going until `--tokens`.
//!
//! At `--temperature 0` the reply is the same as Python's, token for token. At
//! any other temperature the two use different random numbers, so a seed gives
//! different text in each language. The reply prints as it is generated. The
//! forward pass is plain single-threaded loops, so it is slower than the
//! Python sampler, which uses optimized matrix routines.

use std::env;
use std::error::Error;
use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use puck::generate::{Rng, stream};
use puck::tokenizer::{TextStream, data_file, from_json};
use puck::weights::read_tensors;
use puck::{Config, Model};

const DEFAULT_PROMPT: &str = "ROMEO:\n";
const DEFAULT_TOKENS: usize = 100_000;
const DEFAULT_TEMPERATURE: f32 = 0.8;
const DEFAULT_STOP: &str = "\n\n";
const USAGE: &str = "usage: generate <run directory> [prompt] [--tokens N] [--temperature T] \
                     [--seed N] [--stop TEXT | --no-stop]";

/// What the command line asks for.
struct Options {
    directory: PathBuf,
    prompt: String,
    tokens: usize,
    temperature: f32,
    seed: u64,
    stop: Option<String>,
}

impl Options {
    fn parse(args: impl IntoIterator<Item = String>) -> Result<Self, Box<dyn Error>> {
        let mut args = args.into_iter();
        let mut positional = Vec::new();
        let mut options = Self {
            directory: PathBuf::new(),
            prompt: DEFAULT_PROMPT.to_owned(),
            tokens: DEFAULT_TOKENS,
            temperature: DEFAULT_TEMPERATURE,
            seed: 0,
            stop: Some(DEFAULT_STOP.to_owned()),
        };

        while let Some(arg) = args.next() {
            let mut value = |name: &str| args.next().ok_or_else(|| format!("{name} needs a value"));
            match arg.as_str() {
                "--tokens" => options.tokens = value("--tokens")?.parse()?,
                "--temperature" => options.temperature = value("--temperature")?.parse()?,
                "--seed" => options.seed = value("--seed")?.parse()?,
                "--stop" => options.stop = Some(value("--stop")?),
                "--no-stop" => options.stop = None,
                flag if flag.starts_with("--") => {
                    return Err(format!("unknown option {flag}").into());
                }
                _ => positional.push(arg),
            }
        }

        let mut positional = positional.into_iter();
        options.directory = positional.next().map(PathBuf::from).ok_or(USAGE)?;
        if let Some(prompt) = positional.next() {
            options.prompt = prompt;
        }
        if positional.next().is_some() {
            return Err(USAGE.into());
        }
        Ok(options)
    }
}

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
    let options = Options::parse(env::args().skip(1))?;
    let directory = &options.directory;

    let config_json = fs::read_to_string(directory.join("config.json"))?;
    let config = Config::from_json(&config_json)?;
    let tokenizer_json = fs::read_to_string(directory.join(data_file(&config_json)?))?;
    let tokenizer = from_json(&config_json, &tokenizer_json, config.vocab_size)?;
    let weights = fs::read(directory.join("model.safetensors"))?;
    if weights.starts_with(b"version https://git-lfs") {
        return Err("the weights are a Git LFS pointer; run `git lfs pull`".into());
    }
    let model = Model::new(config, read_tensors(&weights)?)?;

    let ids = tokenizer.encode(&options.prompt)?;
    let stop = match options.stop.as_deref() {
        Some(text) if !text.is_empty() => tokenizer.encode(text)?,
        _ => Vec::new(),
    };
    let mut rng = Rng::new(options.seed);

    let mut out = io::stdout().lock();
    write!(out, "{}", options.prompt)?;
    out.flush()?;
    let mut text = TextStream::new();
    stream(
        &model,
        &ids,
        options.tokens,
        options.temperature,
        &stop,
        &mut rng,
        &mut |id| {
            let shown = text.push(&tokenizer.token_bytes(id)?);
            // A closed pipe (`| head`) ends the reply quietly.
            if write!(out, "{shown}").and_then(|()| out.flush()).is_err() {
                std::process::exit(0);
            }
            Ok(())
        },
    )?;
    writeln!(out, "{}", text.finish())?;
    Ok(())
}
