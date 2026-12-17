//! The model's sizes, as written to `config.json` by `folio.export`.

use serde::Deserialize;

use crate::error::Error;

/// Sizes that determine the shape of every weight.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Config {
    /// The number of tokens in the vocabulary.
    pub vocab_size: usize,
    /// The longest input the model accepts.
    pub context_length: usize,
    /// The width of every position's vector.
    pub embed_dim: usize,
    /// The number of attention heads per block.
    pub num_heads: usize,
    /// The number of blocks.
    pub num_layers: usize,
}

impl Config {
    /// Parse the contents of a `config.json`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Json`] if `json` is not a valid config.
    pub fn from_json(json: &str) -> Result<Self, Error> {
        Ok(serde_json::from_str(json)?)
    }
}
