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

#[cfg(test)]
mod tests {
    use super::*;

    const FIELDS: &str =
        r#""vocab_size": 11, "context_length": 8, "embed_dim": 8, "num_heads": 2, "num_layers": 2"#;

    #[test]
    fn from_json_reads_every_size() -> Result<(), Error> {
        let config = Config::from_json(include_str!("../tests/fixtures/tiny/config.json"))?;
        assert_eq!(
            config,
            Config {
                vocab_size: 11,
                context_length: 8,
                embed_dim: 8,
                num_heads: 2,
                num_layers: 2,
            }
        );
        Ok(())
    }

    #[test]
    fn from_json_ignores_keys_it_does_not_know() -> Result<(), Error> {
        let config = Config::from_json(&format!("{{{FIELDS}, \"dropout\": 0.1}}"))?;
        assert_eq!(config.num_layers, 2);
        Ok(())
    }

    #[test]
    fn from_json_rejects_a_missing_field() {
        let without_layers = FIELDS.replace(r#", "num_layers": 2"#, "");
        let result = Config::from_json(&format!("{{{without_layers}}}"));
        assert!(matches!(result, Err(Error::Json(_))));
    }

    #[test]
    fn from_json_rejects_a_size_that_is_not_a_whole_number() {
        for bad in ["-1", "2.5", r#""2""#, "null"] {
            let json = FIELDS.replace(r#""num_heads": 2"#, &format!(r#""num_heads": {bad}"#));
            assert!(
                matches!(
                    Config::from_json(&format!("{{{json}}}")),
                    Err(Error::Json(_))
                ),
                "num_heads {bad} should be a JSON error"
            );
        }
    }

    #[test]
    fn from_json_rejects_text_that_is_not_an_object() {
        assert!(matches!(Config::from_json("[]"), Err(Error::Json(_))));
        assert!(matches!(Config::from_json(""), Err(Error::Json(_))));
    }
}
