//! Character tokenizer: a token's ID is its position in `vocab.json`.

use std::collections::HashMap;

use crate::error::Error;

/// The known tokens, in ID order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vocabulary {
    tokens: Vec<String>,
    by_token: HashMap<String, usize>,
}

impl Vocabulary {
    /// Build a vocabulary from tokens in ID order.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DuplicateToken`] if a token appears twice.
    pub fn new(tokens: Vec<String>) -> Result<Self, Error> {
        let mut by_token = HashMap::new();
        for (id, token) in tokens.iter().enumerate() {
            if by_token.insert(token.clone(), id).is_some() {
                return Err(Error::DuplicateToken(token.clone()));
            }
        }

        Ok(Self { tokens, by_token })
    }

    /// Parse the contents of a `vocab.json`, a JSON list of strings.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Json`] if `json` is not a list of strings.
    pub fn from_json(json: &str) -> Result<Self, Error> {
        let tokens: Vec<String> = serde_json::from_str(json)?;
        Self::new(tokens)
    }

    /// The number of tokens.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Whether the vocabulary holds no tokens.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// The ID of each character in `text`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownCharacter`] for a character outside the vocabulary.
    pub fn encode(&self, text: &str) -> Result<Vec<usize>, Error> {
        text.char_indices()
            .map(
                |(i, c)| match self.by_token.get(&text[i..i + c.len_utf8()]) {
                    Some(&id) => Ok(id),
                    None => Err(Error::UnknownCharacter(c.to_string())),
                },
            )
            .collect()
    }

    /// The text for a list of IDs.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownId`] for an ID outside the vocabulary.
    pub fn decode(&self, ids: &[usize]) -> Result<String, Error> {
        ids.iter()
            .map(|&id| {
                self.tokens
                    .get(id)
                    .map(String::as_str)
                    .ok_or(Error::UnknownId(id))
            })
            .collect()
    }
}
