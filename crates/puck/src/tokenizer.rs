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

#[cfg(test)]
mod tests {
    use super::*;

    fn vocabulary(tokens: &[&str]) -> Result<Vocabulary, Error> {
        Vocabulary::new(tokens.iter().map(|&t| t.to_owned()).collect())
    }

    #[test]
    fn ids_are_positions_in_the_list() -> Result<(), Error> {
        let vocabulary = vocabulary(&["a", "b", "c"])?;
        assert_eq!(vocabulary.encode("cab")?, [2, 0, 1]);
        assert_eq!(vocabulary.decode(&[2, 0, 1])?, "cab");
        assert_eq!(vocabulary.len(), 3);
        assert!(!vocabulary.is_empty());
        Ok(())
    }

    #[test]
    fn an_empty_vocabulary_is_empty_and_encodes_only_empty_text() -> Result<(), Error> {
        let vocabulary = vocabulary(&[])?;
        assert!(vocabulary.is_empty());
        assert_eq!(vocabulary.encode("")?, Vec::<usize>::new());
        assert!(matches!(vocabulary.encode("a"), Err(Error::UnknownCharacter(c)) if c == "a"));
        Ok(())
    }

    #[test]
    fn a_repeated_token_is_reported_by_name() {
        let result = vocabulary(&["a", "b", "a"]);
        assert!(matches!(result, Err(Error::DuplicateToken(token)) if token == "a"));
    }

    #[test]
    fn from_json_reads_a_list_of_strings() -> Result<(), Error> {
        let vocabulary = Vocabulary::from_json(r#"["x", "\n", "y"]"#)?;
        assert_eq!(vocabulary.encode("y\nx")?, [2, 1, 0]);
        Ok(())
    }

    #[test]
    fn from_json_rejects_anything_but_a_list_of_strings() {
        for json in ["", "[", r#"{"a": 0}"#, "[1, 2]", r#"["a", null]"#] {
            assert!(
                matches!(Vocabulary::from_json(json), Err(Error::Json(_))),
                "{json:?} should be a JSON error"
            );
        }
    }

    #[test]
    fn from_json_applies_the_duplicate_check() {
        let result = Vocabulary::from_json(r#"["a", "a"]"#);
        assert!(matches!(result, Err(Error::DuplicateToken(_))));
    }

    #[test]
    fn encode_reports_the_first_unknown_character() -> Result<(), Error> {
        let vocabulary = vocabulary(&["a", "b"])?;
        assert!(matches!(vocabulary.encode("abzq"), Err(Error::UnknownCharacter(c)) if c == "z"));
        Ok(())
    }

    #[test]
    fn multi_byte_characters_are_one_token_each() -> Result<(), Error> {
        let vocabulary = vocabulary(&["a", "\u{e9}", "\u{1f600}", "\n"])?;
        let ids = vocabulary.encode("a\u{e9}\u{1f600}\n")?;
        assert_eq!(ids, [0, 1, 2, 3]);
        assert_eq!(vocabulary.decode(&ids)?, "a\u{e9}\u{1f600}\n");

        let unknown = vocabulary.encode("\u{e8}");
        assert!(matches!(unknown, Err(Error::UnknownCharacter(c)) if c == "\u{e8}"));
        Ok(())
    }

    #[test]
    fn decode_reports_the_first_unknown_id() -> Result<(), Error> {
        let vocabulary = vocabulary(&["a", "b"])?;
        assert!(matches!(
            vocabulary.decode(&[0, 2, 9]),
            Err(Error::UnknownId(2))
        ));
        assert_eq!(vocabulary.decode(&[])?, "");
        Ok(())
    }

    #[test]
    fn the_fixture_vocabulary_round_trips_text_with_an_accent_and_a_newline() -> Result<(), Error> {
        let vocabulary = Vocabulary::from_json(include_str!("../tests/fixtures/tiny/vocab.json"))?;
        let ids = vocabulary.encode("ab\u{e9}\n")?;
        assert_eq!(ids, [2, 3, 10, 0]);
        assert_eq!(vocabulary.decode(&ids)?, "ab\u{e9}\n");
        assert!(vocabulary.encode("z").is_err());
        Ok(())
    }
}
