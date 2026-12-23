//! Tokenizers: how text becomes token IDs and back.
//!
//! [`Tokenizer`] is what the model's caller sees; [`CharacterTokenizer`] and
//! [`BytePairTokenizer`] are the two ways to build one. The `"tokenizer"` key of
//! a run's `config.json` says which, and [`data_file`] and [`from_json`] turn
//! that into a tokenizer, mirroring `folio.export.load` on the Python side. Both
//! work on file contents, never paths, like the rest of the crate.

use std::collections::HashMap;

use serde::Deserialize;

use crate::bpe::BytePairTokenizer;
use crate::error::Error;

/// A way to turn text into token IDs and back.
///
/// Callers hold a `Box<dyn Tokenizer>` from [`from_json`], so they need not know
/// which kind a run was trained with.
pub trait Tokenizer {
    /// The token IDs for `text`.
    ///
    /// # Errors
    ///
    /// Returns an error if `text` cannot be encoded, such as a character the
    /// vocabulary of a [`CharacterTokenizer`] does not contain. A
    /// [`BytePairTokenizer`] encodes any text.
    fn encode(&self, text: &str) -> Result<Vec<usize>, Error>;

    /// The text for a list of token IDs.
    ///
    /// # Errors
    ///
    /// Returns an error for an ID outside the vocabulary, and for byte-level
    /// tokens whose bytes are not valid UTF-8.
    fn decode(&self, ids: &[usize]) -> Result<String, Error>;

    /// The text for a list of token IDs, with bytes that are not valid UTF-8
    /// shown as the replacement character (U+FFFD).
    ///
    /// This is for showing a model's output, which can stop inside a multi-byte
    /// character. A tokenizer whose tokens are whole characters has nothing to
    /// replace, so by default this is [`Tokenizer::decode`].
    ///
    /// # Errors
    ///
    /// Returns an error for an ID outside the vocabulary.
    fn decode_lossy(&self, ids: &[usize]) -> Result<String, Error> {
        self.decode(ids)
    }

    /// The number of tokens, which a model's `vocab_size` must equal.
    fn len(&self) -> usize;

    /// Whether the tokenizer has no tokens.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The known characters, in ID order: the data behind a [`CharacterTokenizer`].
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

    /// The ID of `token`, or `None` if it is not in the vocabulary.
    #[must_use]
    pub fn id(&self, token: &str) -> Option<usize> {
        self.by_token.get(token).copied()
    }

    /// The token with this ID, or `None` if the ID is outside the vocabulary.
    #[must_use]
    pub fn token(&self, id: usize) -> Option<&str> {
        self.tokens.get(id).map(String::as_str)
    }
}

/// A tokenizer with one token per character, whose IDs are positions in a
/// [`Vocabulary`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CharacterTokenizer {
    vocabulary: Vocabulary,
}

impl CharacterTokenizer {
    /// A tokenizer over the characters of `vocabulary`.
    #[must_use]
    pub const fn new(vocabulary: Vocabulary) -> Self {
        Self { vocabulary }
    }
}

impl Tokenizer for CharacterTokenizer {
    /// The ID of each character in `text`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownCharacter`] for a character outside the vocabulary.
    fn encode(&self, text: &str) -> Result<Vec<usize>, Error> {
        text.char_indices()
            .map(|(i, c)| {
                self.vocabulary
                    .id(&text[i..i + c.len_utf8()])
                    .ok_or_else(|| Error::UnknownCharacter(c.to_string()))
            })
            .collect()
    }

    /// The text for a list of IDs.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownId`] for an ID outside the vocabulary.
    fn decode(&self, ids: &[usize]) -> Result<String, Error> {
        ids.iter()
            .map(|&id| self.vocabulary.token(id).ok_or(Error::UnknownId(id)))
            .collect()
    }

    fn len(&self) -> usize {
        self.vocabulary.len()
    }
}

/// The one key of a `config.json` that picks the tokenizer.
#[derive(Deserialize)]
struct Key {
    /// Missing in exports that predate byte-pair encoding, which are all `"char"`.
    #[serde(default = "default_kind")]
    tokenizer: String,
}

fn default_kind() -> String {
    "char".to_owned()
}

/// The kinds of tokenizer a run can be exported with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Character,
    BytePair,
}

impl Kind {
    fn from_config_json(config_json: &str) -> Result<Self, Error> {
        let key: Key = serde_json::from_str(config_json)?;
        match key.tokenizer.as_str() {
            "char" => Ok(Self::Character),
            "bpe" => Ok(Self::BytePair),
            other => Err(Error::UnknownTokenizer(other.to_owned())),
        }
    }
}

/// The file in a run directory that holds the tokenizer `config_json` names:
/// `vocab.json` for `"char"` and `merges.json` for `"bpe"`.
///
/// # Errors
///
/// Returns [`Error::Json`] if `config_json` does not parse, and
/// [`Error::UnknownTokenizer`] for a kind other than `"char"` or `"bpe"`.
pub fn data_file(config_json: &str) -> Result<&'static str, Error> {
    Ok(match Kind::from_config_json(config_json)? {
        Kind::Character => "vocab.json",
        Kind::BytePair => "merges.json",
    })
}

/// The tokenizer a run was exported with, from its `config.json` and the
/// contents of the file [`data_file`] names.
///
/// `vocab_size` is the model's. It is checked so that a tokenizer cannot be
/// paired with weights it was not trained for.
///
/// # Errors
///
/// Returns the errors of [`data_file`], [`Error::Json`] or a more specific one
/// if `data_json` is not valid for that kind, and [`Error::VocabularyMismatch`]
/// if the tokenizer's size is not `vocab_size`.
pub fn from_json(
    config_json: &str,
    data_json: &str,
    vocab_size: usize,
) -> Result<Box<dyn Tokenizer>, Error> {
    let tokenizer: Box<dyn Tokenizer> = match Kind::from_config_json(config_json)? {
        Kind::Character => Box::new(CharacterTokenizer::new(Vocabulary::from_json(data_json)?)),
        Kind::BytePair => Box::new(BytePairTokenizer::from_json(data_json)?),
    };

    if tokenizer.len() != vocab_size {
        return Err(Error::VocabularyMismatch {
            tokenizer: tokenizer.len(),
            model: vocab_size,
        });
    }
    Ok(tokenizer)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE_CONFIG: &str = include_str!("../tests/fixtures/tiny/config.json");
    const FIXTURE_VOCABULARY: &str = include_str!("../tests/fixtures/tiny/vocab.json");

    fn vocabulary(tokens: &[&str]) -> Result<Vocabulary, Error> {
        Vocabulary::new(tokens.iter().map(|&t| t.to_owned()).collect())
    }

    fn characters(tokens: &[&str]) -> Result<CharacterTokenizer, Error> {
        Ok(CharacterTokenizer::new(vocabulary(tokens)?))
    }

    #[test]
    fn ids_are_positions_in_the_list() -> Result<(), Error> {
        let tokenizer = characters(&["a", "b", "c"])?;
        assert_eq!(tokenizer.encode("cab")?, [2, 0, 1]);
        assert_eq!(tokenizer.decode(&[2, 0, 1])?, "cab");
        assert_eq!(tokenizer.len(), 3);
        assert!(!tokenizer.is_empty());
        Ok(())
    }

    #[test]
    fn a_vocabulary_looks_tokens_up_both_ways() -> Result<(), Error> {
        let vocabulary = vocabulary(&["a", "\u{e9}"])?;
        assert_eq!(vocabulary.id("\u{e9}"), Some(1));
        assert_eq!(vocabulary.id("z"), None);
        assert_eq!(vocabulary.token(0), Some("a"));
        assert_eq!(vocabulary.token(2), None);
        assert_eq!(vocabulary.len(), 2);
        assert!(!vocabulary.is_empty());
        Ok(())
    }

    #[test]
    fn an_empty_vocabulary_is_empty_and_encodes_only_empty_text() -> Result<(), Error> {
        let tokenizer = characters(&[])?;
        assert!(tokenizer.is_empty());
        assert!(tokenizer.vocabulary.is_empty());
        assert_eq!(tokenizer.encode("")?, Vec::<usize>::new());
        assert!(matches!(tokenizer.encode("a"), Err(Error::UnknownCharacter(c)) if c == "a"));
        Ok(())
    }

    #[test]
    fn a_repeated_token_is_reported_by_name() {
        let result = vocabulary(&["a", "b", "a"]);
        assert!(matches!(result, Err(Error::DuplicateToken(token)) if token == "a"));
    }

    #[test]
    fn from_json_reads_a_list_of_strings() -> Result<(), Error> {
        let tokenizer = CharacterTokenizer::new(Vocabulary::from_json(r#"["x", "\n", "y"]"#)?);
        assert_eq!(tokenizer.encode("y\nx")?, [2, 1, 0]);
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
        let tokenizer = characters(&["a", "b"])?;
        assert!(matches!(tokenizer.encode("abzq"), Err(Error::UnknownCharacter(c)) if c == "z"));
        Ok(())
    }

    #[test]
    fn multi_byte_characters_are_one_token_each() -> Result<(), Error> {
        let tokenizer = characters(&["a", "\u{e9}", "\u{1f600}", "\n"])?;
        let ids = tokenizer.encode("a\u{e9}\u{1f600}\n")?;
        assert_eq!(ids, [0, 1, 2, 3]);
        assert_eq!(tokenizer.decode(&ids)?, "a\u{e9}\u{1f600}\n");

        let unknown = tokenizer.encode("\u{e8}");
        assert!(matches!(unknown, Err(Error::UnknownCharacter(c)) if c == "\u{e8}"));
        Ok(())
    }

    #[test]
    fn decode_reports_the_first_unknown_id() -> Result<(), Error> {
        let tokenizer = characters(&["a", "b"])?;
        assert!(matches!(
            tokenizer.decode(&[0, 2, 9]),
            Err(Error::UnknownId(2))
        ));
        assert_eq!(tokenizer.decode(&[])?, "");
        Ok(())
    }

    #[test]
    fn characters_decode_the_same_lossily() -> Result<(), Error> {
        let tokenizer = characters(&["a", "\u{e9}"])?;
        assert_eq!(tokenizer.decode_lossy(&[0, 1])?, "a\u{e9}");
        assert!(matches!(
            tokenizer.decode_lossy(&[5]),
            Err(Error::UnknownId(5))
        ));
        Ok(())
    }

    #[test]
    fn the_kind_picks_the_file() -> Result<(), Error> {
        assert_eq!(data_file(FIXTURE_CONFIG)?, "vocab.json");
        assert_eq!(data_file(r#"{"tokenizer": "char"}"#)?, "vocab.json");
        assert_eq!(data_file(r#"{"tokenizer": "bpe"}"#)?, "merges.json");
        Ok(())
    }

    #[test]
    fn a_missing_kind_is_characters() -> Result<(), Error> {
        assert_eq!(data_file("{}")?, "vocab.json");
        let tokenizer = from_json("{}", r#"["a", "b"]"#, 2)?;
        assert_eq!(tokenizer.encode("ba")?, [1, 0]);
        Ok(())
    }

    #[test]
    fn an_unknown_kind_is_named() {
        let config = r#"{"tokenizer": "wordpiece"}"#;
        assert!(
            matches!(data_file(config), Err(Error::UnknownTokenizer(kind)) if kind == "wordpiece")
        );
        assert!(matches!(
            from_json(config, "[]", 0),
            Err(Error::UnknownTokenizer(_))
        ));
    }

    #[test]
    fn a_config_that_is_not_json_is_a_json_error() {
        assert!(matches!(data_file("["), Err(Error::Json(_))));
        assert!(matches!(from_json("", "[]", 0), Err(Error::Json(_))));
    }

    #[test]
    fn from_json_builds_the_character_tokenizer_of_the_fixture() -> Result<(), Error> {
        let tokenizer = from_json(FIXTURE_CONFIG, FIXTURE_VOCABULARY, 11)?;
        let ids = tokenizer.encode("ab\u{e9}\n")?;
        assert_eq!(ids, [2, 3, 10, 0]);
        assert_eq!(tokenizer.decode(&ids)?, "ab\u{e9}\n");
        assert_eq!(tokenizer.len(), 11);
        assert!(tokenizer.encode("z").is_err());
        Ok(())
    }

    #[test]
    fn from_json_builds_a_byte_pair_tokenizer_from_merges() -> Result<(), Error> {
        let config = r#"{"tokenizer": "bpe"}"#;
        let tokenizer = from_json(config, r#"{"merges": [[97, 98]]}"#, 257)?;
        assert_eq!(tokenizer.encode("ab")?, [256]);
        assert_eq!(tokenizer.decode(&[256, 99])?, "abc");
        assert_eq!(tokenizer.len(), 257);
        Ok(())
    }

    #[test]
    fn data_that_does_not_fit_the_kind_is_an_error() {
        let bpe = r#"{"tokenizer": "bpe"}"#;
        assert!(matches!(
            from_json(bpe, FIXTURE_VOCABULARY, 11),
            Err(Error::Json(_))
        ));
        assert!(matches!(
            from_json(bpe, r#"{"merges": [[0, 256]]}"#, 257),
            Err(Error::InvalidMerge { .. })
        ));
        assert!(matches!(
            from_json(FIXTURE_CONFIG, r#"{"merges": []}"#, 11),
            Err(Error::Json(_))
        ));
    }

    #[test]
    fn a_tokenizer_of_another_size_than_the_model_is_rejected() {
        let result = from_json(FIXTURE_CONFIG, FIXTURE_VOCABULARY, 12);
        assert!(matches!(
            result,
            Err(Error::VocabularyMismatch {
                tokenizer: 11,
                model: 12
            })
        ));
    }
}
