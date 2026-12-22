//! Byte-pair encoding: encode and decode text with merges learned in Python.
//!
//! Tokens 0 to 255 are the bytes of UTF-8 text, so any text encodes. Merge `i`
//! joins two earlier tokens into token `256 + i`. The merges come from
//! `merges.json` written by `folio.bpe`, and encoding must give the same IDs as
//! the Python side on every input, including how text is split into pieces.

use serde::Deserialize;

use crate::error::Error;

/// How many tokens are single bytes.
pub const BYTE_TOKENS: usize = 256;

/// Split `text` into the pieces that merges may not cross.
///
/// TODO(owner): port `folio.bpe.pretokenize`, whose docstring is the rule. It
/// works on bytes: ASCII letters, digits, spaces and newlines have their kinds,
/// an apostrophe beside a letter is a letter, and every other byte, including
/// each byte of 128 or more, is punctuation. Cut points must match Python's
/// exactly, and since every cut falls between two kinds, never inside a
/// multi-byte character. The fixture in `tests/fixtures/bpe` checks it.
#[must_use]
pub fn pretokenize(_text: &str) -> Vec<&str> {
    todo!("split into pieces, as folio.bpe.pretokenize does")
}

/// The merges, in the order they were learned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bpe {
    merges: Vec<(usize, usize)>,
}

#[derive(Deserialize)]
struct MergesFile {
    merges: Vec<(usize, usize)>,
}

impl Bpe {
    /// Build a tokenizer from merges in the order they were learned.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidMerge`] if a merge uses a token that is not
    /// defined before it.
    pub fn new(merges: Vec<(usize, usize)>) -> Result<Self, Error> {
        for (index, &(left, right)) in merges.iter().enumerate() {
            let known = BYTE_TOKENS + index;
            if left >= known || right >= known {
                return Err(Error::InvalidMerge { index, left, right });
            }
        }

        Ok(Self { merges })
    }

    /// Parse the contents of a `merges.json`, `{"merges": [[left, right], ...]}`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Json`] if `json` does not have that shape, and
    /// [`Error::InvalidMerge`] under the same rule as [`Bpe::new`].
    pub fn from_json(json: &str) -> Result<Self, Error> {
        let file: MergesFile = serde_json::from_str(json)?;
        Self::new(file.merges)
    }

    /// The number of tokens: 256 bytes plus one per merge.
    #[must_use]
    pub const fn len(&self) -> usize {
        BYTE_TOKENS + self.merges.len()
    }

    /// Whether there are no tokens; never true, as the bytes are always there.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// The token IDs for `text`.
    ///
    /// TODO(owner): split `text` with [`pretokenize`], turn each piece into
    /// its UTF-8 bytes, then repeatedly apply the merge that was learned
    /// earliest among the pairs present, until none applies. `folio.bpe`
    /// keeps each distinct piece's result, since pieces repeat constantly.
    #[must_use]
    pub fn encode(&self, _text: &str) -> Vec<usize> {
        todo!("encode with the merges, as folio.bpe.encode does")
    }

    /// The text for a list of IDs.
    ///
    /// TODO(owner): expand each ID into its bytes and decode them as UTF-8.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownId`] for an ID outside the vocabulary.
    pub fn decode(&self, _ids: &[usize]) -> Result<String, Error> {
        todo!("decode the bytes, as folio.bpe.decode does")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_vocabulary_is_the_bytes_plus_one_token_per_merge() -> Result<(), Error> {
        assert_eq!(Bpe::new(vec![])?.len(), 256);
        assert_eq!(Bpe::new(vec![(97, 98), (256, 99)])?.len(), 258);
        assert!(!Bpe::new(vec![])?.is_empty());
        Ok(())
    }

    #[test]
    fn a_merge_may_only_use_tokens_defined_before_it() {
        let result = Bpe::new(vec![(0, 1), (0, 258)]);
        assert!(matches!(
            result,
            Err(Error::InvalidMerge {
                index: 1,
                left: 0,
                right: 258
            })
        ));
    }

    #[test]
    fn from_json_reads_the_merges_file() -> Result<(), Error> {
        let bpe = Bpe::from_json(r#"{"merges": [[97, 98], [256, 99]]}"#)?;
        assert_eq!(bpe.len(), 258);
        Ok(())
    }

    #[test]
    fn from_json_rejects_anything_else() {
        for json in [
            "",
            "[]",
            r#"{"merges": 3}"#,
            r#"{"merges": [[1]]}"#,
            r#"{"merges": [[-1, 2]]}"#,
        ] {
            assert!(
                matches!(Bpe::from_json(json), Err(Error::Json(_))),
                "{json:?} should be a JSON error"
            );
        }
    }

    #[test]
    fn from_json_applies_the_merge_check() {
        let result = Bpe::from_json(r#"{"merges": [[0, 256]]}"#);
        assert!(matches!(result, Err(Error::InvalidMerge { index: 0, .. })));
    }

    #[test]
    #[ignore = "implement Bpe::encode and Bpe::decode"]
    fn without_merges_text_is_its_utf8_bytes() -> Result<(), Error> {
        let bpe = Bpe::new(vec![])?;
        assert_eq!(bpe.encode("h\u{e9}"), [104, 195, 169]);
        Ok(())
    }

    #[test]
    #[ignore = "implement Bpe::encode and Bpe::decode"]
    fn merges_apply_in_the_order_they_were_learned() -> Result<(), Error> {
        assert_eq!(Bpe::new(vec![(97, 98), (256, 99)])?.encode("abc"), [257]);
        assert_eq!(Bpe::new(vec![(98, 99), (97, 98)])?.encode("abc"), [97, 256]);
        Ok(())
    }

    #[test]
    #[ignore = "implement Bpe::encode and Bpe::decode"]
    fn a_merge_does_not_cross_a_piece() -> Result<(), Error> {
        let bpe = Bpe::new(vec![(98, 32)])?;
        assert!(!bpe.encode("ab ba").contains(&256));
        Ok(())
    }

    #[test]
    #[ignore = "implement Bpe::encode and Bpe::decode"]
    fn any_text_round_trips() -> Result<(), Error> {
        let bpe = Bpe::new(vec![(97, 98), (256, 99)])?;
        for text in [
            "",
            "abc abc",
            "ROMEO:\n\nO, caf\u{e9}.",
            "\u{2603} \u{1f600}",
            "\0\t\r\n  x",
        ] {
            assert_eq!(bpe.decode(&bpe.encode(text))?, text);
        }
        Ok(())
    }

    #[test]
    #[ignore = "implement Bpe::encode and Bpe::decode"]
    fn decoding_rejects_an_id_outside_the_vocabulary() -> Result<(), Error> {
        let bpe = Bpe::new(vec![(97, 98)])?;
        assert!(matches!(bpe.decode(&[300]), Err(Error::UnknownId(300))));
        Ok(())
    }
}
