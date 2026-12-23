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

/// The merges, in the order they were learned, and the bytes each token stands for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bpe {
    merges: Vec<(usize, usize)>,
    /// The bytes of every token, indexed by token ID. It follows from `merges`,
    /// and is kept whole so that decoding is one lookup per token.
    byte_table: Vec<Vec<u8>>,
}

#[derive(Deserialize)]
struct MergesFile {
    merges: Vec<(usize, usize)>,
}

impl Bpe {
    /// Build a tokenizer from merges in the order they were learned, and the
    /// table of the bytes each token stands for.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidMerge`] if a merge uses a token that is not
    /// defined before it.
    pub fn new(merges: Vec<(usize, usize)>) -> Result<Self, Error> {
        let mut byte_table: Vec<Vec<u8>> = (0..=u8::MAX).map(|i| vec![i]).collect();
        for (index, &(left, right)) in merges.iter().enumerate() {
            let known = BYTE_TOKENS + index;
            if left >= known || right >= known {
                return Err(Error::InvalidMerge { index, left, right });
            }
            let joined = [byte_table[left].as_slice(), byte_table[right].as_slice()].concat();
            byte_table.push(joined);
        }

        Ok(Self { merges, byte_table })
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

    /// The bytes that token `id` stands for.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownId`] for an ID outside the vocabulary.
    pub fn token_bytes(&self, id: usize) -> Result<&[u8], Error> {
        self.byte_table
            .get(id)
            .map(Vec::as_slice)
            .ok_or(Error::UnknownId(id))
    }

    /// The text for a list of IDs.
    ///
    /// The bytes of all the IDs are joined before they are read as UTF-8, since
    /// a token can end inside a multi-byte character.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownId`] for an ID outside the vocabulary, and
    /// [`Error::InvalidUtf8`] for IDs that end inside a multi-byte character.
    pub fn decode(&self, ids: &[usize]) -> Result<String, Error> {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(self.token_bytes(id)?);
        }
        Ok(String::from_utf8(bytes)?)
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
    fn decode_expands_merged_tokens() -> Result<(), Error> {
        let bpe = Bpe::new(vec![(97, 98), (256, 99)])?;
        assert_eq!(bpe.decode(&[257, 100])?, "abcd");
        assert_eq!(bpe.decode(&[])?, "");
        Ok(())
    }

    #[test]
    fn decode_reports_the_first_id_outside_the_vocabulary() -> Result<(), Error> {
        let bpe = Bpe::new(vec![(97, 98)])?;
        assert!(bpe.decode(&[97, 256]).is_ok());
        assert!(matches!(
            bpe.decode(&[97, 257, 999]),
            Err(Error::UnknownId(257))
        ));
        assert!(matches!(
            Bpe::new(vec![])?.decode(&[256]),
            Err(Error::UnknownId(256))
        ));
        Ok(())
    }

    #[test]
    fn a_token_stands_for_the_bytes_of_its_merges() -> Result<(), Error> {
        let bpe = Bpe::new(vec![(97, 98), (256, 99)])?;
        assert_eq!(bpe.token_bytes(97)?, b"a");
        assert_eq!(bpe.token_bytes(257)?, b"abc");
        assert!(matches!(bpe.token_bytes(258), Err(Error::UnknownId(258))));
        Ok(())
    }

    #[test]
    fn decode_reads_all_256_byte_tokens() -> Result<(), Error> {
        // 255 is the last byte, so it is a token that is not text, not an
        // unknown ID.
        let bpe = Bpe::new(vec![])?;
        assert_eq!(bpe.decode(&[0, 127])?, "\0\u{7f}");
        assert!(matches!(bpe.decode(&[255]), Err(Error::InvalidUtf8(_))));
        Ok(())
    }

    #[test]
    fn decode_joins_the_bytes_before_reading_them_as_text() -> Result<(), Error> {
        // Token 256 ends with the first byte of \u{e9}; token 169 finishes it.
        let bpe = Bpe::new(vec![(97, 195)])?;
        assert_eq!(bpe.decode(&[256, 169])?, "a\u{e9}");
        Ok(())
    }

    #[test]
    fn decode_rejects_a_character_cut_off_at_the_end() -> Result<(), Error> {
        let bpe = Bpe::new(vec![])?;
        assert_eq!(bpe.decode(&[195, 169])?, "\u{e9}");
        assert!(matches!(bpe.decode(&[195]), Err(Error::InvalidUtf8(_))));
        Ok(())
    }

    #[test]
    #[ignore = "implement Bpe::encode"]
    fn without_merges_text_is_its_utf8_bytes() -> Result<(), Error> {
        let bpe = Bpe::new(vec![])?;
        assert_eq!(bpe.encode("h\u{e9}"), [104, 195, 169]);
        Ok(())
    }

    #[test]
    #[ignore = "implement Bpe::encode"]
    fn merges_apply_in_the_order_they_were_learned() -> Result<(), Error> {
        assert_eq!(Bpe::new(vec![(97, 98), (256, 99)])?.encode("abc"), [257]);
        assert_eq!(Bpe::new(vec![(98, 99), (97, 98)])?.encode("abc"), [97, 256]);
        Ok(())
    }

    #[test]
    #[ignore = "implement Bpe::encode"]
    fn a_merge_does_not_cross_a_piece() -> Result<(), Error> {
        let bpe = Bpe::new(vec![(98, 32)])?;
        assert!(!bpe.encode("ab ba").contains(&256));
        Ok(())
    }

    #[test]
    #[ignore = "implement Bpe::encode"]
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
}
