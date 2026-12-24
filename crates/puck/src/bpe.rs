//! Byte-pair encoding: encode and decode text with merges learned in Python.
//!
//! Tokens 0 to 255 are the bytes of UTF-8 text, so any text encodes. Merge `i`
//! joins two earlier tokens into token `256 + i`. The merges come from
//! `merges.json` written by `folio.bpe`, and encoding must give the same IDs as
//! the Python side on every input, including how text is split into pieces.
//!
//! Encoding splits the text into pieces with [`pretokenize`], so no merge
//! crosses a piece, then merges each piece by rank: the pair learned earliest
//! goes first. Decoding joins the bytes of the tokens and reads them as UTF-8.

use std::collections::HashMap;

use serde::Deserialize;

use crate::error::Error;
use crate::tokenizer::Tokenizer;

/// How many tokens are single bytes.
pub const BYTE_TOKENS: usize = 256;

/// What a byte is, which decides where a piece starts and ends.
///
/// There is no apostrophe kind: `byte_kinds` decides on the spot whether one
/// is a letter or punctuation, from its neighbours' bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Letter,
    Digit,
    Punctuation,
    Space,
    Newline,
}

/// A maximal stretch of bytes of one kind, `text[start..end]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Run {
    kind: Kind,
    start: usize,
    end: usize,
}

/// The kind of each byte value, except the apostrophe, which depends on its
/// neighbours and so is left as punctuation here.
///
/// A table, not a `match` per byte, because this runs over every byte of the
/// text and the table lookup measured about four times faster.
const BYTE_KINDS: [Kind; 256] = {
    let mut kinds = [Kind::Punctuation; 256];
    let mut byte = 0u8;
    loop {
        kinds[byte as usize] = match byte {
            b'a'..=b'z' | b'A'..=b'Z' => Kind::Letter,
            b'0'..=b'9' => Kind::Digit,
            b' ' | b'\t' | b'\r' => Kind::Space,
            b'\n' => Kind::Newline,
            _ => Kind::Punctuation,
        };
        if byte == u8::MAX {
            break;
        }
        byte += 1;
    }
    kinds
};

/// The kind of every byte of `text`, so the result is as long as the text.
///
/// Letters, digits, spaces (space, tab, carriage return) and newlines are
/// ASCII, and every other byte, including each of 128 or more, is punctuation,
/// which keeps a multi-byte character in one run. An apostrophe is a letter if
/// the byte before or after it is an ASCII letter (`o'er`, `'tis`), and
/// punctuation otherwise. Those neighbours are judged by their raw bytes, not
/// their kinds, so `sir''` ends in one letter and one punctuation whichever way
/// the text is scanned. This is `folio.bpe._character_kinds`, and the two must
/// agree on every input.
fn byte_kinds(text: &str) -> Vec<Kind> {
    let bytes = text.as_bytes();
    bytes
        .iter()
        .enumerate()
        .map(|(i, &byte)| {
            if byte != b'\'' {
                return BYTE_KINDS[usize::from(byte)];
            }
            let before = i.checked_sub(1).and_then(|j| bytes.get(j));
            let after = bytes.get(i + 1);
            if before.is_some_and(u8::is_ascii_alphabetic)
                || after.is_some_and(u8::is_ascii_alphabetic)
            {
                Kind::Letter
            } else {
                Kind::Punctuation
            }
        })
        .collect()
}

/// Group neighbouring bytes of the same kind into runs that tile `kinds`.
///
/// Every run is maximal and non-empty, and each starts where the one before it
/// ends, so `kinds` is covered exactly once; empty `kinds` gives no runs. The
/// offsets are byte positions in the text the kinds came from. This is
/// `folio.bpe._runs`.
fn runs(kinds: &[Kind]) -> Vec<Run> {
    let mut runs = Vec::new();
    let mut i = 0;
    for chunk in kinds.chunk_by(Kind::eq) {
        runs.push(Run {
            kind: chunk[0],
            start: i,
            end: i + chunk.len(),
        });
        i += chunk.len();
    }
    runs
}

/// Split `text` into the pieces that merges may not cross.
///
/// A piece is a maximal run of one kind, except for spaces: spaces directly
/// before a newline run join it; otherwise the last space of a run joins the
/// run after it and any earlier spaces are a piece of their own; spaces at the
/// end of the text are a piece of their own. Pieces are never empty and join
/// back into `text`.
///
/// The kinds come from `byte_kinds` and the runs from `runs`. Every cut
/// falls between two kinds, so it is never inside a multi-byte character and
/// slicing `text` cannot panic. This is `folio.bpe.pretokenize`, and the two
/// must cut every text identically: the fixture in `tests/fixtures/bpe` checks
/// it.
#[must_use]
pub fn pretokenize(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut spaces: Option<Run> = None;

    for run in runs(&byte_kinds(text)) {
        if run.kind == Kind::Space {
            spaces = Some(run);
            continue;
        }

        let mut start = run.start;
        if let Some(waiting) = spaces.take() {
            if run.kind == Kind::Newline {
                start = waiting.start;
            } else {
                start = waiting.end - 1;
                if waiting.end - waiting.start > 1 {
                    pieces.push(&text[waiting.start..start]);
                }
            }
        }
        pieces.push(&text[start..run.end]);
    }
    if let Some(waiting) = spaces {
        pieces.push(&text[waiting.start..waiting.end]);
    }

    pieces
}

/// Replace each occurrence of `pair` in `tokens` with `new_id`.
///
/// The scan runs left to right and occurrences never overlap, so `[7, 7, 7]`
/// with the pair `(7, 7)` becomes `[new_id, 7]` and `[7, 7, 7, 7]` becomes
/// `[new_id, new_id]`. A token that is the second half of an occurrence is
/// consumed, so it cannot start another. Other tokens are copied unchanged, and
/// the result is never longer than `tokens`. This is `folio.bpe.merge_pair`.
fn merge_pair(tokens: &[usize], pair: (usize, usize), new_id: usize) -> Vec<usize> {
    let mut new = Vec::with_capacity(tokens.len());

    let mut i = 0;
    while i < tokens.len() {
        if i + 1 < tokens.len() && tokens[i] == pair.0 && tokens[i + 1] == pair.1 {
            new.push(new_id);
            i += 2;
        } else {
            new.push(tokens[i]);
            i += 1;
        }
    }

    new
}

/// A byte-pair tokenizer: the merges learned from a text, with two tables
/// derived from them so that encoding and decoding are lookups.
///
/// The tables follow from `merges`, so two tokenizers with the same merges are
/// equal and the tables cannot disagree with the merges.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BytePairTokenizer {
    /// The merges in the order they were learned; merge `i` makes token `256 + i`.
    merges: Vec<(usize, usize)>,
    /// The bytes of every token, indexed by token ID, so that decoding is one
    /// lookup per token.
    byte_table: Vec<Vec<u8>>,
    /// The rank of each merged pair: the position at which it was learned. A
    /// pair listed twice keeps its first position, since the first merge has
    /// already removed every occurrence, so the second can never apply.
    ranks: HashMap<(usize, usize), usize>,
}

#[derive(Deserialize)]
struct MergesFile {
    merges: Vec<(usize, usize)>,
}

impl BytePairTokenizer {
    /// Build a tokenizer from merges in the order they were learned, along
    /// with the rank of each pair and the bytes each token stands for.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidMerge`] if a merge uses a token that is not
    /// defined before it.
    pub fn new(merges: Vec<(usize, usize)>) -> Result<Self, Error> {
        let mut byte_table: Vec<Vec<u8>> = (0..=u8::MAX).map(|i| vec![i]).collect();
        let mut ranks = HashMap::new();
        for (index, &(left, right)) in merges.iter().enumerate() {
            let known = BYTE_TOKENS + index;
            if left >= known || right >= known {
                return Err(Error::InvalidMerge { index, left, right });
            }
            ranks.entry((left, right)).or_insert(index);
            let joined = [byte_table[left].as_slice(), byte_table[right].as_slice()].concat();
            byte_table.push(joined);
        }

        Ok(Self {
            merges,
            byte_table,
            ranks,
        })
    }

    /// Parse the contents of a `merges.json`, `{"merges": [[left, right], ...]}`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Json`] if `json` does not have that shape, and
    /// [`Error::InvalidMerge`] under the same rule as [`BytePairTokenizer::new`].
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
    /// Each piece that [`pretokenize`] cuts from `text` is encoded alone, so no
    /// merge crosses a piece, and the results are joined. Pieces repeat constantly
    /// (a corpus has far fewer distinct pieces than pieces), so each distinct
    /// piece is encoded once per call and its tokens are reused. Any text
    /// encodes, since every byte is a token, and the IDs match
    /// `folio.bpe.BytePairTokenizer.encode`.
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut ids = Vec::new();
        let mut cache: HashMap<&str, Vec<usize>> = HashMap::new();

        for piece in pretokenize(text) {
            let tokens = cache
                .entry(piece)
                .or_insert_with(|| self.encode_piece(piece));
            ids.extend_from_slice(tokens);
        }

        ids
    }

    /// The tokens of one piece: its UTF-8 bytes with the merges applied.
    ///
    /// Starting from one token per byte, this repeatedly finds the lowest-ranked
    /// pair among the adjacent tokens, that is, the one learned earliest, and
    /// replaces every occurrence of it with its merged token, until no adjacent
    /// pair is a merge. That is the same as applying every merge in the order
    /// it was learned: merge `j` joins only tokens below `256 + j`, so a later
    /// merge never creates a pair that an earlier one needs. It is
    /// `folio.bpe.BytePairTokenizer._encode_piece`.
    fn encode_piece(&self, piece: &str) -> Vec<usize> {
        let mut tokens: Vec<_> = piece.bytes().map(usize::from).collect();

        while let Some(&rank) = tokens
            .windows(2)
            .filter_map(|w| self.ranks.get(&(w[0], w[1])))
            .min()
        {
            tokens = merge_pair(tokens.as_slice(), self.merges[rank], BYTE_TOKENS + rank);
        }

        tokens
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
        Ok(String::from_utf8(self.join_bytes(ids)?)?)
    }

    /// The text for a list of IDs, with each run of bytes that is not valid
    /// UTF-8 shown as one replacement character (U+FFFD).
    ///
    /// A sampled sequence can stop inside a multi-byte character, so this is
    /// the decode for showing model output. It gives what Python's
    /// `decode_stream` gives for the same IDs.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownId`] for an ID outside the vocabulary.
    pub fn decode_lossy(&self, ids: &[usize]) -> Result<String, Error> {
        Ok(String::from_utf8_lossy(&self.join_bytes(ids)?).into_owned())
    }

    /// The bytes of all the IDs, in order.
    fn join_bytes(&self, ids: &[usize]) -> Result<Vec<u8>, Error> {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(self.token_bytes(id)?);
        }
        Ok(bytes)
    }
}

impl Tokenizer for BytePairTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<usize>, Error> {
        Ok(Self::encode(self, text))
    }

    fn decode(&self, ids: &[usize]) -> Result<String, Error> {
        Self::decode(self, ids)
    }

    fn decode_lossy(&self, ids: &[usize]) -> Result<String, Error> {
        Self::decode_lossy(self, ids)
    }

    fn token_bytes(&self, id: usize) -> Result<Vec<u8>, Error> {
        Self::token_bytes(self, id).map(<[u8]>::to_vec)
    }

    fn len(&self) -> usize {
        Self::len(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_vocabulary_is_the_bytes_plus_one_token_per_merge() -> Result<(), Error> {
        assert_eq!(BytePairTokenizer::new(vec![])?.len(), 256);
        assert_eq!(
            BytePairTokenizer::new(vec![(97, 98), (256, 99)])?.len(),
            258
        );
        assert!(!BytePairTokenizer::new(vec![])?.is_empty());
        Ok(())
    }

    #[test]
    fn a_merge_may_only_use_tokens_defined_before_it() {
        let result = BytePairTokenizer::new(vec![(0, 1), (0, 258)]);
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
        let bpe = BytePairTokenizer::from_json(r#"{"merges": [[97, 98], [256, 99]]}"#)?;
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
                matches!(BytePairTokenizer::from_json(json), Err(Error::Json(_))),
                "{json:?} should be a JSON error"
            );
        }
    }

    #[test]
    fn from_json_applies_the_merge_check() {
        let result = BytePairTokenizer::from_json(r#"{"merges": [[0, 256]]}"#);
        assert!(matches!(result, Err(Error::InvalidMerge { index: 0, .. })));
    }

    #[test]
    fn decode_expands_merged_tokens() -> Result<(), Error> {
        let bpe = BytePairTokenizer::new(vec![(97, 98), (256, 99)])?;
        assert_eq!(bpe.decode(&[257, 100])?, "abcd");
        assert_eq!(bpe.decode(&[])?, "");
        Ok(())
    }

    #[test]
    fn decode_reports_the_first_id_outside_the_vocabulary() -> Result<(), Error> {
        let bpe = BytePairTokenizer::new(vec![(97, 98)])?;
        assert!(bpe.decode(&[97, 256]).is_ok());
        assert!(matches!(
            bpe.decode(&[97, 257, 999]),
            Err(Error::UnknownId(257))
        ));
        assert!(matches!(
            BytePairTokenizer::new(vec![])?.decode(&[256]),
            Err(Error::UnknownId(256))
        ));
        Ok(())
    }

    #[test]
    fn a_token_stands_for_the_bytes_of_its_merges() -> Result<(), Error> {
        let bpe = BytePairTokenizer::new(vec![(97, 98), (256, 99)])?;
        assert_eq!(bpe.token_bytes(97)?, b"a");
        assert_eq!(bpe.token_bytes(257)?, b"abc");
        assert!(matches!(bpe.token_bytes(258), Err(Error::UnknownId(258))));
        Ok(())
    }

    #[test]
    fn decode_reads_all_256_byte_tokens() -> Result<(), Error> {
        // 255 is the last byte, so it is a token that is not text, not an
        // unknown ID.
        let bpe = BytePairTokenizer::new(vec![])?;
        assert_eq!(bpe.decode(&[0, 127])?, "\0\u{7f}");
        assert!(matches!(bpe.decode(&[255]), Err(Error::InvalidUtf8(_))));
        Ok(())
    }

    #[test]
    fn decode_joins_the_bytes_before_reading_them_as_text() -> Result<(), Error> {
        // Token 256 ends with the first byte of \u{e9}; token 169 finishes it.
        let bpe = BytePairTokenizer::new(vec![(97, 195)])?;
        assert_eq!(bpe.decode(&[256, 169])?, "a\u{e9}");
        Ok(())
    }

    #[test]
    fn decode_rejects_a_character_cut_off_at_the_end() -> Result<(), Error> {
        let bpe = BytePairTokenizer::new(vec![])?;
        assert_eq!(bpe.decode(&[195, 169])?, "\u{e9}");
        assert!(matches!(bpe.decode(&[195]), Err(Error::InvalidUtf8(_))));
        Ok(())
    }

    #[test]
    fn merge_pair_replaces_each_occurrence_from_the_left() {
        assert_eq!(merge_pair(&[7, 7, 7], (7, 7), 9), [9, 7]);
        assert_eq!(merge_pair(&[7, 7, 7, 7], (7, 7), 9), [9, 9]);
        assert_eq!(merge_pair(&[1, 2, 1, 2], (1, 2), 9), [9, 9]);
        assert_eq!(merge_pair(&[3, 1, 2, 4], (1, 2), 9), [3, 9, 4]);
    }

    #[test]
    fn merge_pair_leaves_other_tokens_alone() {
        assert_eq!(merge_pair(&[], (1, 2), 9), Vec::<usize>::new());
        assert_eq!(merge_pair(&[3, 4], (1, 2), 9), [3, 4]);
        assert_eq!(merge_pair(&[2, 1], (1, 2), 9), [2, 1]);
        assert_eq!(merge_pair(&[1], (1, 2), 9), [1]);
    }

    #[test]
    fn lossy_decoding_replaces_a_cut_off_character() -> Result<(), Error> {
        // Token 256 is "a" followed by the first byte of "\u{e9}" (0xC3, 0xA9).
        let bpe = BytePairTokenizer::new(vec![(97, 195)])?;
        assert!(matches!(bpe.decode(&[256]), Err(Error::InvalidUtf8(_))));
        assert_eq!(bpe.decode_lossy(&[256])?, "a\u{fffd}");
        assert_eq!(bpe.decode_lossy(&[256, 169])?, "a\u{e9}");
        assert_eq!(bpe.decode_lossy(&[255, 97])?, "\u{fffd}a");
        assert_eq!(bpe.decode_lossy(&[195, 195, 97])?, "\u{fffd}\u{fffd}a");
        assert_eq!(bpe.decode_lossy(&[240, 159])?, "\u{fffd}");
        assert_eq!(bpe.decode_lossy(&[])?, "");
        Ok(())
    }

    #[test]
    fn lossy_decoding_still_rejects_an_unknown_id() -> Result<(), Error> {
        let bpe = BytePairTokenizer::new(vec![])?;
        assert!(matches!(
            bpe.decode_lossy(&[97, 256]),
            Err(Error::UnknownId(256))
        ));
        Ok(())
    }

    #[test]
    fn the_trait_gives_the_same_ids_and_text() -> Result<(), Error> {
        let bpe = BytePairTokenizer::new(vec![(97, 98)])?;
        let tokenizer: &dyn Tokenizer = &bpe;
        assert_eq!(tokenizer.encode("abc")?, bpe.encode("abc"));
        assert_eq!(tokenizer.decode(&[256, 99])?, "abc");
        assert_eq!(tokenizer.len(), 257);
        assert!(!tokenizer.is_empty());
        Ok(())
    }

    #[test]
    fn a_repeated_merge_is_ignored() -> Result<(), Error> {
        let bpe = BytePairTokenizer::new(vec![(97, 98), (97, 98)])?;
        assert_eq!(bpe.encode("abab"), [256, 256]);
        Ok(())
    }

    #[test]
    fn without_merges_text_is_its_utf8_bytes() -> Result<(), Error> {
        let bpe = BytePairTokenizer::new(vec![])?;
        assert_eq!(bpe.encode("h\u{e9}"), [104, 195, 169]);
        Ok(())
    }

    #[test]
    fn merges_apply_in_the_order_they_were_learned() -> Result<(), Error> {
        assert_eq!(
            BytePairTokenizer::new(vec![(97, 98), (256, 99)])?.encode("abc"),
            [257]
        );
        assert_eq!(
            BytePairTokenizer::new(vec![(98, 99), (97, 98)])?.encode("abc"),
            [97, 256]
        );
        Ok(())
    }

    #[test]
    fn a_merge_does_not_cross_a_piece() -> Result<(), Error> {
        let bpe = BytePairTokenizer::new(vec![(98, 32)])?;
        assert!(!bpe.encode("ab ba").contains(&256));
        Ok(())
    }

    #[test]
    fn any_text_round_trips() -> Result<(), Error> {
        let bpe = BytePairTokenizer::new(vec![(97, 98), (256, 99)])?;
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
    fn every_byte_has_the_kind_of_its_ascii_class() {
        use Kind::{Digit, Letter, Newline, Punctuation, Space};
        // The two bytes of the e-acute are punctuation, one kind per byte.
        assert_eq!(
            byte_kinds("aZ7 \t\r\n.\u{e9}"),
            [
                Letter,
                Letter,
                Digit,
                Space,
                Space,
                Space,
                Newline,
                Punctuation,
                Punctuation,
                Punctuation
            ]
        );
        assert_eq!(byte_kinds(""), []);
    }

    #[test]
    fn an_apostrophe_beside_a_letter_is_a_letter() {
        use Kind::{Digit, Letter, Punctuation, Space};
        assert_eq!(byte_kinds("o'er"), [Letter; 4]);
        assert_eq!(byte_kinds("'tis"), [Letter; 4]);
        assert_eq!(byte_kinds("a'"), [Letter; 2]);
        // Only the first apostrophe has a letter beside it: kinds are judged
        // from the bytes, not from the apostrophes already resolved.
        assert_eq!(byte_kinds("r''"), [Letter, Letter, Punctuation]);
        assert_eq!(byte_kinds("'"), [Punctuation]);
        assert_eq!(byte_kinds("''"), [Punctuation; 2]);
        assert_eq!(byte_kinds(" ' "), [Space, Punctuation, Space]);
        assert_eq!(byte_kinds("1'"), [Digit, Punctuation]);
    }

    #[test]
    fn runs_tile_the_kinds() {
        use Kind::{Letter, Newline, Space};
        let run = |kind, start, end| Run { kind, start, end };
        assert_eq!(runs(&[]), []);
        assert_eq!(
            runs(&[Letter, Letter, Space, Space, Newline, Letter]),
            [
                run(Letter, 0, 2),
                run(Space, 2, 4),
                run(Newline, 4, 5),
                run(Letter, 5, 6)
            ]
        );
    }

    #[test]
    fn pretokenize_follows_its_rule() {
        // The rule table of `test_pretokenize_follows_its_rule` in Python.
        let cases: [(&str, &[&str]); 13] = [
            ("the cat", &["the", " cat"]),
            ("a  b", &["a", " ", " b"]),
            ("a  \nb", &["a", "  \n", "b"]),
            ("end \nthe cat", &["end", " \n", "the", " cat"]),
            ("\n\nx", &["\n\n", "x"]),
            ("o'er 'tis", &["o'er", " 'tis"]),
            ("sir'' now", &["sir'", "'", " now"]),
            ("in 1599, sir", &["in", " 1599", ",", " sir"]),
            ("x ", &["x", " "]),
            (" ", &[" "]),
            ("tab\there", &["tab", "\there"]),
            ("a\u{2014}b", &["a", "\u{2014}", "b"]),
            ("a\r\nb", &["a", "\r\n", "b"]),
        ];
        for (text, pieces) in cases {
            assert_eq!(pretokenize(text), pieces, "{text:?}");
        }
        assert_eq!(pretokenize(""), Vec::<&str>::new());
    }

    /// Every string of up to `size` characters over `alphabet`.
    fn every_string(alphabet: &[char], size: usize) -> Vec<String> {
        let mut all = vec![String::new()];
        let mut latest = all.clone();
        for _ in 0..size {
            latest = latest
                .iter()
                .flat_map(|text| alphabet.iter().map(move |c| format!("{text}{c}")))
                .collect();
            all.extend(latest.iter().cloned());
        }
        all
    }

    #[test]
    fn pieces_are_never_empty_and_join_back_for_every_short_string() {
        // The same alphabet as the Python test, one character fewer in length.
        let alphabet: Vec<char> = "ab '\n\t.1\u{e9}-".chars().collect();
        for text in every_string(&alphabet, 4) {
            let pieces = pretokenize(&text);
            assert_eq!(pieces.concat(), text);
            assert!(pieces.iter().all(|piece| !piece.is_empty()), "{text:?}");
        }
    }
}
