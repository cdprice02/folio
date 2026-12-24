//! The ways loading and running the model can fail.

use std::fmt;

/// Anything that can go wrong while loading or running the model.
#[derive(Debug)]
pub enum Error {
    /// A JSON file (config or vocabulary) did not parse.
    Json(serde_json::Error),
    /// The weights file did not parse.
    SafeTensors(safetensors::SafeTensorError),
    /// The weights file has no tensor with this name.
    MissingTensor(String),
    /// A tensor's shape is not the one the config implies.
    Shape {
        /// The tensor's name.
        name: String,
        /// The shape the config implies.
        expected: Vec<usize>,
        /// The shape in the file.
        found: Vec<usize>,
    },
    /// The weights file has a tensor the config does not account for.
    UnexpectedTensor(String),
    /// A prompt with no tokens, so there is nothing to continue from.
    EmptyPrompt,
    /// A forward pass that produced no scores to choose a token from.
    NoLogits,
    /// A sampling temperature that is negative or not a finite number.
    InvalidTemperature(f32),
    /// A config whose sizes cannot describe a model.
    InvalidConfig(String),
    /// A tensor stored as something other than `f32`.
    UnsupportedDtype {
        /// The tensor's name.
        name: String,
        /// The type found in the file.
        dtype: String,
    },
    /// A vocabulary that lists the same token twice.
    DuplicateToken(String),
    /// A character the vocabulary does not contain.
    UnknownCharacter(String),
    /// A token ID the vocabulary does not contain.
    UnknownId(usize),
    /// A merge that uses a token not defined before it.
    InvalidMerge {
        /// The merge's position in the list.
        index: usize,
        /// Its left token.
        left: usize,
        /// Its right token.
        right: usize,
    },
    /// Token IDs whose bytes are not valid UTF-8, such as a character cut off.
    InvalidUtf8(std::str::Utf8Error),
    /// A `config.json` that names a tokenizer kind this crate does not have.
    UnknownTokenizer(String),
    /// A tokenizer and a model that disagree on the number of tokens.
    VocabularyMismatch {
        /// The number of tokens the tokenizer has.
        tokenizer: usize,
        /// The `vocab_size` the model was built for.
        model: usize,
    },
    /// An input longer than the model's context length.
    ContextTooLong {
        /// The input's length.
        length: usize,
        /// The longest input the model accepts.
        limit: usize,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(error) => write!(f, "invalid JSON: {error}"),
            Self::SafeTensors(error) => write!(f, "invalid weights file: {error}"),
            Self::MissingTensor(name) => write!(f, "no tensor named {name:?}"),
            Self::Shape {
                name,
                expected,
                found,
            } => write!(
                f,
                "tensor {name:?} has shape {found:?}, expected {expected:?}"
            ),
            Self::UnexpectedTensor(name) => write!(f, "unexpected tensor {name:?}"),
            Self::EmptyPrompt => write!(f, "the prompt has no tokens"),
            Self::NoLogits => write!(f, "the model produced no scores for the next token"),
            Self::InvalidTemperature(value) => write!(
                f,
                "the temperature must be a finite number of at least 0, got {value}"
            ),
            Self::InvalidConfig(reason) => write!(f, "invalid config: {reason}"),
            Self::UnsupportedDtype { name, dtype } => {
                write!(f, "tensor {name:?} is {dtype}, but only F32 is supported")
            }
            Self::DuplicateToken(token) => write!(f, "vocabulary repeats the token {token:?}"),
            Self::UnknownCharacter(c) => write!(f, "character {c:?} is not in the vocabulary"),
            Self::UnknownId(id) => write!(f, "ID {id} is not in the vocabulary"),
            Self::InvalidMerge { index, left, right } => write!(
                f,
                "merge {index} joins {left} and {right}, but only tokens below {} exist at that point",
                256 + index
            ),
            Self::InvalidUtf8(error) => write!(f, "the bytes are not text: {error}"),
            Self::UnknownTokenizer(kind) => write!(f, "no tokenizer of kind {kind:?}"),
            Self::VocabularyMismatch { tokenizer, model } => write!(
                f,
                "the tokenizer has {tokenizer} tokens, but the model has {model}"
            ),
            Self::ContextTooLong { length, limit } => write!(
                f,
                "input has {length} tokens, but the context length is {limit}"
            ),
        }
    }
}

impl std::error::Error for Error {}

impl From<serde_json::Error> for Error {
    fn from(error: serde_json::Error) -> Self {
        Self::Json(error)
    }
}

impl From<std::string::FromUtf8Error> for Error {
    fn from(error: std::string::FromUtf8Error) -> Self {
        Self::InvalidUtf8(error.utf8_error())
    }
}

impl From<safetensors::SafeTensorError> for Error {
    fn from(error: safetensors::SafeTensorError) -> Self {
        Self::SafeTensors(error)
    }
}
