//! Tokenizer and inference for the Puck model.
//!
//! Everything works on bytes and strings, never paths, so the core can compile
//! to Wasm. The exported files come from `folio.export` in the Python package.

pub mod bpe;
pub mod config;
pub mod error;
pub mod generate;
pub mod model;
pub mod ops;
pub mod tokenizer;
pub mod weights;

pub use bpe::{BytePairTokenizer, pretokenize};
pub use config::Config;
pub use error::Error;
pub use model::Model;
pub use tokenizer::{CharacterTokenizer, Tokenizer, Vocabulary};
pub use weights::Tensor;
