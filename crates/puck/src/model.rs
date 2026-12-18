//! The transformer's forward pass.

use std::collections::HashMap;

use crate::config::Config;
use crate::error::Error;
use crate::ops::{add, gelu, layer_norm, linear, softmax_rows};
use crate::weights::Tensor;

/// A fully connected layer, `x · weightᵀ + bias`, with its weight stored (out, in).
#[derive(Debug)]
struct Linear {
    weight: Tensor,
    bias: Option<Tensor>,
}

/// A layer norm's learned scale and shift.
#[derive(Debug)]
struct LayerNorm {
    weight: Tensor,
    bias: Tensor,
}

impl LayerNorm {
    /// Normalise each row of `x`, then scale and shift by this layer's weights.
    fn apply(&self, x: &Tensor) -> Result<Tensor, Error> {
        layer_norm(x, &self.weight, &self.bias, LAYER_NORM_EPS)
    }
}

/// One head of causal self-attention.
#[derive(Debug)]
struct Head {
    query: Linear,
    key: Linear,
    value: Linear,
}

impl Head {
    /// What each position takes from itself and the positions before it: (T, H) for
    /// `x` of (T, C).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] if `x` does not fit the head's weights.
    fn forward(&self, x: &Tensor) -> Result<Tensor, Error> {
        let q = linear(x, &self.query.weight, None)?;
        let k = linear(x, &self.key.weight, None)?;
        // `linear` computes `a · bᵀ`, so passing the weight first gives vᵀ (H, T), and
        // the last `linear` below then reads `weights · v` without a transpose.
        let vt = linear(&self.value.weight, x, None)?;

        let mut scores = linear(&q, &k, None)?;

        // The head size is at most a few hundred, so it is exact as an `f32`.
        #[expect(clippy::cast_precision_loss)]
        let recip_h: f32 = 1.0 / (q.shape[1] as f32).sqrt();

        let rows = q.shape[0];
        for i in 0..rows {
            let row = &mut scores.data[i * rows..(i + 1) * rows];
            let (visible, future) = row.split_at_mut(i + 1);
            for score in visible {
                *score *= recip_h;
            }
            future.fill(f32::NEG_INFINITY);
        }

        linear(&softmax_rows(&scores), &vt, None)
    }
}

/// Every head on `x` (T, C), side by side along the last dimension, then `project`: (T, C).
///
/// # Errors
///
/// Returns [`Error::Shape`] if `x` or the weights do not fit together.
fn attention(heads: &[Head], project: &Linear, x: &Tensor) -> Result<Tensor, Error> {
    let &[rows, _] = x.shape.as_slice() else {
        return Err(Error::Shape {
            name: "x".to_string(),
            expected: vec![0, 0],
            found: x.shape.clone(),
        });
    };

    let mut joined = Vec::new();
    let mut head_size = 0;
    for (head_index, head) in heads.iter().enumerate() {
        let output = head.forward(x)?;
        if head_index == 0 {
            head_size = output.shape[1];
            joined = vec![0.0; rows * heads.len() * head_size];
        }

        let joined_width = heads.len() * head_size;
        for (row, piece) in output.data.chunks_exact(head_size).enumerate() {
            let start = row * joined_width + head_index * head_size;
            joined[start..start + head_size].copy_from_slice(piece);
        }
    }

    let joined = Tensor {
        shape: vec![rows, heads.len() * head_size],
        data: joined,
    };
    linear(&joined, &project.weight, project.bias.as_ref())
}

/// The feed-forward layer on `x` (T, C): `up` widens each row to F, then `gelu`, then
/// `down` narrows it back to C.
///
/// # Errors
///
/// Returns [`Error::Shape`] if `x` or the weights do not fit together.
fn feed_forward(up: &Linear, down: &Linear, x: &Tensor) -> Result<Tensor, Error> {
    let hidden = linear(x, &up.weight, up.bias.as_ref())?;
    linear(&gelu(&hidden), &down.weight, down.bias.as_ref())
}

/// Attention then feed-forward, each with its own layer norm.
#[derive(Debug)]
struct Block {
    heads: Vec<Head>,
    project: Linear,
    norm1: LayerNorm,
    feed_forward_in: Linear,
    feed_forward_out: Linear,
    norm2: LayerNorm,
}

/// The layer norm constant used in training; it is not in the exported config.
const LAYER_NORM_EPS: f32 = 1e-5;

impl Block {
    /// One block on `x` (T, C): attention then feed-forward, each reading a layer-normed
    /// copy of `x` and adding its result back onto `x`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] if `x` does not fit the block's weights.
    fn forward(&self, x: &Tensor) -> Result<Tensor, Error> {
        let attended = attention(&self.heads, &self.project, &self.norm1.apply(x)?)?;
        let after_attention = add(x, &attended)?;

        let transformed = feed_forward(
            &self.feed_forward_in,
            &self.feed_forward_out,
            &self.norm2.apply(&after_attention)?,
        )?;
        add(&after_attention, &transformed)
    }
}

/// The loaded weights, checked against the sizes in `config`.
#[derive(Debug)]
pub struct Model {
    config: Config,
    token_table: Tensor,
    position_table: Tensor,
    blocks: Vec<Block>,
    norm: LayerNorm,
    output: Linear,
}

/// Remove the t&ensor called `name`, checking it has `shape`.
///
/// Removing hands over ownership, so the weights are never copied, and what is
/// left in `tensors` afterwards is exactly what the config did not account for.
fn take(
    tensors: &mut HashMap<String, Tensor>,
    name: &str,
    shape: &[usize],
) -> Result<Tensor, Error> {
    let tensor = tensors
        .remove(name)
        .ok_or_else(|| Error::MissingTensor(name.to_string()))?;
    if tensor.shape != shape {
        return Err(Error::Shape {
            name: name.to_string(),
            expected: shape.to_vec(),
            found: tensor.shape,
        });
    }
    Ok(tensor)
}

/// Take `{prefix}.weight` (out, in), and `{prefix}.bias` (out) if `bias` is set.
fn take_linear(
    tensors: &mut HashMap<String, Tensor>,
    prefix: &str,
    out: usize,
    r#in: usize,
    bias: bool,
) -> Result<Linear, Error> {
    let weight = take(tensors, format!("{prefix}.weight").as_str(), &[out, r#in])?;
    let bias = if bias {
        Some(take(tensors, format!("{prefix}.bias").as_str(), &[out])?)
    } else {
        None
    };

    Ok(Linear { weight, bias })
}

/// Take `{prefix}.weight` and `{prefix}.bias`, both (dim).
fn take_layer_norm(
    tensors: &mut HashMap<String, Tensor>,
    prefix: &str,
    dim: usize,
) -> Result<LayerNorm, Error> {
    let weight = take(tensors, format!("{prefix}.weight").as_str(), &[dim])?;
    let bias = take(tensors, format!("{prefix}.bias").as_str(), &[dim])?;

    Ok(LayerNorm { weight, bias })
}

/// A point in the forward pass where `Model::run` shows its caller the activations.
///
/// The logits are not a stage: they are what `run` returns.
#[derive(Debug, Clone, Copy)]
enum Stage {
    /// Token plus position embeddings.
    Embeddings,
    /// The output of one block; blocks are reported in order.
    Block,
    /// The final layer norm's output.
    Norm,
}

/// Every stage of a forward pass, each (T, C) except `logits`, which is (T, V).
///
/// The stages mirror `reference` in `folio.parity.fixture`, so a mismatch shows where
/// the two implementations first differ.
#[derive(Debug)]
pub struct Trace {
    /// Token plus position embeddings.
    pub embeddings: Tensor,
    /// The output of each block, in order.
    pub blocks: Vec<Tensor>,
    /// The final layer norm's output.
    pub norm: Tensor,
    /// Next-token logits for every position.
    pub logits: Tensor,
}

impl Model {
    /// Build a model from the tensors in a weights file.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfig`] if the sizes cannot describe a model,
    /// [`Error::MissingTensor`] or [`Error::Shape`] for the first weight that is
    /// absent or the wrong size, and [`Error::UnexpectedTensor`] for any left over.
    pub fn new(config: Config, mut tensors: HashMap<String, Tensor>) -> Result<Self, Error> {
        let vocab = config.vocab_size;
        let context = config.context_length;
        let dim = config.embed_dim;
        let num_heads = config.num_heads;

        // Zero layers is a valid model (embeddings and an output layer); the
        // other sizes are not, and `num_heads` must be nonzero to divide by.
        if [vocab, context, dim, num_heads].contains(&0) {
            return Err(Error::InvalidConfig(
                "vocab_size, context_length, embed_dim and num_heads must be positive".to_string(),
            ));
        }
        if !dim.is_multiple_of(num_heads) {
            return Err(Error::InvalidConfig(format!(
                "embed_dim {dim} is not divisible by num_heads {num_heads}"
            )));
        }
        let head_size = dim / num_heads;
        let hidden = 4 * dim;

        let token_table = take(&mut tensors, "token_table.weight", &[vocab, dim])?;
        let position_table = take(&mut tensors, "position_table.weight", &[context, dim])?;

        let mut blocks = Vec::with_capacity(config.num_layers);
        for layer in 0..config.num_layers {
            let block = format!("blocks.{layer}");

            let mut heads = Vec::with_capacity(num_heads);
            for head in 0..num_heads {
                let prefix = format!("{block}.attention.heads.{head}");
                heads.push(Head {
                    query: take_linear(
                        &mut tensors,
                        &format!("{prefix}.query"),
                        head_size,
                        dim,
                        false,
                    )?,
                    key: take_linear(
                        &mut tensors,
                        &format!("{prefix}.key"),
                        head_size,
                        dim,
                        false,
                    )?,
                    value: take_linear(
                        &mut tensors,
                        &format!("{prefix}.value"),
                        head_size,
                        dim,
                        false,
                    )?,
                });
            }

            blocks.push(Block {
                heads,
                project: take_linear(
                    &mut tensors,
                    &format!("{block}.attention.project"),
                    dim,
                    dim,
                    true,
                )?,
                norm1: take_layer_norm(&mut tensors, &format!("{block}.norm1"), dim)?,
                feed_forward_in: take_linear(
                    &mut tensors,
                    &format!("{block}.feed_forward.layers.0"),
                    hidden,
                    dim,
                    true,
                )?,
                feed_forward_out: take_linear(
                    &mut tensors,
                    &format!("{block}.feed_forward.layers.2"),
                    dim,
                    hidden,
                    true,
                )?,
                norm2: take_layer_norm(&mut tensors, &format!("{block}.norm2"), dim)?,
            });
        }

        let norm = take_layer_norm(&mut tensors, "norm", dim)?;
        let output = take_linear(&mut tensors, "output", vocab, dim, true)?;

        // Whatever is left is a weight no part of the config accounts for. The
        // smallest name keeps the error the same from run to run.
        if let Some(name) = tensors.keys().min() {
            return Err(Error::UnexpectedTensor(name.clone()));
        }

        Ok(Self {
            config,
            token_table,
            position_table,
            blocks,
            norm,
            output,
        })
    }

    /// Token plus position embeddings (T, C) for token IDs of length T.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextTooLong`] if `ids` is longer than the context length,
    /// and [`Error::UnknownId`] for an ID outside the vocabulary.
    fn embed(&self, ids: &[usize]) -> Result<Tensor, Error> {
        if ids.len() > self.config.context_length {
            return Err(Error::ContextTooLong {
                length: ids.len(),
                limit: self.config.context_length,
            });
        }

        let dim = self.config.embed_dim;
        let mut data = Vec::with_capacity(ids.len() * dim);
        for (position, &id) in ids.iter().enumerate() {
            if id >= self.config.vocab_size {
                return Err(Error::UnknownId(id));
            }
            let token_row = &self.token_table.data[id * dim..(id + 1) * dim];
            let position_row = &self.position_table.data[position * dim..(position + 1) * dim];
            data.extend(token_row.iter().zip(position_row).map(|(t, p)| t + p));
        }

        Ok(Tensor {
            shape: vec![ids.len(), dim],
            data,
        })
    }

    /// The sizes this model was built with.
    #[must_use]
    pub const fn config(&self) -> &Config {
        &self.config
    }

    /// Run the model on token IDs, keeping every stage.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextTooLong`] if `ids` is longer than the context length,
    /// and [`Error::UnknownId`] for an ID outside the vocabulary.
    pub fn forward_trace(&self, ids: &[usize]) -> Result<Trace, Error> {
        let mut embeddings = Tensor::default();
        let mut blocks = Vec::with_capacity(self.blocks.len());
        let mut norm = Tensor::default();

        let logits = self.run(ids, |stage, activations| match stage {
            Stage::Embeddings => embeddings = activations.clone(),
            Stage::Block => blocks.push(activations.clone()),
            Stage::Norm => norm = activations.clone(),
        })?;

        Ok(Trace {
            embeddings,
            blocks,
            norm,
            logits,
        })
    }

    /// The forward pass itself: every public entry point runs through here.
    ///
    /// `observe` sees each stage's activations as they are produced and may copy
    /// what it needs; a no-op makes this the plain, copy-free pass.
    fn run(&self, ids: &[usize], mut observe: impl FnMut(Stage, &Tensor)) -> Result<Tensor, Error> {
        let embeddings = self.embed(ids)?;
        observe(Stage::Embeddings, &embeddings);

        let blocks_out = self.blocks.iter().try_fold(embeddings, |x, block| {
            let out = block.forward(&x)?;
            observe(Stage::Block, &out);
            Ok::<_, Error>(out)
        })?;

        let norm = self.norm.apply(&blocks_out)?;
        observe(Stage::Norm, &norm);

        linear(&norm, &self.output.weight, self.output.bias.as_ref())
    }

    /// Next-token logits (T, V) for token IDs of length T.
    ///
    /// # Errors
    ///
    /// The same as [`Model::forward_trace`].
    pub fn forward(&self, ids: &[usize]) -> Result<Tensor, Error> {
        self.run(ids, |_, _| {})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(shape: &[usize]) -> Tensor {
        Tensor {
            shape: shape.to_vec(),
            data: vec![0.0; shape.iter().product()],
        }
    }

    fn tensors() -> HashMap<String, Tensor> {
        HashMap::from([("w".to_string(), tensor(&[2, 3]))])
    }

    #[test]
    fn take_removes_a_tensor_with_the_expected_shape() {
        let mut map = tensors();
        let taken = take(&mut map, "w", &[2, 3]);
        assert!(matches!(taken, Ok(t) if t.shape == [2, 3]));
        assert!(map.is_empty());
    }

    #[test]
    fn take_reports_a_missing_tensor() {
        let taken = take(&mut tensors(), "b", &[2, 3]);
        assert!(matches!(taken, Err(Error::MissingTensor(name)) if name == "b"));
    }

    #[test]
    fn take_reports_a_wrong_shape() {
        let taken = take(&mut tensors(), "w", &[3, 2]);
        assert!(matches!(
            taken,
            Err(Error::Shape { name, expected, found })
                if name == "w" && expected == [3, 2] && found == [2, 3]
        ));
    }
}

#[cfg(test)]
mod embed_tests {
    use std::error::Error as StdError;
    use std::fs;
    use std::path::PathBuf;

    use super::*;
    use crate::weights::read_tensors;

    fn fixture(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/tiny")
            .join(name)
    }

    fn model() -> Result<Model, Box<dyn StdError>> {
        let config = Config::from_json(&fs::read_to_string(fixture("config.json"))?)?;
        let tensors = read_tensors(&fs::read(fixture("model.safetensors"))?)?;
        Ok(Model::new(config, tensors)?)
    }

    #[test]
    fn embed_matches_the_python_embeddings() -> Result<(), Box<dyn StdError>> {
        let reference: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(fixture("reference.json"))?)?;
        let cases = reference["cases"].as_array().ok_or("no cases")?;
        assert_eq!(cases.len(), 2);
        let model = model()?;
        for case in cases {
            let ids: Vec<usize> = serde_json::from_value(case["ids"].clone())?;
            let expected: Vec<Vec<f32>> = serde_json::from_value(case["embeddings"].clone())?;
            let expected: Vec<f32> = expected.into_iter().flatten().collect();
            let actual = model.embed(&ids)?;
            assert_eq!(actual.shape, [ids.len(), 8]);
            assert_eq!(actual.data.len(), expected.len());
            for (a, e) in actual.data.iter().zip(&expected) {
                assert!((a - e).abs() < 1e-5, "{a} vs {e}");
            }
        }
        Ok(())
    }

    #[test]
    fn embed_adds_the_position_row_for_the_place_in_the_input_not_the_id()
    -> Result<(), Box<dyn StdError>> {
        // The same token twice differs only by position.
        let model = model()?;
        let pair = model.embed(&[3, 3])?;
        let (first, second) = pair.data.split_at(8);
        assert!(first.iter().zip(second).any(|(a, b)| (a - b).abs() > 1e-3));
        let single = model.embed(&[3])?;
        assert_eq!(single.data, first);
        Ok(())
    }

    #[test]
    fn embed_reports_the_length_and_the_unknown_id() -> Result<(), Box<dyn StdError>> {
        let model = model()?;
        assert!(model.embed(&[0; 8]).is_ok());
        assert!(matches!(
            model.embed(&[0; 9]),
            Err(Error::ContextTooLong {
                length: 9,
                limit: 8
            })
        ));
        assert!(matches!(model.embed(&[0, 11]), Err(Error::UnknownId(11))));
        assert!(model.embed(&[10]).is_ok());
        assert_eq!(model.embed(&[])?.shape, [0, 8]);
        Ok(())
    }
}

#[cfg(test)]
mod head_tests {
    use super::*;

    fn tensor(shape: &[usize], data: &[f32]) -> Tensor {
        Tensor {
            shape: shape.to_vec(),
            data: data.to_vec(),
        }
    }

    fn identity_head() -> Head {
        let identity = || Linear {
            weight: tensor(&[2, 2], &[1.0, 0.0, 0.0, 1.0]),
            bias: None,
        };
        Head {
            query: identity(),
            key: identity(),
            value: identity(),
        }
    }

    fn assert_close(found: &[f32], expected: &[f32]) {
        assert_eq!(found.len(), expected.len());
        for (a, b) in found.iter().zip(expected) {
            assert!((a - b).abs() < 1e-5, "{found:?} vs {expected:?}");
        }
    }

    #[test]
    fn head_mixes_values_by_scaled_causal_attention() -> Result<(), Error> {
        // With identity weights q = k = v = x, and scores x · xᵀ / sqrt(2) = I / 1.4142.
        // Row 0 may only see itself: weights (1, 0).
        // Row 1 sees both: softmax of (0, 0.7071) = (0.3302, 0.6698).
        let x = tensor(&[2, 2], &[1.0, 0.0, 0.0, 1.0]);
        let y = identity_head().forward(&x)?;
        assert_eq!(y.shape, [2, 2]);
        assert_close(&y.data, &[1.0, 0.0, 0.330_238_45, 0.669_761_55]);
        Ok(())
    }

    #[test]
    fn head_ignores_later_positions() -> Result<(), Error> {
        let head = identity_head();
        let short = head.forward(&tensor(&[2, 2], &[1.0, 2.0, -1.0, 0.5]))?;
        let long = head.forward(&tensor(&[3, 2], &[1.0, 2.0, -1.0, 0.5, 9.0, -7.0]))?;
        assert_eq!(long.shape, [3, 2]);
        assert_close(&long.data[..4], &short.data);
        Ok(())
    }

    #[test]
    fn head_of_no_positions_is_empty() -> Result<(), Error> {
        let y = identity_head().forward(&tensor(&[0, 2], &[]))?;
        assert_eq!((y.shape, y.data), (vec![0, 2], vec![]));
        Ok(())
    }

    #[test]
    fn head_of_one_position_attends_only_to_itself() -> Result<(), Error> {
        let y = identity_head().forward(&tensor(&[1, 2], &[3.0, -4.0]))?;
        assert_close(&y.data, &[3.0, -4.0]);
        Ok(())
    }

    #[test]
    fn head_reports_an_input_of_the_wrong_width() {
        let x = tensor(&[2, 3], &[0.0; 6]);
        let result = identity_head().forward(&x);
        assert!(matches!(result, Err(Error::Shape { .. })));
    }
}

#[cfg(test)]
mod attention_tests {
    use super::*;

    fn tensor(shape: &[usize], data: &[f32]) -> Tensor {
        Tensor {
            shape: shape.to_vec(),
            data: data.to_vec(),
        }
    }

    /// A head of size 1 that reads input column `column` of a 2-wide input.
    fn column_head(column: usize) -> Head {
        let mut weight = [0.0, 0.0];
        weight[column] = 1.0;
        let reader = || Linear {
            weight: tensor(&[1, 2], &weight),
            bias: None,
        };
        Head {
            query: reader(),
            key: reader(),
            value: reader(),
        }
    }

    fn identity_projection() -> Linear {
        Linear {
            weight: tensor(&[2, 2], &[1.0, 0.0, 0.0, 1.0]),
            bias: Some(tensor(&[2], &[0.5, -0.5])),
        }
    }

    #[test]
    fn attention_joins_the_heads_in_order_then_projects() -> Result<(), Error> {
        // Head 0 attends over column 0 = (1, 3), head 1 over column 1 = (2, 4).
        // Head 0 gives (1, 2.995054), head 1 gives (2, 3.999329), each (T, 1).
        // Joined, row t is (head 0, head 1); the projection adds (0.5, -0.5).
        let x = tensor(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let y = attention(
            &[column_head(0), column_head(1)],
            &identity_projection(),
            &x,
        )?;
        assert_eq!(y.shape, [2, 2]);
        let expected = [1.5, 1.5, 3.495_054, 3.499_329];
        for (a, e) in y.data.iter().zip(expected) {
            assert!((a - e).abs() < 1e-5, "{:?} vs {expected:?}", y.data);
        }
        Ok(())
    }

    #[test]
    fn attention_with_the_heads_swapped_swaps_the_columns() -> Result<(), Error> {
        let x = tensor(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let one_way = attention(
            &[column_head(0), column_head(1)],
            &identity_projection(),
            &x,
        )?;
        let other = attention(
            &[column_head(1), column_head(0)],
            &identity_projection(),
            &x,
        )?;
        // Undo the bias, then the columns of one are the other's, reversed.
        let unbiased = |t: &Tensor| {
            [
                t.data[0] - 0.5,
                t.data[1] + 0.5,
                t.data[2] - 0.5,
                t.data[3] + 0.5,
            ]
        };
        let (a, b) = (unbiased(&one_way), unbiased(&other));
        assert!((a[0] - b[1]).abs() < 1e-5 && (a[1] - b[0]).abs() < 1e-5);
        assert!((a[2] - b[3]).abs() < 1e-5 && (a[3] - b[2]).abs() < 1e-5);
        Ok(())
    }
}

#[cfg(test)]
mod feed_forward_tests {
    use super::*;

    fn tensor(shape: &[usize], data: &[f32]) -> Tensor {
        Tensor {
            shape: shape.to_vec(),
            data: data.to_vec(),
        }
    }

    /// C = 2 widened to F = 3, with biases on both layers.
    fn layers() -> (Linear, Linear) {
        let up = Linear {
            weight: tensor(&[3, 2], &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
            bias: Some(tensor(&[3], &[0.0, 0.5, 0.0])),
        };
        let down = Linear {
            weight: tensor(&[2, 3], &[1.0, 2.0, 3.0, 0.0, 0.0, 1.0]),
            bias: Some(tensor(&[2], &[0.1, -0.1])),
        };
        (up, down)
    }

    #[test]
    fn feed_forward_applies_up_then_gelu_then_down() -> Result<(), Error> {
        // Row (1, -1): up gives (1, -0.5, 0), gelu gives (0.8413, -0.1543, 0),
        // down gives (0.8413 - 2 * 0.1543 + 0.1, -0.1).
        // Row (0, 2): up gives (0, 2.5, 2), so the rows are handled independently.
        let (up, down) = layers();
        let x = tensor(&[2, 2], &[1.0, -1.0, 0.0, 2.0]);
        let y = feed_forward(&up, &down, &x)?;
        assert_eq!(y.shape, [2, 2]);
        let expected = [0.632_807_2, -0.1, 10.932_451, 1.854_499_7];
        for (a, e) in y.data.iter().zip(expected) {
            assert!((a - e).abs() < 1e-4, "{:?} vs {expected:?}", y.data);
        }
        Ok(())
    }

    #[test]
    fn feed_forward_reports_an_input_of_the_wrong_width() {
        let (up, down) = layers();
        let result = feed_forward(&up, &down, &tensor(&[1, 3], &[0.0; 3]));
        assert!(matches!(result, Err(Error::Shape { .. })));
    }
}

#[cfg(test)]
mod block_tests {
    use super::*;

    fn tensor(shape: &[usize], data: &[f32]) -> Tensor {
        Tensor {
            shape: shape.to_vec(),
            data: data.to_vec(),
        }
    }

    fn linear_of(shape: &[usize], weight: &[f32], bias: Option<&[f32]>) -> Linear {
        Linear {
            weight: tensor(shape, weight),
            bias: bias.map(|b| tensor(&[b.len()], b)),
        }
    }

    fn plain_norm() -> LayerNorm {
        LayerNorm {
            weight: tensor(&[2], &[1.0, 1.0]),
            bias: tensor(&[2], &[0.0, 0.0]),
        }
    }

    /// C = 2 with one identity head, an identity projection and the feed-forward
    /// from `feed_forward_tests`. `sublayers` scales the weights that write back
    /// onto the residual path: 0.0 silences both sublayers.
    fn block(sublayers: f32) -> Block {
        let identity = || linear_of(&[2, 2], &[1.0, 0.0, 0.0, 1.0], None);
        let s = sublayers;
        Block {
            heads: vec![Head {
                query: identity(),
                key: identity(),
                value: identity(),
            }],
            project: linear_of(&[2, 2], &[s, 0.0, 0.0, s], None),
            norm1: plain_norm(),
            feed_forward_in: linear_of(
                &[3, 2],
                &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                Some(&[0.0, 0.5, 0.0]),
            ),
            feed_forward_out: linear_of(
                &[2, 3],
                &[s, 2.0 * s, 3.0 * s, 0.0, 0.0, s],
                Some(&[0.1 * s, -0.1 * s]),
            ),
            norm2: plain_norm(),
        }
    }

    #[test]
    fn block_adds_attention_then_feed_forward_onto_its_input() -> Result<(), Error> {
        // Worked in double precision. After attention the rows are
        // (0.00002, 3.0) and (3.8884, -1.8884); the feed-forward then adds on.
        let x = tensor(&[2, 2], &[1.0, 2.0, 3.0, -1.0]);
        let y = block(1.0).forward(&x)?;
        assert_eq!(y.shape, [2, 2]);
        let expected = [2.740_938, 2.899_98, 4.521_189, -1.988_382];
        for (a, e) in y.data.iter().zip(expected) {
            assert!((a - e).abs() < 1e-4, "{:?} vs {expected:?}", y.data);
        }
        Ok(())
    }

    #[test]
    fn block_with_silent_sublayers_returns_its_input() -> Result<(), Error> {
        // The residual path carries `x` through untouched, which is why a deep
        // stack still passes the input along.
        let x = tensor(&[2, 2], &[1.0, 2.0, 3.0, -1.0]);
        let y = block(0.0).forward(&x)?;
        assert_eq!(y.data, x.data);
        Ok(())
    }

    #[test]
    fn block_reports_an_input_of_the_wrong_width() {
        let result = block(1.0).forward(&tensor(&[1, 3], &[0.0; 3]));
        assert!(matches!(result, Err(Error::Shape { .. })));
    }
}
