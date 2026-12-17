//! The building blocks of the forward pass, each on whole tensors.

use crate::error::Error;
use crate::weights::Tensor;

use libm::erff;
use std::f32::consts::FRAC_1_SQRT_2;

/// `x · weightᵀ + bias` for `x` (T, in) and `weight` (out, in); `bias` is (out).
///
/// # Errors
///
/// Returns [`Error::Shape`], naming `weight`, `x` or `bias`, if the shapes do not
/// fit together. A 0 in the error's `expected` means any size.
pub fn linear(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor, Error> {
    let &[out, weight_in] = weight.shape.as_slice() else {
        return Err(Error::Shape {
            name: "weight".to_string(),
            expected: vec![0, 0],
            found: weight.shape.clone(),
        });
    };
    let &[rows, inner] = x.shape.as_slice() else {
        return Err(Error::Shape {
            name: "x".to_string(),
            expected: vec![0, weight_in],
            found: x.shape.clone(),
        });
    };
    if inner != weight_in {
        return Err(Error::Shape {
            name: "x".to_string(),
            expected: vec![rows, weight_in],
            found: x.shape.clone(),
        });
    }
    if let Some(bias) = bias.filter(|b| b.shape != [out]) {
        return Err(Error::Shape {
            name: "bias".to_string(),
            expected: vec![out],
            found: bias.shape.clone(),
        });
    }

    let mut data = Vec::with_capacity(rows * out);
    for x_row in (0..rows).map(|i| &x.data[i * inner..(i + 1) * inner]) {
        for j in 0..out {
            let weight_row = &weight.data[j * inner..(j + 1) * inner];
            let dot: f32 = x_row.iter().zip(weight_row).map(|(a, b)| a * b).sum();
            data.push(dot + bias.map_or(0.0, |b| b.data[j]));
        }
    }

    Ok(Tensor {
        shape: vec![rows, out],
        data,
    })
}

/// `a + b`, value by value, for two tensors of the same shape: the residual path.
///
/// # Errors
///
/// Returns [`Error::Shape`], naming `b`, if its shape differs from `a`'s.
pub fn add(a: &Tensor, b: &Tensor) -> Result<Tensor, Error> {
    let shape = a.shape.clone();
    if shape != b.shape {
        return Err(Error::Shape {
            name: "b".to_string(),
            expected: shape,
            found: b.shape.clone(),
        });
    }

    let data = a.data.iter().zip(&b.data).map(|(x, y)| x + y).collect();

    Ok(Tensor { shape, data })
}

/// Normalise each row of `x` to zero mean and unit variance, then scale and shift.
///
/// The variance divides by the row length, and `eps` is 1e-5 in the exported model.
/// A row of length 0 has nothing to normalise and gives an empty row.
///
/// # Errors
///
/// Returns [`Error::Shape`], naming `weight`, `bias` or `x`, if `weight` and `bias`
/// are not both (n) for `x` of (T, n). A 0 in the error's `expected` means any size.
pub fn layer_norm(x: &Tensor, weight: &Tensor, bias: &Tensor, eps: f32) -> Result<Tensor, Error> {
    let &[n] = weight.shape.as_slice() else {
        return Err(Error::Shape {
            name: "weight".to_string(),
            expected: vec![0],
            found: weight.shape.clone(),
        });
    };
    if bias.shape != [n] {
        return Err(Error::Shape {
            name: "bias".to_string(),
            expected: vec![n],
            found: bias.shape.clone(),
        });
    }
    let &[rows, cols] = x.shape.as_slice() else {
        return Err(Error::Shape {
            name: "x".to_string(),
            expected: vec![0, n],
            found: x.shape.clone(),
        });
    };
    if cols != n {
        return Err(Error::Shape {
            name: "x".to_string(),
            expected: vec![rows, n],
            found: x.shape.clone(),
        });
    }

    // Exact for any row shorter than 2^24, far above any embedding width.
    #[expect(clippy::cast_precision_loss)]
    let count = cols as f32;

    let mut data = Vec::with_capacity(rows * cols);
    for x_row in (0..rows).map(|r| &x.data[r * cols..(r + 1) * cols]) {
        let mean = x_row.iter().sum::<f32>() / count;
        let variance = x_row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / count;
        let scale = 1.0 / (variance + eps).sqrt();

        for ((v, w), b) in x_row.iter().zip(&weight.data).zip(&bias.data) {
            data.push((v - mean) * scale * w + b);
        }
    }

    Ok(Tensor {
        shape: x.shape.clone(),
        data,
    })
}

/// The exact GELU, `0.5 · x · (1 + erf(x / √2))`, on every value.
#[must_use]
pub fn gelu(x: &Tensor) -> Tensor {
    let data = x
        .data
        .iter()
        .map(|&v| 0.5 * v * (1.0 + erff(v * FRAC_1_SQRT_2)))
        .collect();

    Tensor {
        shape: x.shape.clone(),
        data,
    }
}

/// Softmax along each row, subtracting the row's maximum first.
///
/// A row is the last dimension of `x`, as in `PyTorch`'s `softmax(dim=-1)`. A tensor
/// with no dimensions is one row holding every value, and a tensor with a row of
/// length 0 comes back unchanged and empty.
#[must_use]
pub fn softmax_rows(x: &Tensor) -> Tensor {
    let cols = x.shape.last().copied().unwrap_or(x.data.len());
    if cols == 0 {
        return Tensor {
            shape: x.shape.clone(),
            data: Vec::new(),
        };
    }

    let mut data = Vec::with_capacity(x.data.len());
    for x_row in x.data.chunks_exact(cols) {
        let max = x_row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let start = data.len();
        data.extend(x_row.iter().map(|v| (v - max).exp()));
        let row = &mut data[start..];
        let sum: f32 = row.iter().sum();
        for e in row {
            *e /= sum;
        }
    }

    Tensor {
        shape: x.shape.clone(),
        data,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(shape: &[usize], data: &[f32]) -> Tensor {
        Tensor {
            shape: shape.to_vec(),
            data: data.to_vec(),
        }
    }

    #[test]
    fn linear_multiplies_by_the_transposed_weight_and_adds_the_bias() -> Result<(), Error> {
        // x (2, 3) · weightᵀ (3, 2) + bias, worked by hand.
        let x = tensor(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let weight = tensor(&[2, 3], &[1.0, 0.0, -1.0, 0.5, 0.5, 0.5]);
        let bias = tensor(&[2], &[10.0, -1.0]);
        let y = linear(&x, &weight, Some(&bias))?;
        assert_eq!(y.shape, [2, 2]);
        assert_eq!(y.data, [8.0, 2.0, 8.0, 6.5]);
        let y = linear(&x, &weight, None)?;
        assert_eq!(y.data, [-2.0, 3.0, -2.0, 7.5]);
        Ok(())
    }

    #[test]
    fn linear_handles_no_rows_and_no_inputs() -> Result<(), Error> {
        let weight = tensor(&[2, 3], &[1.0; 6]);
        let none = linear(&tensor(&[0, 3], &[]), &weight, None)?;
        assert_eq!((none.shape, none.data), (vec![0, 2], vec![]));
        // With nothing to sum, each output is just its bias.
        let bias = tensor(&[2], &[4.0, 5.0]);
        let only_bias = linear(&tensor(&[1, 0], &[]), &tensor(&[2, 0], &[]), Some(&bias))?;
        assert_eq!(
            (only_bias.shape, only_bias.data),
            (vec![1, 2], vec![4.0, 5.0])
        );
        Ok(())
    }

    #[test]
    fn linear_names_the_tensor_with_the_wrong_shape() {
        let x = tensor(&[2, 3], &[0.0; 6]);
        let weight = tensor(&[2, 3], &[0.0; 6]);
        let name = |result: Result<Tensor, Error>| match result {
            Err(Error::Shape { name, .. }) => name,
            _ => String::new(),
        };
        let flat = tensor(&[6], &[0.0; 6]);
        assert_eq!(name(linear(&x, &flat, None)), "weight");
        assert_eq!(name(linear(&flat, &weight, None)), "x");
        let narrow = tensor(&[2, 4], &[0.0; 8]);
        assert_eq!(name(linear(&narrow, &weight, None)), "x");
        let bias = tensor(&[3], &[0.0; 3]);
        assert_eq!(name(linear(&x, &weight, Some(&bias))), "bias");
        let empty = tensor(&[], &[]);
        assert_eq!(name(linear(&x, &weight, Some(&empty))), "bias");
    }

    fn assert_close(found: &[f32], expected: &[f32]) {
        assert_eq!(found.len(), expected.len());
        for (a, b) in found.iter().zip(expected) {
            assert!((a - b).abs() < 1e-5, "{found:?} vs {expected:?}");
        }
    }

    #[test]
    fn layer_norm_gives_each_row_zero_mean_and_unit_variance() -> Result<(), Error> {
        // Row (1, 2, 3, 4): mean 2.5, variance 1.25 (divided by 4, not 3).
        let x = tensor(&[1, 4], &[1.0, 2.0, 3.0, 4.0]);
        let one = tensor(&[4], &[1.0; 4]);
        let zero = tensor(&[4], &[0.0; 4]);
        let y = layer_norm(&x, &one, &zero, 0.0)?;
        assert_eq!(y.shape, [1, 4]);
        assert_close(&y.data, &[-1.341_641, -0.447_214, 0.447_214, 1.341_641]);
        Ok(())
    }

    #[test]
    fn layer_norm_scales_then_shifts() -> Result<(), Error> {
        let x = tensor(&[1, 4], &[1.0, 2.0, 3.0, 4.0]);
        let weight = tensor(&[4], &[2.0; 4]);
        let bias = tensor(&[4], &[1.0; 4]);
        let y = layer_norm(&x, &weight, &bias, 0.0)?;
        assert_close(&y.data, &[-1.683_282, 0.105_573, 1.894_427, 3.683_282]);
        Ok(())
    }

    #[test]
    fn layer_norm_treats_each_row_on_its_own() -> Result<(), Error> {
        let x = tensor(&[2, 4], &[1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]);
        let one = tensor(&[4], &[1.0; 4]);
        let zero = tensor(&[4], &[0.0; 4]);
        let y = layer_norm(&x, &one, &zero, 0.0)?;
        // Scaling a row scales its mean and spread alike, so the rows agree.
        assert_close(&y.data[..4], &y.data[4..]);
        Ok(())
    }

    #[test]
    fn layer_norm_of_a_constant_row_is_the_bias() -> Result<(), Error> {
        // Zero variance: only `eps` keeps the division finite.
        let x = tensor(&[1, 3], &[5.0; 3]);
        let weight = tensor(&[3], &[2.0; 3]);
        let bias = tensor(&[3], &[0.5, -1.0, 3.0]);
        let y = layer_norm(&x, &weight, &bias, 1e-5)?;
        assert_close(&y.data, &[0.5, -1.0, 3.0]);
        Ok(())
    }

    #[test]
    fn layer_norm_handles_no_rows_and_empty_rows() -> Result<(), Error> {
        let empty = tensor(&[0], &[]);
        let y = layer_norm(&tensor(&[3, 0], &[]), &empty, &empty, 1e-5)?;
        assert_eq!((y.shape, y.data), (vec![3, 0], vec![]));
        let one = tensor(&[2], &[1.0; 2]);
        let y = layer_norm(&tensor(&[0, 2], &[]), &one, &one, 1e-5)?;
        assert_eq!((y.shape, y.data), (vec![0, 2], vec![]));
        Ok(())
    }

    #[test]
    fn layer_norm_names_the_tensor_with_the_wrong_shape() {
        let x = tensor(&[2, 4], &[0.0; 8]);
        let good = tensor(&[4], &[0.0; 4]);
        let short = tensor(&[3], &[0.0; 3]);
        let name = |result: Result<Tensor, Error>| match result {
            Err(Error::Shape { name, .. }) => name,
            _ => String::new(),
        };
        assert_eq!(name(layer_norm(&x, &short, &good, 1e-5)), "bias");
        assert_eq!(name(layer_norm(&x, &good, &short, 1e-5)), "bias");
        let wide = tensor(&[5], &[0.0; 5]);
        assert_eq!(name(layer_norm(&x, &wide, &wide, 1e-5)), "x");
        let flat = tensor(&[8], &[0.0; 8]);
        assert_eq!(name(layer_norm(&flat, &good, &good, 1e-5)), "x");
        let matrix = tensor(&[2, 2], &[0.0; 4]);
        assert_eq!(name(layer_norm(&x, &matrix, &good, 1e-5)), "weight");
    }

    #[test]
    fn gelu_matches_known_values() {
        // 0.5 * x * (1 + erf(x / sqrt(2))), computed in double precision.
        let x = tensor(&[2, 4], &[0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 3.0]);
        let y = gelu(&x);
        assert_eq!(y.shape, [2, 4]);
        assert_close(
            &y.data,
            &[
                0.0,
                0.841_344_7,
                -0.158_655_25,
                1.954_499_7,
                -0.045_500_26,
                0.345_731_23,
                -0.154_268_77,
                2.995_950_3,
            ],
        );
    }

    #[test]
    fn gelu_passes_large_values_and_flattens_very_negative_ones() {
        let y = gelu(&tensor(&[1, 2], &[10.0, -10.0]));
        assert_close(&y.data, &[10.0, 0.0]);
    }

    #[test]
    fn gelu_of_an_empty_tensor_is_empty() {
        let y = gelu(&tensor(&[0, 3], &[]));
        assert_eq!((y.shape, y.data), (vec![0, 3], vec![]));
    }

    #[test]
    fn softmax_rows_sum_to_one_and_follow_the_values() {
        let y = softmax_rows(&tensor(&[2, 3], &[1.0, 2.0, 3.0, 0.0, 0.0, 0.0]));
        assert_eq!(y.shape, [2, 3]);
        assert_close(
            &y.data,
            &[
                0.090_030_57,
                0.244_728_47,
                0.665_240_96,
                1.0 / 3.0,
                1.0 / 3.0,
                1.0 / 3.0,
            ],
        );
    }

    #[test]
    fn softmax_rows_survives_large_values() {
        // Without subtracting the row maximum, exp(1000) overflows to infinity.
        let y = softmax_rows(&tensor(&[1, 2], &[1000.0, 1001.0]));
        assert_close(&y.data, &[0.268_941_42, 0.731_058_6]);
    }

    #[test]
    fn softmax_rows_gives_masked_entries_zero_weight() {
        // Attention masks future positions with negative infinity.
        let y = softmax_rows(&tensor(
            &[1, 3],
            &[0.0, f32::NEG_INFINITY, f32::NEG_INFINITY],
        ));
        assert_close(&y.data, &[1.0, 0.0, 0.0]);
    }

    #[test]
    fn softmax_rows_of_an_empty_tensor_is_empty() {
        let y = softmax_rows(&tensor(&[0, 3], &[]));
        assert_eq!((y.shape, y.data), (vec![0, 3], vec![]));
    }

    #[test]
    fn softmax_rows_of_zero_width_rows_is_empty() {
        let y = softmax_rows(&tensor(&[2, 0], &[]));
        assert_eq!((y.shape, y.data), (vec![2, 0], vec![]));
    }

    #[test]
    fn softmax_rows_treats_a_tensor_with_no_dimensions_as_one_row() {
        let y = softmax_rows(&tensor(&[], &[7.0]));
        assert_eq!(y.shape, Vec::<usize>::new());
        assert_close(&y.data, &[1.0]);
    }

    #[test]
    fn softmax_rows_works_along_the_last_dimension_of_a_larger_tensor() {
        let x = tensor(&[2, 1, 2], &[0.0, 0.0, 1000.0, 1001.0]);
        let y = softmax_rows(&x);
        assert_eq!(y.shape, [2, 1, 2]);
        assert_close(&y.data, &[0.5, 0.5, 0.268_941_42, 0.731_058_6]);
    }

    #[test]
    fn add_sums_matching_tensors_value_by_value() -> Result<(), Error> {
        let a = tensor(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let b = tensor(&[2, 2], &[10.0, 20.0, 30.0, 40.0]);
        let sum = add(&a, &b)?;
        assert_eq!(sum.shape, [2, 2]);
        assert_eq!(sum.data, [11.0, 22.0, 33.0, 44.0]);
        Ok(())
    }

    #[test]
    fn add_reports_a_different_shape_and_accepts_empty_tensors() -> Result<(), Error> {
        let a = tensor(&[2, 2], &[0.0; 4]);
        let flat = tensor(&[4], &[0.0; 4]);
        assert!(matches!(
            add(&a, &flat),
            Err(Error::Shape { name, expected, found })
                if name == "b" && expected == [2, 2] && found == [4]
        ));
        let empty = add(&tensor(&[0, 3], &[]), &tensor(&[0, 3], &[]))?;
        assert_eq!((empty.shape, empty.data), (vec![0, 3], vec![]));
        Ok(())
    }
}
