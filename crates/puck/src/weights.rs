//! Reading `model.safetensors` into plain row-major `f32` tensors.

use std::collections::HashMap;

use safetensors::{Dtype, SafeTensors};

use crate::error::Error;

/// A dense, row-major tensor of `f32`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Tensor {
    /// The size of each dimension.
    pub shape: Vec<usize>,
    /// The values, last dimension fastest.
    pub data: Vec<f32>,
}

/// Read every tensor in a safetensors file, by name.
///
/// # Errors
///
/// Returns [`Error::SafeTensors`] if `bytes` is not a valid safetensors file,
/// and [`Error::UnsupportedDtype`] for a tensor that is not `f32`.
pub fn read_tensors(bytes: &[u8]) -> Result<HashMap<String, Tensor>, Error> {
    SafeTensors::deserialize(bytes)?
        .iter()
        .map(|(name, view)| {
            if view.dtype() != Dtype::F32 {
                return Err(Error::UnsupportedDtype {
                    name: name.to_string(),
                    dtype: view.dtype().to_string(),
                });
            }

            let shape = view.shape().to_vec();
            // `deserialize` checked that the byte count is the shape times
            // four, so no bytes are left over.
            let (chunks, _) = view.data().as_chunks::<4>();
            let data = chunks.iter().map(|&c| f32::from_le_bytes(c)).collect();

            Ok((name.to_string(), Tensor { shape, data }))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use safetensors::tensor::{TensorView, serialize};

    use super::*;

    fn file_with(dtype: Dtype, shape: &[usize], bytes: &[u8]) -> Result<Vec<u8>, Error> {
        let view = TensorView::new(dtype, shape.to_vec(), bytes)?;
        Ok(serialize([("w", view)], None)?)
    }

    #[test]
    fn f32_values_come_back_in_row_major_order() -> Result<(), Error> {
        let values = [1.5_f32, -2.0, 0.25, 8.0, -0.5, 3.0];
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

        let tensors = read_tensors(&file_with(Dtype::F32, &[2, 3], &bytes)?)?;

        assert_eq!(tensors.len(), 1);
        assert_eq!(tensors["w"].shape, [2, 3]);
        assert_eq!(tensors["w"].data, values);
        Ok(())
    }

    #[test]
    fn a_tensor_with_no_elements_is_read_as_empty() -> Result<(), Error> {
        let tensors = read_tensors(&file_with(Dtype::F32, &[0, 4], &[])?)?;
        assert_eq!(tensors["w"].shape, [0, 4]);
        assert_eq!(tensors["w"].data.len(), 0);
        Ok(())
    }

    #[test]
    fn a_tensor_that_is_not_f32_is_reported_by_name_and_type() -> Result<(), Error> {
        for (dtype, bytes) in [(Dtype::F16, vec![0; 2]), (Dtype::F64, vec![0; 8])] {
            let result = read_tensors(&file_with(dtype, &[1], &bytes)?);
            assert!(
                matches!(&result, Err(Error::UnsupportedDtype { name, dtype: found })
                    if name == "w" && *found == dtype.to_string()),
                "{dtype} gave {result:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn bytes_that_are_not_safetensors_are_reported() {
        for bytes in [&b"not a safetensors file"[..], &[], &[0; 8]] {
            assert!(matches!(read_tensors(bytes), Err(Error::SafeTensors(_))));
        }
    }

    #[test]
    fn every_fixture_tensor_is_read_with_the_values_pytorch_saved() -> Result<(), Error> {
        let tensors = read_tensors(include_bytes!("../tests/fixtures/tiny/model.safetensors"))?;

        // layers * (3 * heads + 10) + 6
        assert_eq!(tensors.len(), 38);
        let table = &tensors["token_table.weight"];
        assert_eq!(table.shape, [11, 8]);
        assert_eq!(table.data.len(), 88);
        // Values printed by `safetensors.torch.load_file` in Python.
        assert!((table.data[0] - -1.125_839_8).abs() < 1e-7);
        assert!((tensors["blocks.1.norm2.bias"].data[7] - 0.148_755_4).abs() < 1e-7);
        Ok(())
    }
}
