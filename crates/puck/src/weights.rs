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
