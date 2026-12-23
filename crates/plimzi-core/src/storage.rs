//! Plimzi binary records. Magic PLZ followed by version byte 1, a type byte
//! (1 gray, 2 RGB, 3 RGBA, 4 f64), a rank byte and little-endian u64 extents.
//! Payload is packed row-major, little-endian for f64. Images have shape
//! (height, width). Rank is capped at 32. Decode limits apply to payload bytes.
//! Readers require exactly one record and never deserialize padding.
use crate::{Image, ImageError, ImageView, PixelFormat, numeric::Tensor};
use ImageError::{AllocationFailed, InvalidBufferLength, InvalidParameter, LayoutOverflow};

fn header(tag: u8, shape: &[usize], bytes: usize) -> Result<Vec<u8>, ImageError> {
    if shape.len() > 32 {
        return Err(InvalidParameter);
    }
    let mut out = Vec::new();
    out.try_reserve_exact(
        bytes
            .checked_add(6 + 8 * shape.len())
            .ok_or(LayoutOverflow)?,
    )
    .map_err(|_| AllocationFailed)?;
    out.extend_from_slice(b"PLZ\x01");
    out.extend([tag, shape.len() as u8]);
    for &n in shape {
        out.extend((n as u64).to_le_bytes());
    }
    Ok(out)
}

fn record(input: &[u8], limit: usize) -> Result<(u8, Vec<usize>, &[u8]), ImageError> {
    let [b'P', b'L', b'Z', 1, tag, rank, rest @ ..] = input else {
        return Err(InvalidBufferLength);
    };
    if *rank > 32 {
        return Err(InvalidParameter);
    }
    let (dims, data) = rest
        .split_at_checked(8 * usize::from(*rank))
        .ok_or(InvalidBufferLength)?;
    if data.len() > limit {
        return Err(InvalidBufferLength);
    }
    let mut shape = Vec::with_capacity(usize::from(*rank));
    let mut bytes: usize = match tag {
        1 => 1,
        2 => 3,
        3 => 4,
        4 => 8,
        _ => return Err(InvalidParameter),
    };
    for d in dims.chunks_exact(8) {
        let n = usize::try_from(u64::from_le_bytes(d.try_into().unwrap()))
            .map_err(|_| LayoutOverflow)?;
        if n == 0 {
            return Err(ImageError::EmptyDimensions);
        }
        bytes = bytes.checked_mul(n).ok_or(LayoutOverflow)?;
        shape.push(n);
    }
    if bytes != data.len() {
        return Err(InvalidBufferLength);
    }
    Ok((*tag, shape, data))
}

pub fn encode_image(view: ImageView<'_>) -> Result<Vec<u8>, ImageError> {
    let tag = match view.format() {
        PixelFormat::Gray8 => 1,
        PixelFormat::Rgb8 => 2,
        PixelFormat::Rgba8 => 3,
    };
    let mut out = header(
        tag,
        &[view.height(), view.width()],
        Image::byte_len(view.width(), view.height(), view.format())?,
    )?;
    for y in 0..view.height() {
        out.extend_from_slice(view.row(y).unwrap());
    }
    Ok(out)
}

pub fn decode_image(input: &[u8], max_bytes: usize) -> Result<Image, ImageError> {
    let (tag, shape, data) = record(input, max_bytes)?;
    let &[h, w] = shape.as_slice() else {
        return Err(InvalidParameter);
    };
    let format = match tag {
        1 => PixelFormat::Gray8,
        2 => PixelFormat::Rgb8,
        3 => PixelFormat::Rgba8,
        _ => return Err(InvalidParameter),
    };
    let mut out = Image::zeros(w, h, format)?;
    out.as_bytes_mut().copy_from_slice(data);
    Ok(out)
}

pub fn encode_tensor(tensor: &Tensor<f64>) -> Result<Vec<u8>, ImageError> {
    let mut out = header(4, tensor.shape(), std::mem::size_of_val(tensor.data()))?;
    for v in tensor.data() {
        out.extend(v.to_le_bytes());
    }
    Ok(out)
}

pub fn decode_tensor(input: &[u8], max_bytes: usize) -> Result<Tensor<f64>, ImageError> {
    let (tag, shape, data) = record(input, max_bytes)?;
    if tag != 4 {
        return Err(InvalidParameter);
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(data.len() / 8)
        .map_err(|_| AllocationFailed)?;
    values.extend(
        data.chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().unwrap())),
    );
    Tensor::new(shape, values)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strips_padding_and_checks_every_truncation() {
        let src =
            ImageView::from_bytes(1, 2, PixelFormat::Rgb8, 4, &[1, 2, 3, 99, 4, 5, 6]).unwrap();
        let mut bytes = encode_image(src).unwrap();
        assert_eq!(bytes.len(), 28);
        assert_eq!(
            decode_image(&bytes, 6).unwrap().as_bytes(),
            [1, 2, 3, 4, 5, 6]
        );
        assert!(decode_image(&bytes, 5).is_err());
        assert!(decode_tensor(&bytes, 6).is_err());
        for end in 0..bytes.len() {
            assert!(decode_image(&bytes[..end], 6).is_err());
        }
        bytes.push(0);
        assert!(decode_image(&bytes, 7).is_err());
        bytes[6..14].fill(255);
        assert_eq!(decode_image(&bytes, 7), Err(LayoutOverflow));
    }
    #[test]
    fn preserves_scalars_and_float_bits() {
        for shape in [vec![], vec![1, 1, 1]] {
            let t = Tensor::new(shape, vec![f64::from_bits(0x7ff8000000000001)]).unwrap();
            let bytes = encode_tensor(&t).unwrap();
            let copy = decode_tensor(&bytes, 8).unwrap();
            assert_eq!(copy.shape(), t.shape());
            assert_eq!(copy.data()[0].to_bits(), t.data()[0].to_bits());
            assert!(decode_tensor(&bytes, 7).is_err());
        }
        assert!(encode_tensor(&Tensor::new(vec![1; 33], vec![1.]).unwrap()).is_err());
    }
}
