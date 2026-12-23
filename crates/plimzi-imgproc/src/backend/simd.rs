use super::{BackendError, GrayscaleBackend, Image, ImageView, PixelFormat, Transfer};
use wide::u32x8;

/// Eight-pixel luma arithmetic using the CPU lanes available at build time.
#[derive(Debug, Clone, Copy)]
pub struct Simd;

impl GrayscaleBackend for Simd {
    fn device(&self) -> &str {
        "CPU (wide)"
    }
    fn transfer(&self, _: ImageView<'_>) -> Option<Transfer> {
        Some(Transfer::Host)
    }
    fn convert(&self, input: ImageView<'_>) -> Result<Image, BackendError> {
        let c = input.format().channels();
        if c == 1 {
            return Ok(crate::grayscale(input)?);
        }
        let mut out = Image::zeros(input.width(), input.height(), PixelFormat::Gray8)?;
        for (y, row) in out
            .as_bytes_mut()
            .chunks_exact_mut(input.width())
            .enumerate()
        {
            let src = input.row(y).unwrap();
            if c == 3 {
                convert_row::<3>(src, row)
            } else {
                convert_row::<4>(src, row)
            }
        }
        Ok(out)
    }
}

fn convert_row<const C: usize>(src: &[u8], row: &mut [u8]) {
    let c = C;
    let mut chunks = src.chunks_exact(8 * c);
    for (dst, pixels) in row.chunks_exact_mut(8).zip(&mut chunks) {
        let load = |k: usize| u32x8::new(std::array::from_fn(|i| u32::from(pixels[i * c + k])));
        let sum = load(0) * u32x8::splat(299)
            + load(1) * u32x8::splat(587)
            + load(2) * u32x8::splat(114)
            + u32x8::splat(500);
        dst.copy_from_slice(&sum.to_array().map(|v| (v / 1000) as u8));
    }
    let end = row.len() / 8 * 8;
    let tail = &mut row[end..];
    for (v, p) in tail.iter_mut().zip(chunks.remainder().chunks_exact(c)) {
        *v = ((299 * u32::from(p[0]) + 587 * u32::from(p[1]) + 114 * u32::from(p[2]) + 500) / 1000)
            as u8;
    }
}

#[test]
fn matches_scalar_for_all_tails_and_strides() {
    for format in [PixelFormat::Gray8, PixelFormat::Rgb8, PixelFormat::Rgba8] {
        for w in 1..=35 {
            let stride = w * format.channels() + 7;
            let bytes: Vec<_> = (0..stride * 13).map(|i| (i * 79 + i / 9) as u8).collect();
            let view = ImageView::from_bytes(w, 13, format, stride, &bytes).unwrap();
            assert_eq!(Simd.convert(view).unwrap(), crate::grayscale(view).unwrap());
        }
    }
}
