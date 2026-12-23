//! Borrowed IDX samples and small diagnostic plots.
use plimzi_core::{Image, ImageError, ImageView, PixelFormat};

/// Paired unsigned-byte IDX files in MNIST image/label layout. A sample
/// borrows its raster and the parser never allocates based on header lengths.
#[derive(Debug)]
pub struct Idx<'a> {
    images: &'a [u8],
    labels: &'a [u8],
    width: usize,
    height: usize,
}

fn number(bytes: &[u8], offset: usize) -> Result<usize, ImageError> {
    let v = bytes
        .get(offset..offset + 4)
        .ok_or(ImageError::InvalidBufferLength)?;
    Ok(u32::from_be_bytes([v[0], v[1], v[2], v[3]]) as usize)
}

impl<'a> Idx<'a> {
    pub fn parse(images: &'a [u8], labels: &'a [u8]) -> Result<Self, ImageError> {
        if number(images, 0)? != 2051 || number(labels, 0)? != 2049 {
            return Err(ImageError::UnsupportedFormat);
        }
        let count = number(images, 4)?;
        if number(labels, 4)? != count {
            return Err(ImageError::ShapeMismatch);
        }
        let (height, width) = (number(images, 8)?, number(images, 12)?);
        let length = Image::byte_len(width, height, PixelFormat::Gray8)?
            .checked_mul(count)
            .ok_or(ImageError::LayoutOverflow)?;
        if labels.len() - 8 != count || images.len() - 16 != length {
            return Err(ImageError::InvalidBufferLength);
        }
        Ok(Self {
            images: &images[16..],
            labels: &labels[8..],
            width,
            height,
        })
    }
    pub fn samples(&self) -> impl ExactSizeIterator<Item = (ImageView<'a>, u8)> + 'a {
        let (w, h) = (self.width, self.height);
        self.images
            .chunks_exact(w * h)
            .zip(self.labels.iter().copied())
            .map(move |(bytes, label)| {
                (
                    ImageView::from_bytes(w, h, PixelFormat::Gray8, w, bytes)
                        .expect("validated IDX image"),
                    label,
                )
            })
    }
}

/// Draws a white polyline over black, scaling the range of finite samples
/// to fit the image. Constant series appear at mid-height.
pub fn plot(samples: &[f64], width: usize, height: usize) -> Result<Image, ImageError> {
    if samples.is_empty() || !samples.iter().all(|v| v.is_finite()) {
        return Err(ImageError::InvalidParameter);
    }
    let mut output = Image::zeros(width, height, PixelFormat::Gray8)?;
    let low = samples.iter().copied().fold(f64::INFINITY, f64::min);
    let high = samples.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let scale = low.abs().max(high.abs());
    let mut previous = None;
    for (i, &value) in samples.iter().enumerate() {
        let x = (i as u128 * (width - 1) as u128 / (samples.len() - 1).max(1) as u128) as usize;
        let ratio = if high == low {
            0.5
        } else {
            (high / scale - value / scale) / (high / scale - low / scale)
        };
        let y = (ratio * (height - 1) as f64).round() as usize;
        let point = (x, y);
        plimzi_imgproc::line(output.view_mut(), previous.unwrap_or(point), point, &[255])?;
        previous = Some(point);
    }
    Ok(output)
}

#[test]
fn reads_two_samples_without_copying() {
    let images = b"\0\0\x08\x03\0\0\0\x02\0\0\0\x01\0\0\0\x02abcd";
    let labels = b"\0\0\x08\x01\0\0\0\x02\x01\x09";
    let dataset = Idx::parse(images, labels).unwrap();
    let mut samples = dataset.samples();
    assert_eq!(samples.len(), 2);
    let (sample, label) = samples.nth(1).unwrap();
    assert_eq!(label, 9);
    assert_eq!(sample.row(0).unwrap().as_ptr(), images[18..].as_ptr());
    for end in 0..images.len() {
        assert!(Idx::parse(&images[..end], labels).is_err());
    }
    assert!(Idx::parse(images, &labels[..9]).is_err());
}

#[test]
fn plots_extrema_and_constant_samples() {
    let image = plot(&[-f64::MAX, 0., f64::MAX], 3, 3).unwrap();
    assert_eq!(image.as_bytes(), [0, 0, 255, 0, 255, 0, 255, 0, 0]);
    assert_eq!(
        plot(&[1., 1.], 2, 3).unwrap().as_bytes(),
        [0, 0, 255, 255, 0, 0]
    );
    assert!(plot(&[f64::INFINITY], 1, 1).is_err());
}
