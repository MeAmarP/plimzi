# 11. Store a crop and move it half a pixel

**Goal** — separate storage layout from image content, then predict what interpolation does to the edge. This lesson uses the default features. Review lesson 2 if you are unfamiliar with strides.

The row stride is three bytes. Only the first two bytes on each row belong to the crop. The value 255 represents padding and should never affect the answer.

```rust
use plimzi::core::{ImageView, PixelFormat, storage};
use plimzi::imgproc::{resize_bilinear, warp_affine};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let view = ImageView::from_bytes(2, 2, PixelFormat::Gray8, 3, &[40, 80, 255, 120, 160])?;
    let bytes = storage::encode_image(view)?;
    let image = storage::decode_image(&bytes, 4)?;
    assert_eq!(image.as_bytes(), [40, 80, 120, 160]);
    assert!(storage::decode_image(&bytes, 3).is_err());

    let tiny = resize_bilinear(image.view(), 1, 1)?;
    assert_eq!(tiny.as_bytes(), [100]);
    let inverse = [[1., 0., -0.5], [0., 1., 0.5]];
    let row = warp_affine(image.view(), 2, 1, inverse)?;
    println!("{:?}", row.as_bytes());
    assert_eq!(row.as_bytes(), [40, 100]);
    Ok(())
}
```

**Check your result.** The one-pixel resize samples the center, averaging all four values. The affine matrix maps output coordinates back into the source. Pixel (0, 0) samples (−0.5, 0.5), halfway between the left column's average of 80 and the zero border. The second pixel sees the center again.

**Try it.** Replace −0.5 with 0. The result becomes 80 and 120. Then use `gaussian_blur(image.view(), 1.0)?` from `plimzi::imgproc` before warping. Observe how the brightest and darkest values move closer together.

The storage record includes a version, pixel type and dimensions. The four-byte limit covers the payload. Use PNG for sharing an image with other applications.
