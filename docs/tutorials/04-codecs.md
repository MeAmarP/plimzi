# 4. Work with PNG

**Goal** — preserve a transparent pixel and reject an oversized raster before allocating the output.

In the lab, run `cargo add plimzi --path ../plimzi --features formats`. This enables the pure Rust still-image codecs.

```rust
use plimzi::core::{Image, PixelFormat};
use plimzi::imgcodecs::{CodecError, DecodeLimits, Format, decode, encode};
use plimzi::imgproc::grayscale;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let image = Image::from_vec(2, 1, PixelFormat::Rgba8, vec![
        255, 0, 0, 0,   0, 255, 0, 255,
    ])?;
    let png = encode(image.view(), Format::Png)?;
    let limits = DecodeLimits { input_bytes: 4096, raster_bytes: 8 };
    let decoded = decode(&png, limits)?;
    assert_eq!(decoded, image);

    let smaller = DecodeLimits { raster_bytes: 7, ..limits };
    assert!(matches!(decode(&png, smaller), Err(CodecError::LimitExceeded)));
    let gray = grayscale(decoded.view())?;
    println!("{:?}", gray.as_bytes());
    assert_eq!(gray.as_bytes(), [76, 150]);
    Ok(())
}
```

**Check your result.** The first pixel stores red with zero opacity. PNG preserves both values. Grayscale ignores alpha, so the hidden red still contributes 76. Composite onto your intended background first if you want visible brightness.

The two limits apply to the encoded input and decoded pixels. Metadata and decoder scratch allocations are separate. When reading a file, bound the initial read too. The repository's `examples/transcode.rs` demonstrates this with `Read::take`.

**Try it.** Change the encoder to JPEG. The RGBA input should fail because JPEG cannot store its alpha. Encode the grayscale result as JPEG instead and compare its decoded values with a tolerance.
