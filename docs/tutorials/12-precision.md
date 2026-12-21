# 12. Preserve precision and animation timing

**Goal** — keep adjacent 16-bit samples distinct, inspect stored dimensions and check a short animation against a memory budget. Run `cargo add plimzi --path ../plimzi --features formats` in the lab.

A sensor may distinguish 256 from 257. Both values become 1 if you simply discard the low byte. Use a 16-bit container for those measurements. For the animation, build separate 8-bit display pixels.

```rust
use plimzi::core::{Image, PixelFormat};
use plimzi::imgcodecs::{
    AnimationFrame, DecodeLimits, Format, Image16, decode16, decode_animation,
    encode16, encode_gif, metadata,
};
use std::time::Duration;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = DecodeLimits { input_bytes: 4096, raster_bytes: 8 };
    let data = Image16 { width: 2, height: 1, channels: 1, samples: vec![256, 257] };
    let png = encode16(&data, Format::Png)?;
    let info = metadata(&png, limits, 1024)?;
    assert_eq!((info.width, info.height, info.orientation), (2, 1, 1));
    assert_eq!(decode16(&png, limits)?, data);

    let mut frames = Vec::new();
    for (red, ms) in [(0, 40), (255, 90)] {
        frames.push(AnimationFrame {
            image: Image::from_vec(1, 1, PixelFormat::Rgba8, vec![red, 0, 0, 255])?,
            delay: Duration::from_millis(ms),
        });
    }
    let gif = encode_gif(&frames)?;
    let decoded = decode_animation(&gif, limits, 2)?;
    assert_eq!(decoded, frames);
    println!("{} frames, {:?}", decoded.len(), decoded[0].delay + decoded[1].delay);
    assert!(decode_animation(&gif, limits, 1).is_err());
    Ok(())
}
```

**Check your result.** Two RGBA frames with one pixel each require eight bytes of output. Their total display time is 130 ms. GIF stores time in 10 ms units. The encoder rejects a 45 ms frame and may quantize colors or transparency. Use the separate frame limit to bound the number of returned objects. Decoder scratch buffers, metadata and a lookahead frame can use extra memory.

**Try it.** Lower the raster budget to seven bytes. The PNG still fits but the animation fails. Switch the sensor format to TIFF and restore the original budget. EXIF orientation 1 is the default without a rotation tag. Reading metadata leaves the image in stored orientation.
