# 1. Your first image

**Goal** — turn a row of red, green and blue pixels into a grayscale image, then save and read it in memory. This uses the default features.

To start with a photo from disk, see [Load JPEG and PNG files](04-codecs.md).

An image has a width, a height, a pixel format and some bytes. In RGB8 each pixel takes three bytes in red, green, blue order. A 3×1 row therefore needs nine bytes. `Image::from_vec` checks this and takes ownership of the vector. Passing `view()` lets a function read the pixels while you keep the image.

```rust
use plimzi::core::{Image, PixelFormat};
use plimzi::imgcodecs::{decode_netpbm, encode_netpbm};
use plimzi::imgproc::grayscale;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let colors = Image::from_vec(3, 1, PixelFormat::Rgb8, vec![
        255, 0, 0,   0, 255, 0,   0, 0, 255,
    ])?;
    let gray = grayscale(colors.view())?;
    println!("{:?}", gray.as_bytes());
    assert_eq!(gray.as_bytes(), [76, 150, 29]);

    let mut file = Vec::new();
    encode_netpbm(gray.view(), &mut file)?;
    let restored = decode_netpbm(&file, 3)?;
    assert_eq!(restored, gray);
    Ok(())
}
```

**Check your result.** The program prints `[76, 150, 29]`. The green pixel is brightest because its contribution to luma is 58.7%. The question mark passes an error back to `main`. The assertions check the calculated pixels and the decoded file.

**Try it.** Add `std::fs::write("primaries.pgm", &file)?;` before decoding to save the binary PGM in the lab directory. Change the decoder limit from 3 to 2. You should see a limit error because the decoded row needs three bytes. Restore the limit before continuing.
