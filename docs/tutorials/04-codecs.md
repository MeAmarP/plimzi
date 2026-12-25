# 4. Load JPEG and PNG files

**Goal** — open two photos from disk, inspect their dimensions and convert them to grayscale.

| JPEG · 600 × 400 | PNG · 451 × 300 |
| --- | --- |
| ![A cup of coffee on a saucer](../images/coffee.jpg) | ![Chelsea the cat](../images/chelsea.png) |

Both [CC0 photos](../../NOTICES.md#data-and-tools) are in `docs/images/`. From the Plimzi checkout, run [transcode](../../examples/transcode.rs) with fresh output paths. It overwrites existing output files.

```sh
cargo run --features formats --example transcode -- docs/images/coffee.jpg coffee-gray.png
cargo run --features formats --example transcode -- docs/images/chelsea.png cat-gray.png
```

Open the two output PNGs. Each should have the same dimensions as its original, with one gray value per pixel.

## Read the files in Rust

In [plimzi-lab](../README.md#set-up-once), run `cargo add plimzi --path ../plimzi --features formats`. Paste this program into `src/main.rs` and run `cargo run -- ../plimzi/docs/images`. The argument tells the program where to find the photos. From the checkout root the default directory is `docs/images`.

```rust
use plimzi::core::PixelFormat;
use plimzi::imgcodecs::{DecodeLimits, decode};
use std::{fs::File, io::Read, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args_os().nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("docs/images"));
    let limits = DecodeLimits { input_bytes: 32 << 20, raster_bytes: 128 << 20 };

    for (name, size) in [("coffee.jpg", (600, 400)), ("chelsea.png", (451, 300))] {
        let mut bytes = Vec::new();
        File::open(dir.join(name))?
            .take(limits.input_bytes as u64 + 1)
            .read_to_end(&mut bytes)?;
        let image = decode(&bytes, limits)?;
        let view = image.view();
        println!("{name}: {} × {} {:?}", view.width(), view.height(), view.format());
        assert_eq!((view.width(), view.height()), size);
        assert_eq!(view.format(), PixelFormat::Rgb8);
    }
    Ok(())
}
```

**Check your result.** Both files decode to `Rgb8`. The decoder recognizes the format from the bytes, so the same call handles either file. The read stops after 32 MiB plus one byte. That extra byte lets `decode` detect an oversized file. The decoded pixels have a separate 128 MiB budget.

**Try it.** Replace a filename and its expected dimensions with your own. A grayscale image can return `Gray8` and a PNG with transparency can return `Rgba8`. Adjust the format assertion to match.

## Preserve transparency in PNG

Replace the program with this two-pixel test and run `cargo run` in the lab. It checks that PNG preserves transparency and that the decoder rejects a raster exceeding its budget.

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

Two RGBA pixels need eight bytes. Lowering the raster limit to seven triggers `LimitExceeded`. Metadata and decoder scratch allocations are separate.

**Try it.** Change the encoder to JPEG. The RGBA input should fail because JPEG cannot store its alpha. Encode the grayscale result as JPEG instead and compare its decoded values with a tolerance.
