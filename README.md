# Plimzi

Plimzi is an early native Rust computer vision library. The default build has no external dependencies. The first pipeline reads a binary 8-bit PPM or PGM image, converts it to grayscale, applies a 3×3 box blur, and saves it at half size as PGM. The example accepts up to 32 MiB of input and uses nearest-neighbor resizing.

With Rust 1.85 or newer, run the example from the workspace root.

```sh
printf 'P6\n2 1\n255\n\377\000\000\000\377\000' > /tmp/plimzi-demo.ppm
cargo run --example pipeline -- /tmp/plimzi-demo.ppm /tmp/plimzi-demo.pgm
cargo test --workspace
```

The [roadmap](ROADMAP.md) maps OpenCV's main and contrib modules to Rust implementation phases and defines the release criteria. The name and license are proposals for the eventual public release.

Enable `formats` for pure Rust PNG, JPEG, TIFF, GIF and WebP via the
`image` crate. Decode accepts the first frame as Gray8, RGB8 or straight
RGBA8 and applies separate input and raster byte limits. Scratch and metadata
allocations are codec-dependent. Orientation, profiles and animation are
not applied. JPEG drops precision and rejects alpha. GIF can quantize colors.
Use RGB or RGBA for GIF and WebP output.

```sh
cargo run --features formats --example transcode -- input.jpg gray.png
cargo test --workspace --all-features
```
