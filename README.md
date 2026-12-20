# Plimzi

Plimzi is an early native Rust computer vision library. The default build has no external dependencies. The first pipeline reads a binary 8-bit PPM or PGM image, converts it to grayscale, applies a 3×3 box blur, and saves it at half size as PGM. The example accepts up to 32 MiB of input and uses nearest-neighbor resizing.

With Rust 1.85 or newer, run the example from the workspace root.

```sh
printf 'P6\n2 1\n255\n\377\000\000\000\377\000' > /tmp/plimzi-demo.ppm
cargo run --example pipeline -- /tmp/plimzi-demo.ppm /tmp/plimzi-demo.pgm
cargo test --workspace
```

The [roadmap](ROADMAP.md) maps OpenCV's main and contrib modules to Rust implementation phases and defines the release criteria. The name and license are proposals for the eventual public release.
