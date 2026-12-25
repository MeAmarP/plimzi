# Plimzi

[Start the beginner-to-advanced tutorials](docs/README.md) · [Find an image processing method](docs/fundamentals.md) · [Check workflow coverage](COVERAGE.md)

Plimzi is an early native Rust computer vision library. The default build has no external dependencies. The first pipeline reads a binary 8-bit PPM or PGM image, converts it to grayscale, applies a 3×3 box blur, and saves it at half size as PGM. The example accepts up to 32 MiB of input and uses nearest-neighbor resizing.

Python is the only maintained language binding. See the [Python installation and examples](bindings/python/README.md) for the optional PyO3 extension.

With Rust 1.85.1 or newer, run the example from the workspace root.

```sh
printf 'P6\n2 1\n255\n\377\000\000\000\377\000' > /tmp/plimzi-demo.ppm
cargo run --example pipeline -- /tmp/plimzi-demo.ppm /tmp/plimzi-demo.pgm
cargo test --workspace
```

The [roadmap](ROADMAP.md) maps OpenCV's main and contrib modules to Rust implementation phases and defines the release criteria. Plimzi is licensed under the [Apache License 2.0](LICENSE). The name remains a proposal for the eventual public release.

Enable `formats` for pure Rust PNG, JPEG, TIFF, GIF and WebP via the
`image` crate. Decode accepts the first frame as Gray8, RGB8 or straight
RGBA8 and applies separate input and raster byte limits. Scratch and metadata
allocations are codec-dependent. Use `metadata` for EXIF orientation and raw metadata, `decode16` and
`encode16` for 16-bit PNG and TIFF, and `decode_animation` for composited GIF,
APNG and animated WebP frames. `encode_gif` accepts RGBA8 and 10 ms delay
increments. Still decoding retains stored orientation and color values. JPEG drops precision and rejects alpha. GIF can quantize colors.
Use RGB or RGBA for GIF and WebP output.

[Load a JPEG or PNG in Rust](docs/tutorials/04-codecs.md) or try the bundled CC0 photos from the workspace root. Each command writes a grayscale PNG and overwrites an existing output of the same name.

```sh
cargo run --features formats --example transcode -- docs/images/coffee.jpg coffee-gray.png
cargo run --features formats --example transcode -- docs/images/chelsea.png cat-gray.png
cargo test --workspace --all-features
```

## Additional workflows

See the [coverage table](COVERAGE.md) for supported types, model limits,
test evidence and gaps. Optional domains are additive Cargo features.
Enable only the ones your application uses. For example, use
`features = ["features", "geometry"]` for corner detection and planar pose.
The first Rust alpha, `0.1.0-alpha.1`, is in preparation. Cargo publication
is disabled. Try the CPU image workflows from a checkout using the commands
above. See the [proposed alpha scope](docs/release.md#alpha-scope) for the
supported input formats and experimental features.

```sh
cargo run --features formats --example measure -- input.jpg
cargo run --features video --example playback < input.y4m
cargo bench --features gapi --bench pipeline
cargo doc --workspace --all-features --no-deps
```

The measurement example converts to Gray8, applies Otsu thresholding and a
3×3 morphological opening, then reports eight-connected region statistics.
Playback accepts progressive 8-bit YUV4MPEG2 on stdin. It previews luma in
an ANSI terminal or prints frame numbers and nanosecond timestamps when
redirected. FFmpeg can supply a video stream if installed separately.

```sh
ffmpeg -loglevel error -i input.mp4 -pix_fmt yuv420p -f yuv4mpegpipe - | cargo run --features video --example playback
```

Try [local file analysis](docs/tutorials/20-local-media.md) for JPEG and MP4 input with decoded frame-count checks.
Follow [CPU motion tracking](docs/tutorials/23-cpu-vision.md) to convert a local clip into a CSV of tracked regions.
For CPU object detection and tracking, try [YOLOv3-tiny on local images and video frames](docs/tutorials/29-yolo.md).
See [YOLO support through v7](docs/tutorials/30-yolo-family.md) for native v2–v4 tiny models and optional PyTorch, ONNX and OpenCV CPU workers.
See [direct Rust ONNX Runtime inference](docs/tutorials/31-vision-evaluation.md#run-the-same-models-directly-from-rust) for optional CPU detection and segmentation without Python.
[Decode SSD and RT-DETR predictions](docs/tutorials/32-detectors.md) and compare the results with pretrained CPU models on two bundled photos.
For still images, try [object detection with an LBP cascade](docs/tutorials/24-cascade.md).

## Validation

Run `cargo fmt --all --check`, `cargo test --workspace` and
`cargo clippy --workspace --all-features --all-targets -- -D warnings`.
Use `bash reference/package.sh` on a clean Linux checkout to verify archives
against unpublished sibling crates. CI checks Rust 1.85.1 and stable on
Linux x86-64, Linux ARM64 and Windows x86-64. The isolated OpenCV
comparison runs on pull requests or manual dispatch. No system OpenCV
installation is required.

See [development checks](CONTRIBUTING.md), [security reporting](SECURITY.md)
and the [platform and release checklist](docs/release.md).

## License

Plimzi is licensed under the [Apache License, Version 2.0](LICENSE).
See [NOTICES.md](NOTICES.md) for dependency, fixture and tool origins.
