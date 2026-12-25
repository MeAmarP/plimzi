# Release readiness

The feature branch is pre-alpha. The 15 Rust packages inherit the repository
URL, minimum Rust version, Apache-2.0 license, README, keywords, categories
and disabled publication setting. Each crate directory carries a copy of
[LICENSE](../LICENSE) so every archive includes the license text. Record
changes in the [changelog](../CHANGELOG.md). The facade requests
all features for generated API documentation. Use the [implementation
checklist](implementation.md) and [coverage map](../COVERAGE.md) to decide
which workflows could be advertised.

## Alpha scope

The proposed Rust release is `0.1.0-alpha.1`. Use Rust 1.85.1 or newer.
The following CPU workflows are candidates for support once the checklist
below is complete. The [coverage map](../COVERAGE.md) records wider
experimental functionality.

| Workflow | Input and behavior | Example | Evidence |
| --- | --- | --- | --- |
| Default pipeline | Binary 8-bit PPM or PGM, grayscale, 3×3 box blur, nearest-neighbor resize and PGM output | `pipeline` | [Pipeline checks](../tests/pipeline.rs) |
| Conversion with `formats` | 8-bit grayscale or RGB JPEG or PNG to grayscale PNG | `transcode` | [Codec checks](../crates/plimzi-imgcodecs/src/formats.rs) |
| Measurement with `formats` | Grayscale conversion, Otsu thresholding, 3×3 opening and eight-connected region statistics | `measure` | [Processing checklist](fundamentals.md) |

These workflows use owned images and checked views. Record the exact
fixture, reference result and tolerance for each release claim. Other
codecs, advanced vision modules, hardware backends and bindings remain
experimental. Python has its own distribution and version.

## Platform matrix

| Target | Automated evidence | Additional verification |
| --- | --- | --- |
| Linux x86-64 | Rust 1.85.1 and stable, default and all features, local package verification, short nightly fuzz run | Vulkan on Intel UHD and RTX A5000 Laptop, CUDA and video codecs on NVIDIA. V4L2 needs a selected device. |
| Linux x86 (32-bit) | Rust 1.85.1 i686 musl binaries on an x86-64 host. CPU segmentation, detection and tracking integration plus image processing, DNN, detection and video unit tests | Other modules and legacy physical CPUs unverified |
| Windows x86-64 | Rust 1.85.1 and stable, default and all features | DX12 device results pending |
| Linux ARM64 | Native Ubuntu ARM64 CI on Rust 1.85.1 and stable | [FastCV worker](../adapters/README.md) needs a separate SDK and supported device |

Stable CI also checks luma on each hardware adapter exposed by the runner.
A runner with no GPU prints a skip message and supplies no hardware evidence.
The mandatory release test still fails without a hardware adapter. See
[Python CI](../.github/workflows/bindings.yml) for runtime versions.

## Migration from earlier checkouts

* Existing default grayscale calls keep scalar behavior. To select a backend,
  pass an explicit fallback policy as in [lesson 19](tutorials/19-backends.md).
* The native loader still accepts static row networks. Check input and output
  shapes when using NCHW. Python ONNX Runtime and LiteRT extras accept a
  different model set. See [model support](../COVERAGE.md#models-dependencies-and-fixtures).
* Oversized GIF subframes can now return `CodecError::LimitExceeded`. Handle
  the error before displaying frames or retaining partial results.
* Pin a revision and rebuild the Python extension from it. Review signatures,
  serialized records, feature defaults, MSRV and numerical tolerances at
  each update. Before stabilizing an API, define its SemVer boundary and
  include migration steps with each breaking release.

## Alpha verification on 2026-12-23

The local candidate used the Rust sources from `0736098` with the
`0.1.0-alpha.1` manifests and lockfiles on Linux x86-64 with Rust 1.100.1.
Both runs of [compare.sh](../reference/compare.sh) passed against the
[pinned revisions](../reference/inventory.json) for OpenCV 5.1.0 and 4.14.0.
Each run matched the default pipeline output byte for byte, verified the
fruit mask contained 113,682 foreground pixels and completed the filter,
motion, depth, media, CPU adapter, detail and cascade checks.

In an isolated copy with `publish = ["crates-io"]`, Cargo verified all 15
packages with `cargo publish --workspace --dry-run --locked --registry crates-io`.
The dry run skipped every upload. Repeat verification on the final release
revision and check registry installation after publication.

## Candidate checklist

1. Select supported workflows and maintainers. Attach the reference tag,
   operation, input contract, tolerance and test results to each claim.
   Leave any unverified configurations experimental.
2. Run [contributor checks](../CONTRIBUTING.md), both pinned reference
   comparisons, the [reader checks](../fuzz/README.md), [FFI review](ffi.md)
   and the [hardware benchmarks](../reference/BENCHMARKS.md). Save compiler,
   target, driver versions and regression results for the release revision.
3. Inspect `cargo package --list -p plimzi` and all sibling archives.
   Verify the dependency order in a clean consumer. Local packages use
   path patches. Confirm registry resolution separately before distribution.
4. Confirm the public name and availability of every package immediately
   before publishing. On 2026-12-23 the crates.io API returned HTTP 404
   for all 15 exact names in the package order below. This reserves no names.
5. The owner approved the [contribution terms](../CONTRIBUTING.md) and
   [notices](../NOTICES.md) for the `0.1.0-alpha.1` source release.
   @MeAmarP maintains all 15 Rust crates and monitors
   [private vulnerability reports](../SECURITY.md). GitHub reporting was
   enabled and verified on 2026-12-23. Designate a confidential
   [conduct contact](../CODE_OF_CONDUCT.md) and record a downstream
   pilot for each supported backend before claiming support.
6. Record API compatibility, a changelog and rollback instructions. After
   owner approval, verify registry packages and generated documentation
   in a fresh consumer before announcing support.

## Package order and verification

Use a clean checkout of the approved revision. All internal dependencies
pin `=0.1.0-alpha.1`, including optional ones. Run `bash reference/package.sh`
to verify the local archives. After approval, enable publication in the
workspace manifest and repeat the checks on the final revision.

Publish in the groups below, waiting for each dependency to resolve from
crates.io before continuing. Run `cargo publish --dry-run --locked -p NAME`
for each package immediately before its approved upload.

1. `plimzi-core`
2. `plimzi-imgproc`, `plimzi-imgcodecs`, `plimzi-dnn`, `plimzi-ml`
3. `plimzi-contrib`, `plimzi-features`, `plimzi-geometry`, `plimzi-gapi`, `plimzi-video`
4. `plimzi-photo`, `plimzi-objdetect`, `plimzi-ptcloud`, `plimzi-cuda`
5. `plimzi`

After the facade is available, use a fresh directory outside this checkout
with no Cargo source overrides. Run these commands from the checkout root
on Linux, using a known JPEG fixture as `input.jpg`.

```sh
consumer=$(mktemp -d)
cargo new --bin --name alpha_consumer "$consumer/app"
cp examples/transcode.rs "$consumer/app/src/main.rs"
cargo add --manifest-path "$consumer/app/Cargo.toml" 'plimzi@=0.1.0-alpha.1' --features formats
cargo run --manifest-path "$consumer/app/Cargo.toml" -- input.jpg "$consumer/gray.png"
cargo tree --manifest-path "$consumer/app/Cargo.toml" --locked
```

Check the output dimensions and grayscale values against the fixture.
Confirm every Plimzi dependency came from the registry at the intended
version. Check the versioned docs.rs pages for all 15 packages and follow
the facade links to the image, codec and processing APIs before announcing.

## Recovery

If an upload fails, pause the release and record which versions are
available. Resume only after confirming the published dependencies match
the approved revision. If a published artifact needs changing, prepare a
new alpha version and update all exact pins and lockfiles together.
For a broken release, notify users, assess which versions to yank with the
owners and start with the facade to avoid breaking new resolutions.
Existing lockfiles can still select a yanked version. For this first alpha,
restore the application's previous manifest and lockfile or return to a
known working Git revision, then rebuild and check the affected workflow.
