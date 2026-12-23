# Release readiness

The feature branch is pre-alpha. The 15 Rust packages inherit the repository
URL, minimum Rust version, Apache-2.0 license, README, keywords, categories
and disabled publication setting. Each crate directory carries a copy of
[LICENSE](../LICENSE) so every archive includes the license text. Record
changes in the [changelog](../CHANGELOG.md). The facade requests
all features for generated API documentation. Use the [implementation
checklist](implementation.md) and [coverage map](../COVERAGE.md) to decide
which workflows could be advertised.

## Platform matrix

| Target | Automated evidence | Additional verification |
| --- | --- | --- |
| Linux x86-64 | Rust 1.85.1 and stable, default and all features, local package verification, nightly Miri and short fuzz run | Vulkan on Intel UHD and RTX A5000 Laptop, CUDA and video codecs on NVIDIA. V4L2 needs a selected device. |
| Linux x86 (32-bit) | Rust 1.85.1 i686 musl binaries on an x86-64 host. CPU segmentation, detection and tracking integration plus image processing, DNN, detection and video unit tests | Other modules and legacy physical CPUs unverified |
| Windows x86-64 | Rust 1.85.1 and stable, default and all features | DX12 device results pending |
| Linux ARM64 | Native Ubuntu ARM64 CI on Rust 1.85.1 and stable | [FastCV worker](../adapters/README.md) needs a separate SDK and supported device |
| WebAssembly | JS bridge on Node | Native GPU and CUDA adapters excluded |

Stable CI also checks luma on each hardware adapter exposed by the runner.
A runner with no GPU prints a skip message and supplies no hardware evidence.
The mandatory release test still fails without a hardware adapter. See
[bindings CI](../.github/workflows/bindings.yml) for runtime versions.
Octave exercises the MEX wrapper. MATLAB verification remains open.

## Migration from earlier checkouts

* Existing default grayscale calls keep scalar behavior. To select a backend,
  pass an explicit fallback policy as in [lesson 19](tutorials/19-backends.md).
* The native loader still accepts static row networks. Check input and output
  shapes when using NCHW. Python ONNX Runtime and LiteRT extras accept a
  different model set. See [model support](../COVERAGE.md#models-dependencies-and-fixtures).
* Oversized GIF subframes can now return `CodecError::LimitExceeded`. Handle
  the error before displaying frames or retaining partial results.
* Pin a revision and rebuild native wrappers together. Review signatures,
  serialized records, feature defaults, MSRV and numerical tolerances at
  each update. Before stabilizing an API, define its SemVer boundary and
  include migration steps with each breaking release.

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
   before publishing. A preliminary `cargo search plimzi` returned no
   matches on 2026-12-21. A search reserves no names.
5. The project license is [Apache-2.0](../LICENSE). Obtain approval for the
   contribution terms and [notices](../NOTICES.md).
   Establish private reporting and conduct contacts. Record module owners
   and a downstream pilot for each supported backend.
6. Record API compatibility, a changelog and rollback instructions. After
   owner approval, verify registry packages and generated documentation
   in a fresh consumer before announcing support.
