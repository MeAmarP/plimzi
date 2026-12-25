# Plimzi first release checklist

**Target** `0.1.0-alpha.1` · **Proposed tag** `v0.1.0-alpha.1` · **Maintainer** @MeAmarP

**Status** Pre-alpha. Publication is disabled in [Cargo.toml](Cargo.toml).
Use this file to track the first Rust release alongside the [release guide](docs/release.md).
Python packages and vendor adapters have separate release processes.

| Release record | Fill in before closing the checklist |
| --- | --- |
| Release lead and reviewer | Pending |
| Candidate PR and final commit SHA | Pending |
| CI, reference logs and package checksums | Pending |
| Owner approval for publication | Pending |
| Release date, tag and announcement URL | Pending |

Check a box when evidence is available for the recorded commit. If the commit
changes, rerun affected checks and update the record. The [December 23 rehearsal](docs/release.md#alpha-verification-on-2026-12-23)
covered an earlier revision. Its dry run uploaded nothing.

## 1. Resolve first-release decisions

- [ ] Confirm the public project name, version, tag, release lead and reviewer with the owner.
- [ ] Approve the [three CPU workflows](docs/release.md#alpha-scope) below. Keep other functionality experimental, including SSD, RT-DETR, GPU backends and language bindings.
- [ ] Record a downstream pilot for each supported backend with application, target, input, result and contact. Keep unverified configurations out of support claims.
- [ ] Designate a confidential conduct contact and update [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and [CONTRIBUTING.md](CONTRIBUTING.md).
- [ ] Verify the [private reporting channel](SECURITY.md), who monitors it and what support the alpha offers.
- [ ] Confirm the publishing account can upload and maintain all 15 packages. Keep credentials out of the repository and release logs.

## 2. Prepare the candidate

- [ ] Review and merge the intended changes. Include new sources, tutorials and fixtures referenced by examples or doctests. Start verification from a clean checkout.
- [ ] Check all 15 manifests for the same version, exact internal pins (including optional dependencies), Rust 1.85.1, Apache-2.0, repository URL, README and license files. Review workspace, binding and fuzz lockfiles.
- [ ] Review new dependencies and assets against [NOTICES.md](NOTICES.md). Confirm the two CC0 photo credits and exclude downloaded weights, local datasets, build output and credentials.
- [ ] Prepare dated [release notes](CHANGELOG.md) covering supported inputs, feature flags, limits, experimental APIs, compatibility and recovery. Check migration guidance for users of Git revisions.
- [ ] Prepare the registry installation example with an exact alpha pin. Check [README.md](README.md) and the [tutorial setup](docs/README.md) for unpublished-only instructions. Retain checkout instructions for examples using local assets.

## 3. Verify the release commit

- [ ] Record `git rev-parse HEAD`, clean `git status --short`, `rustc -Vv`, `cargo -V`, target and enabled features. Save logs outside the checkout.
- [ ] Run the following from the workspace root on Rust 1.85.1 and stable. Confirm the [Rust CI](.github/workflows/rust.yml) matrix on Linux x86-64, Linux ARM64 and Windows x86-64, plus the Linux i686 CPU checks.

```sh
cargo fmt --all --check
cargo build --locked --workspace
cargo test --locked --workspace
cargo test --locked --workspace --all-features
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --all-features --no-deps
python3 reference/check_coverage.py
```

- [ ] Run the [reference workflow](.github/workflows/reference.yml) against both [pinned OpenCV revisions](reference/inventory.json), 5.1.0 and 4.14.0. Attach the fixture hashes, tolerances and comparison logs.
- [ ] Complete the [reader fuzz checks](fuzz/README.md) and [native boundary review](docs/ffi.md). Record unresolved failures privately where appropriate.
- [ ] Review ignored tests separately. Run the required device check with `cargo test --locked -p plimzi --features gpu --lib hardware_luma -- --ignored --nocapture`. Save device, driver and [benchmark results](reference/BENCHMARKS.md). A skipped GPU probe supplies no hardware evidence.
- [ ] Check [bindings CI](.github/workflows/bindings.yml) for regressions and document any platform limitations.

### CPU smoke tests

Run in Bash from the clean checkout. Keep the outputs for comparison with the installed crates.

```sh
out=$(mktemp -d)
printf 'P6\n2 2\n255\n\377\000\000\000\377\000\000\000\377\377\377\377' > "$out/input.ppm"
cargo run --locked --example pipeline -- "$out/input.ppm" "$out/output.pgm"
printf 'P5\n1 1\n255\n\146' | cmp - "$out/output.pgm"
cargo run --locked --features formats --example transcode -- docs/images/coffee.jpg "$out/coffee.png"
cargo run --locked --features formats --example transcode -- docs/images/chelsea.png "$out/cat.png"
cargo run --locked --features formats --example measure -- docs/images/coffee.jpg
```

- [ ] **Pipeline** — `cmp` succeeds on a 1 × 1 binary PGM with gray value 102. Check PGM input and malformed input in the [pipeline tests](tests/pipeline.rs).
- [ ] **Conversion** — verify 8-bit grayscale PNGs at 600 × 400 and 451 × 300 respectively. Compare decoded grayscale values with the approved fixtures and record any tolerance.
- [ ] **Measurement** — verify cutoff 105, 118 regions and largest area 74,202 pixels on the bundled JPEG. Investigate differences before changing expected values.

## 4. Inspect packages and authorize publication

- [ ] On clean Linux, run `bash reference/package.sh`. Inspect `cargo package --list -p NAME` for each package. Verify archives contain required source, licenses, documentation and fixtures. Record archive checksums.
- [ ] Test the local archives in a fresh consumer. Record the path patches used by the [packaging script](reference/package.sh) so registry verification can be repeated without them.
- [ ] Recheck all 15 exact names on crates.io immediately before upload. The earlier availability check reserved no names. Pause on a conflict and review any rename across manifests, docs and locks.
- [ ] Obtain owner approval to enable publication. Change the workspace setting to `publish = ["crates-io"]` in the reviewed release change. Record the final SHA and repeat validation on it.
- [ ] Run `cargo +stable publish --workspace --dry-run --locked --registry crates-io` and review all 15 results. Confirm owner approval for the exact revision and uploads before proceeding.

## 5. Publish in dependency order

For each name, run `cargo publish --dry-run --locked -p NAME --registry crates-io`
immediately before its approved `cargo publish --locked -p NAME --registry crates-io`.
Record each version, registry URL and checksum. Wait for every package in a
group to resolve from the registry before starting the next group.

- [ ] 1. `plimzi-core`
- [ ] 2. `plimzi-imgproc`, `plimzi-imgcodecs`, `plimzi-dnn`, `plimzi-ml`
- [ ] 3. `plimzi-contrib`, `plimzi-features`, `plimzi-geometry`, `plimzi-gapi`, `plimzi-video`
- [ ] 4. `plimzi-photo`, `plimzi-objdetect`, `plimzi-ptcloud`, `plimzi-cuda`
- [ ] 5. `plimzi` facade

## 6. Verify installation and announce

- [ ] Follow the [fresh consumer procedure](docs/release.md#package-order-and-verification) outside the workspace with no path patches or source overrides. Use `docs/images/coffee.jpg` for the JPEG input. Verify default and `formats` workflows against the saved smoke-test outputs.
- [ ] Check `cargo tree --locked` and the consumer lockfile for registry sources and exact alpha versions. Confirm package ownership and versioned docs.rs pages for all 15 crates. Follow facade links to core, codecs and processing APIs.
- [ ] Tag the approved release SHA and verify the tag resolves to it. Publish the GitHub release with installation instructions, checksums, tested platforms, known limitations, rollback steps and reporting links.
- [ ] Verify public links and quick-start commands before announcing. Record the release URL and date above.
- [ ] Monitor first-user reports, assign regressions, and open the next unreleased changelog section. Review whether to restore disabled publication for development.

## If a release step fails

- [ ] Stop uploads and announcements. Record successful uploads, failed steps and the affected versions. Resume only after checking published dependencies against the approved revision.
- [ ] If an uploaded package needs changes, prepare a new alpha and update all exact pins and lockfiles together. Repeat verification.
- [ ] Follow the [recovery procedure](docs/release.md#recovery) with the owner. Assess yanks starting with the facade and notify affected users. Existing lockfiles can still select yanked versions.
- [ ] For first-alpha consumers, restore the previous application manifest and lockfile or a known working Git revision. Rebuild and rerun the affected workflow.
