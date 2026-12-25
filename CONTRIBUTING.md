# Working on Plimzi

Plimzi is pre-alpha and licensed under the [Apache License 2.0](LICENSE).
Under section 5 of that license, a contribution you submit is licensed on
the same terms unless you state otherwise. The owner approved these terms
for the `0.1.0-alpha.1` source release.

[@MeAmarP](https://github.com/MeAmarP) maintains the `plimzi` facade and
all 14 Rust crates under `crates/`. A confidential conduct contact is
pending. Review the [conduct guidelines](CODE_OF_CONDUCT.md) and
[security reporting status](SECURITY.md) before sharing material.

## Scope a change

Start with one observable workflow in the [coverage map](COVERAGE.md).
For a port, capture the upstream version, input contract and acceptance test
using the [request template](.github/ISSUE_TEMPLATE/port.md). Prefer a
generated fixture with a known result. Document any adapted source and
dependency in [the inventory](NOTICES.md).

Place implementation and local tests in the owning crate, consumer tests
under `tests/` and runnable examples under `examples/`. Keep optional
dependencies behind features. Return explicit errors for invalid inputs.
Include padded rows, boundary dimensions and failure cases. Update the
tutorial or compatibility entry when behavior changes.

## Validate from the workspace root

```sh
cargo fmt --all
cargo fmt --all --check
cargo build --locked --workspace
cargo test --locked --workspace
cargo test --locked --workspace --all-features
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --all-features --no-deps
python3 reference/check_coverage.py
```

Use Rust 1.85.1 and stable. Check the [reader harness](fuzz/README.md)
for parsing changes and [native boundaries](docs/ffi.md) for FFI changes.
Run hardware tests on the intended device and report unavailable hardware.
On a clean Linux checkout run `bash reference/package.sh`. For reference
data setup see [the isolated workflow](.github/workflows/reference.yml).

## Review

Work on a topic branch. Check `git status --short`, stage only the intended
files or hunks, inspect `git diff --cached` and run `git diff --cached --check`.
Use an imperative subject for each independently testable change. Push the
topic branch and verify CI. Describe the workflow, link relevant issues,
list test commands and outcomes, and explain compatibility, dependency and
configuration changes. Include screenshots only for visual output.
