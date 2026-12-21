#!/usr/bin/env bash
# Run from the repository root. The first corpus is writable, fixtures are read only.
set -euo pipefail
cargo +nightly run --locked --manifest-path fuzz/Cargo.toml --example seeds
cargo +nightly fuzz run readers fuzz/corpus/readers crates/plimzi-dnn/tests/data -- \
    -runs="${RUNS:-10000}" -max_len=4096 -rss_limit_mb=1024 -timeout=10
