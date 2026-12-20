#!/usr/bin/env bash
# Resolve unpublished siblings from this checkout for local archive verification.
set -euo pipefail
cargo fetch --locked
patches=()
for dir in crates/plimzi-*; do
    patches+=(--config "patch.crates-io.${dir##*/}.path=\"$dir\"")
done
cargo "${patches[@]}" package --offline --workspace
cargo "${patches[@]}" package --offline --workspace --all-features
