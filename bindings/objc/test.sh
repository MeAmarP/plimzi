#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cargo build --manifest-path ../native/Cargo.toml --locked --release
lib="$(cd ../native/target/release && pwd)"
xcrun clang -Wall -Wextra -Werror -fobjc-arc -framework Foundation \
    PLZImage.m test.m -L"$lib" -lplimzi_native -Wl,-rpath,"$lib" -o "$lib/test-objc"
"$lib/test-objc"
