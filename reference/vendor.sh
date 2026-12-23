#!/usr/bin/env bash
# Inputs are the pinned source checkouts and build from compare.sh.
set -euo pipefail
main=${1:?expected OpenCV checkout}
contrib=${2:?expected contrib checkout}
build=${3:?expected absolute build directory}
flags=(-std=c++17 -Wall -Wextra -Werror -isystem "$main/modules/core/include"
       -isystem "$main/modules/imgproc/include" -isystem "$build")
for spec in cannops:CANN fastcv:FASTCV; do
    c++ "${flags[@]}" -isystem "$contrib/modules/${spec%:*}/include" \
        "-DPLIMZI_${spec#*:}" -fsyntax-only adapters/vendor.cpp
done
c++ "${flags[@]}" -DPLIMZI_CPU adapters/vendor.cpp -L"$build/lib" \
    -Wl,-rpath,"$build/lib" -lopencv_imgproc -lopencv_core -o "$build/vendor-cpu"
cargo run --locked --release --example verify_vendor --features vendor -- "$build/vendor-cpu" cpu

# A CPU executable must never be accepted as a vendor backend.
for device in cann fastcv; do
    if "$build/vendor-cpu" "$device" add 1 1 0 </dev/null >/dev/null; then
        echo "worker accepted a mismatched provider" >&2
        exit 1
    fi
done
if printf 'X' | "$build/vendor-cpu" cpu add 1 1 0 >/dev/null 2>&1; then
    echo "worker accepted a short plane" >&2
    exit 1
fi
