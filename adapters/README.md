# Experimental Linux vendor workers

The optional Rust `vendor` feature starts a separate executable for each
operation. This isolates the SDK and OpenCV linkage from Cargo. There is no
automatic provider selection. Only use an absolute path to a trusted local
binary and trusted library directories. Calls are synchronous and have no
internal timeout. This adapter is intended for offline measurements.

## Build on the target

Build OpenCV with matching contrib and the requested vendor SDK. Provide
the installed include and library directories. Use a compatible runtime
search path for the loader. Build just the worker for your device.

```sh
# Linux Ascend host with CANN, opencv_cannops and a selected NPU index
c++ -O2 -std=c++17 -DPLIMZI_CANN adapters/vendor.cpp -I"$CV_INCLUDE" \
  -L"$CV_LIB" -lopencv_cannops -lopencv_core -o /absolute/path/cann-worker
cargo run --locked --release --features vendor --example verify_vendor -- \
  /absolute/path/cann-worker cann 0

# Linux ARM target with FastCV and opencv_fastcv
c++ -O2 -std=c++17 -DPLIMZI_FASTCV adapters/vendor.cpp -I"$CV_INCLUDE" \
  -L"$CV_LIB" -lopencv_fastcv -lopencv_core -o /absolute/path/fastcv-worker
cargo run --locked --release --features vendor --example verify_vendor -- \
  /absolute/path/fastcv-worker fastcv
```

A CPU-only workstation can run [the comparison](../reference/compare.sh).
It checks both vendor branches against the headers, builds a third worker
with `PLIMZI_CPU`, and compares each output with scalar Rust on padded crops.
The CPU worker rejects vendor requests. Both pinned CPU builds returned
maximum absolute error zero on all three checks. There is no Ascend or
FastCV device result yet.

## Data contract

Use `plimzi::vendor::Provider::payload` before `Provider::run`. Input is
Gray8 with at most 16,777,216 pixels. The process receives provider,
operation, width, height and index as separate arguments. It reads packed
active rows from stdin, one plane for filtering or two for addition, then
EOF. It returns one packed Gray8 plane on stdout. Diagnostics use stderr.
The Rust client checks exit status and exact output length.

| Provider | Operation | Validation |
| --- | --- | --- |
| CANN | Add two equal-size planes after host expansion to f32, then saturate to u8 on the host | Exact bytes, including sums above 255 |
| FastCV | 3×3 binomial Gaussian after replicated padding, or half-size area reduction | Maximum error one gray level, including edges. Width multiple of 32 and even height at least 16 |

The verifier reports process pipe bytes, estimated device payload and one
cold elapsed time including startup, conversion, transfer and shutdown.
FastCV consumes host buffers. CANN uses two f32 input planes and one f32
output plane. Estimates exclude SDK-internal memory traffic. Record the
device, SDK, driver, OpenCV version, repeated timings and responsible
maintainer before enabling a support claim.
