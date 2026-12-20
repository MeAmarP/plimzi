# Scalar pipeline measurements

Run `cargo bench --bench pipeline --features gapi`. The benchmark uses one
thread and the release profile. It creates a deterministic RGB ramp, checks
the compiled graph against the allocating pipeline byte for byte, warms up
five times, then times 31 frames at each size. Times cover RGB to gray,
replicated 3×3 blur and half-size nearest resize. They exclude image creation,
graph compilation, correctness checks, codecs and I/O. Throughput uses
input pixels. The 30th sorted sample estimates p95.

One Linux x86-64 run on an Intel Xeon W-11955M with Rust 1.85.1 produced
the following results. These are observations on a shared host. CPU frequency
and placement were uncontrolled.

| Input | Median ms | p95 ms | MP/s |
| --- | ---: | ---: | ---: |
| 640×480 | 1.984 | 2.086 | 154.83 |
| 1280×720 | 6.177 | 7.184 | 149.19 |
| 1920×1080 | 13.885 | 14.256 | 149.34 |

GNU time reported a peak RSS of 17,288 KiB for the benchmark executable,
including the reference allocations and setup for all resolutions.
The graph retains three output rasters across frames. The unit test checks
reuse of the final buffer. Allocator call counts, device transfers, regression
thresholds and additional hardware measurements remain open.

## Threaded grayscale

Run `cargo bench --bench grayscale --features parallel` to compare CPU
worker counts. The 1920×1080 RGB ramp, host, compiler, warmup and sampling
rules are the same as above. Each worker count must match scalar output
before timing. These times include output allocation and scoped thread
creation on each call. The one-worker case uses the scalar implementation.
The host reported 16 logical CPUs available.

| Requested workers | Median ms | p95 ms |
| ---: | ---: | ---: |
| 1 | 2.097 | 2.394 |
| 2 | 1.119 | 1.401 |
| 4 | 0.638 | 0.829 |
| 8 | 0.481 | 0.647 |

## CUDA grayscale including transfers

Run `cargo bench --features cuda --bench cuda` on x86-64 Linux with the
NVIDIA driver and CUDA 12.8 NVRTC available. The test uses the same 1080p
RGB ramp and 5 warmup / 31 timed iterations. It checks the full result
against scalar Rust before timing. Device initialization and NVRTC
compilation occur once before warmup. Each timed call includes host row
packing, allocations, 6,220,800 upload bytes, kernel execution, 2,073,600
download bytes and synchronization.

On the RTX A5000 Laptop GPU (driver 580.196.07, NVRTC 12.8, Rust 1.85.1)
the median was 1.951 ms and p95 was 2.421 ms. These timings cover only
grayscale on this host. Threaded CPU conversion was faster on the same
workload. No implicit dispatch chooses CUDA.
