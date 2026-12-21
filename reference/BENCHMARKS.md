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

## Feature repeatability, matching and camera calibration

Run `cargo bench --locked --features features,geometry,formats --bench vision`.
The [source](../benches/vision.rs) builds a seeded 200×160 Gray8 texture,
smooths it with sigma 1.15 and takes two 192×160 crops eight columns apart.
For each first-view keypoint whose center lies in the second view, count a
repeat when any detection is within one pixel of the translated center. Count
a correct match when the nearest descriptor meets that same geometric test.
There is one match per query, without ratio filtering or uniqueness checks.

| Detector | Repeatability | Nearest-match precision |
| --- | ---: | ---: |
| ORB | 284/300 (94.7%) | 284/300 (94.7%) |
| SIFT | 63/66 (95.5%) | 63/66 (95.5%) |

The exact BK-tree agreed with exhaustive Hamming search on all 300 ORB
queries, including distance and identity after duplicate indexing. These
measurements cover one synthetic translation. Real images, viewpoint changes
and approximate search need separate evaluation.

The following release-mode measurements used Linux x86-64 and Rust 1.85.1
on the same host as the scalar pipeline. Each operation had five warmups
and 31 timed calls. The median and p95 use the 16th and 30th sorted times.
Calls include allocation and result destruction. Input generation, PNG
encoding, verification and matching are outside the timed section.

| Operation | Median ms | p95 ms |
| --- | ---: | ---: |
| PNG decode | 0.10786 | 0.11050 |
| Gaussian sigma 1 | 0.59224 | 0.60596 |
| Bilinear resize to 96×80 | 0.27011 | 0.27925 |
| ORB, three levels, threshold 8 | 17.41530 | 17.65697 |
| SIFT, three octaves, contrast 0.006 | 23.21979 | 23.40660 |
| MSER, both polarities, delta 5 | 4.97571 | 5.06923 |
| Pinhole calibration, 60 synthetic landmarks | 0.02205 | 0.02395 |

Both descriptor extractors cap output at 300 features. MSER accepts areas
10 through 300 and variation up to 0.25. The calibration check requires
less than 1e-8 pixels RMS on the noise-free fixture.

## Tracking and panorama reconstruction

Run `reference/compare.sh` with either pinned release. The script verifies
the digest of OpenCV's `samples/data/fruits.jpg`, then runs
[verify_motion](motion.rs). The fixture stays outside the package.
Two RGB crops separated by 96 pixels must stitch back to the decoded
photograph byte for byte. A 32×32 square starts at (160, 110) in the first
400×300 Gray8 crop. Shift the crop horizontally by 1, 3, 4, 6, 4, 2 and 0
pixels relative to the original. Compare predicted boxes with the known
shift at every step. Minimum intersection over union was 1.0000 for
both linear KCF and the rectangular CSRT variant on Linux x86-64.
The regression floor is 0.80. This measures translation on a static
scene. Occlusion, scale changes and independent object motion remain untested.
