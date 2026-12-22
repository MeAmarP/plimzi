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

## Host-to-host backend comparison

Run `cargo bench --locked --features parallel,simd,gpu --bench grayscale`.
These measurements use the Xeon W-11955M and Rust 1.85.1 above with the
default x86-64 release target. The benchmark verifies RGB ramp output
against scalar, warms up five times per backend, then measures 31 calls
including allocation and release. Adapter creation and pipeline compilation
are outside the timer. Allocation counts are median Rust allocation calls
measured by the dev-only `stats_alloc`, excluding driver and device heaps.
Process peak RSS was 289,564 KiB across the whole run including both drivers.

| Size | Backend | Median ms | p95 ms | MP/s | Allocations |
| --- | --- | ---: | ---: | ---: | ---: |
| 640×480 | Scalar | 0.261 | 0.354 | 1176.9 | 1 |
| 640×480 | 4 workers | 0.142 | 0.159 | 2168.9 | 23 |
| 640×480 | SIMD | 0.366 | 0.424 | 838.9 | 1 |
| 640×480 | Intel UHD Vulkan | 2.457 | 2.747 | 125.0 | 77 |
| 640×480 | RTX A5000 Laptop Vulkan | 1.843 | 1.964 | 166.7 | 77 |
| 1920×1080 | Scalar | 1.903 | 1.969 | 1089.6 | 1 |
| 1920×1080 | 2 workers | 1.198 | 2.617 | 1731.1 | 15 |
| 1920×1080 | 4 workers | 1.101 | 1.376 | 1882.9 | 23 |
| 1920×1080 | 8 workers | 0.427 | 0.487 | 4861.9 | 39 |
| 1920×1080 | SIMD | 2.483 | 2.556 | 835.1 | 1 |
| 1920×1080 | Intel UHD Vulkan | 7.644 | 11.467 | 271.3 | 78 |
| 1920×1080 | RTX A5000 Laptop Vulkan | 3.673 | 4.107 | 564.6 | 78 |

Each GPU call uploads 921,600 or 6,220,800 bytes and reads back 307,200
or 2,073,600 bytes, respectively. CPU paths use host memory directly.
Scalar outperformed the explicit SIMD path here. Eight workers had the
lowest median for 1080p. No dispatch depends on this ranking.

The benchmark enforces one median allocation for scalar and SIMD.
On the reference configuration only, set `PLIMZI_CHECK_1080P=1` for
initial 1080p median ceilings of 4 ms for scalar and SIMD, 2 ms for
2–8 workers and 10 ms for each enumerated GPU. Recheck failures on an
idle host. Require the hardware test separately with
`cargo test -p plimzi --features gpu --lib hardware_luma -- --ignored --nocapture`.

## Depth sequence registration

[verify_depth](depth.rs) reads the first five timestamp-ordered 16-bit
DynaFu depth frames from the matching `opencv_extra` revision. Clone all three
repositories as in [reference CI](../.github/workflows/reference.yml) when
running `reference/compare.sh`. The camera follows the pinned KinFu defaults
with focal lengths 525, principal point (319.5, 239.5) and 5,000 depth units
per metre. Sample every 24 pixels starting at (8, 8), skipping missing depth.
Register consecutive clouds from identity with a 50 mm distance gate and at
most eight iterations. Require a rigid fit, over 90% of source points paired
and less than 15 mm RMS for each step.

Both tags returned the same results on Linux x86-64. The fractions paired
were 93.26%, 94.10%, 93.18% and 94.90%. RMS distances on the final accepted
pairs were 11.149, 12.590, 12.208 and 12.336 mm. These are local surface
residuals. The sequence has no camera trajectory assertion. Synthetic pose
tests separately check rotation and translation against known ground truth.

## Subpixel registration

The motion check resamples a 192×128 Gray8 crop of the pinned photograph
at offset (86.25, 56.625) with bilinear interpolation. Starting from
(86, 57), local Gauss–Newton refinement recovered the offset with a
Euclidean error of 0.000393 pixels on Linux x86-64. Require less than
0.01 pixels. Unit tests include shifts of either sign, padding and flat
scenes. Both the generator and fitter assume constant lighting and bilinear
sampling. This is a controlled translation test.

## Edge-preserving denoising

[verify_detail](detail.rs) takes a 192×128 crop at (86, 57) from the
pinned Gray8 photograph. Starting at seed 71, add deterministic signed
noise in the range −20 through 20 with saturation. Use the noisy image
as both signal and guide. The clean image is reserved for scoring.

| Method | Parameters | PSNR on Linux x86-64 |
| --- | --- | ---: |
| Noisy input | No filtering | 26.552 dB |
| Guided | Radius 2, variance regularizer 180 | 30.761 dB |
| Joint bilateral | Radius 3, spatial sigma 2, intensity sigma 25 | 32.542 dB |

Require each filter to improve PSNR by more than 1 dB over this input.
Superpixel partitioning of the original crop with grid step 16, compactness
30 and five iterations produced 318 connected regions including small
islands. The check requires a label for every pixel and no empty labels.
This measures partition consistency, without a human segmentation target.
