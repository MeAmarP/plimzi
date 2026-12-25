# Roadmap implementation checklist

Use this alongside the [roadmap](../ROADMAP.md) and [migration map](../COVERAGE.md).
A checked box records a working slice with executable evidence. Release acceptance
is tracked separately. Reproduce from the workspace root with
`cargo test --locked --workspace --all-features`. Items name the relevant
test module or command. Keep follow-up work open until there is evidence.

## P0 — Inventory and traceability

- [x] Freeze the two upstream inventories in [inventory.json](../reference/inventory.json).
- [x] Map each name or record its gap. Run `python3 reference/check_coverage.py`.
- [x] Connect priorities to tests, benchmarks and remaining release criteria here.
- [x] Run the [Rust lessons](README.md) as doctests with `cargo test -p plimzi --doc --all-features`.

## P1 — Core, processing and codecs

- [x] Validate storage, strides, mutable crops and padded rows in plimzi-core.
- [x] Test masks, addition, broadcasting, pivoted solves and FFT inversion in core ops and numeric.
- [x] Round-trip active image rows and numeric tensors with checked shape and byte budgets in `core::storage`.
- [x] Test transpose, inverse and least-squares residuals including rank-deficient input in `core::least_squares`.
- [x] Compare the grayscale, blur and nearest resize pipeline against both pinned tags with `reference/compare.sh`.
- [x] Exercise gradients, edges, morphology, contours, components and drawing in plimzi-imgproc.
- [x] Exercise [image processing fundamentals](fundamentals.md) including point operations, color, restoration, transform coding, reconstruction, shape and segmentation with `cargo test --locked -p plimzi-imgproc`.
- [x] Compare CLAHE, global equalization, median, flat morphology, Laplacian, Scharr, distance, DFT and DCT against both reference tags. Check a local photograph mask with [lesson 26](tutorials/26-basins.md).
- [x] Test CDF 5/3 lifting, non-flat morphology, alternating blind restoration, parametric snakes and Fourier boundary descriptors in plimzi-imgproc.
- [x] Track changes in padded 16-bit frames and check IoU against synthetic labels in `tests/cpu_vision.rs`. See [lesson 28](tutorials/28-sensor.md).
- [x] Evaluate boxes and masks on four COCO8-seg validation images and process strided RGB16 and RGBA16. See [lesson 31](tutorials/31-vision-evaluation.md).
- [ ] Measure ID switches during occlusion and test masks on larger datasets and native 16-bit sensor images.
- [x] Check Gaussian smoothing and arbitrary kernel filtering at edges and on padded rows.
- [x] Check bilinear resampling, affine and perspective maps at fractional coordinates.
- [x] Exercise P5/P6 plus 8-bit PNG, JPEG, TIFF, WebP and GIF in plimzi-imgcodecs.
- [x] Preserve 16-bit PNG and TIFF samples, channel order and alpha.
- [x] Read orientation and embedded metadata with explicit limits.
- [x] Decode animated frames under a cumulative budget and verify timing on a GIF round trip.

## P2 — Features and geometry

- [x] Test FAST, Shi–Tomasi, Harris, BRIEF and exact indexed matching in plimzi-features.
- [x] Extract oriented multiscale ORB features and match rotated patches.
- [x] Detect Gaussian scale-space extrema and match 128-bin SIFT descriptors.
- [x] Detect maximally stable extremal regions with both intensity polarities.
- [x] Measure repeatability, matching precision and indexed recall on a [reproducible transform](../reference/BENCHMARKS.md).
- [x] Check planar pose, homography, triangulation and rectified stereo in plimzi-geometry.
- [x] Estimate camera intrinsics and extrinsics from world-to-image correspondences.
- [x] Calibrate from multiple tilted planes and reject repeated views with `calibrate_planar`.
- [x] Estimate nonplanar pose with known intrinsics and reject degenerate scenes.
- [x] Rectify a calibrated stereo rig and check vertical alignment and disparity.
- [x] Jointly refine camera poses and landmarks with fixed gauge and measure reprojection error.
- [x] Publish [runnable lessons 11–15](README.md) and [representative timing results](../reference/BENCHMARKS.md) for P1 and P2.

## Later work and release gates

- [x] P3 — Run the native convolution fixture and [Python ONNX Runtime and LiteRT tests](../bindings/python/tests/test_inference.py).
- [x] Run YOLOv8n detection and instance masks through the [Rust ONNX Runtime adapter](tutorials/31-vision-evaluation.md#run-the-same-models-directly-from-rust). Compare with the worker on four validation images.
- [ ] Profile direct inference on ARM64 and compare memory and latency with x86-64.
- [x] Segment two frames, extract scored regions and predict multiple track IDs on CPU. Run `cargo test --locked --features dnn,objdetect --test cpu_vision` and [lesson 23](tutorials/23-cpu-vision.md).
- [x] Run both YOLOv3-tiny heads on CPU and verify detections against OpenCV 4.14 with `reference/check_yolo.py`. See [lesson 29](tutorials/29-yolo.md).
- [x] Exercise [YOLO through v7](tutorials/30-yolo-family.md) with native tiny graph tests and local CPU workers. YOLOv1 uses a generated VOC output fixture.
- [ ] Validate a pretrained YOLOv1 export and measure its precision and recall.
- [x] Check multiscale LBP detections on three external photographs with `reference/check_lbp.py`. See [lesson 24](tutorials/24-cascade.md).
- [x] P4 — Test KCF and CSRT variants, panorama seams, ICP, RGB-D odometry and sparse fusion. See [motion measurements](../reference/BENCHMARKS.md).
- [x] Recover ChArUco corners on rotated and partly visible boards. Run `cargo test -p plimzi-objdetect --test charuco` and [lesson 22](tutorials/22-charuco.md).
- [x] Decode local image and video files and compare frame counts to ffprobe. See [lesson 20](tutorials/20-local-media.md). Live camera capture remains unverified and outside these tests.
- [x] P5 — Measure SIMD and Vulkan paths with [allocation, latency and transfer budgets](../reference/BENCHMARKS.md#host-to-host-backend-comparison).
- [x] Verify [vendor worker](../adapters/README.md) transport on CPU, compile both vendor interfaces against pinned headers and run a [synthetic confidence sweep](../reference/RESEARCH.md).
- [ ] Resolve [unsupported directories](../COVERAGE.md#unsupported-directories) with owners and hardware evidence.
- [x] P6 — Add [bounded reader fuzzing](../fuzz/README.md), [stride properties](../crates/plimzi-core/tests/layout.rs), [FFI review](ffi.md) and opt-in 1080p regression budgets.
- [x] Check tracking overlap and panorama reconstruction on a pinned photograph and ICP residuals on the pinned DynaFu sequence.
- [x] Measure [subpixel alignment](../reference/BENCHMARKS.md#subpixel-registration) and [guided denoising](../reference/BENCHMARKS.md#edge-preserving-denoising) on both pinned photographs. Exercise superpixels in [lesson 21](tutorials/21-detail.md).
- [ ] Extend per-capability evidence beyond the [measured workflows](../reference/BENCHMARKS.md).
- [x] Document [development checks](../CONTRIBUTING.md), [conduct](../CODE_OF_CONDUCT.md), [reporting status](../SECURITY.md) and [release gates](release.md).
- [x] License every package under [Apache-2.0](../LICENSE) and ship the license text in each crate archive.
- [x] Assign [@MeAmarP](../CONTRIBUTING.md) to all 15 Rust crates and enable [private vulnerability reporting](../SECURITY.md).
- [x] Obtain owner approval of the [notices](../NOTICES.md) and [contribution terms](../CONTRIBUTING.md) for the `0.1.0-alpha.1` source release.
- [ ] Designate a confidential [conduct contact and review process](../CODE_OF_CONDUCT.md).
- [ ] Verify remaining hardware, API stability, downstream pilots and registry publication readiness.
