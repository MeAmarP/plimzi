# Changelog

All notable changes to Plimzi are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow
[Semantic Versioning](https://semver.org/) once an API is declared stable.
Before 1.0, any minor release may break the public API.

## [Unreleased]

### 0.1.0-alpha.1 (in preparation)

The first Rust alpha targets CPU image processing, including the
`transcode` and `measure` examples. See the [alpha scope](docs/release.md#alpha-scope)
for the exact workflows. Other modules and backends below are experimental.
All 15 Rust crates use the same prerelease version. Pin the exact version
when migrating between alphas, since APIs and numerical behavior may change.
Publication is disabled pending the [release checklist](docs/release.md#candidate-checklist).

#### Added

- **Workspace.** A `plimzi` facade over 14 crates. The default build has no
  external dependencies, and optional crates are enabled through additive
  Cargo features. The minimum Rust version is 1.85.1.
- **`plimzi-core`.** Owned images and borrowed strided views with checked
  geometry and zero-copy regions of interest, including Gray16, RGB16 and
  RGBA16 data. Arithmetic, blending and bitwise operations, reductions,
  least squares, FFT and bounded `PLZ` serialization.
- **`plimzi-imgproc`.** Color conversion, filtering, resampling and warps.
  Gray-level transforms, histogram equalization and specification, CLAHE,
  single and multi-level Otsu, and adaptive thresholds. Edges, flat and
  non-flat morphology, distance maps, contours, connected components,
  watershed, Chan–Vese and active contours. Fourier, Wiener and notch
  filtering, DCT, Hadamard, Haar and CDF 5/3 wavelets, Radon
  backprojection and blind Richardson–Lucy deconvolution. Hu moments, Hough
  lines, Fourier descriptors, and IoU and Dice segmentation metrics.
- **`plimzi-imgcodecs`.** Bounded Netpbm reading and writing. With the
  `formats` feature: PNG, JPEG, TIFF, WebP and GIF, 16-bit PNG and TIFF,
  metadata and orientation, and animated GIF, APNG and WebP under byte
  budgets.
- **`plimzi-features`, `plimzi-geometry`.** FAST, Harris, Shi–Tomasi, ORB,
  SIFT, MSER, BRIEF and indexed matching. Homography, pose, triangulation,
  planar calibration, stereo rectification and bundle adjustment.
- **`plimzi-dnn`.** Bounded CPU inference for a declared ONNX operator
  subset. Supports branched graphs with residual arithmetic and channel
  concatenation, within load-time element and compute budgets.
- **`plimzi-objdetect`.** QR, ArUco and ChArUco markers and LBP cascades.
  SSD300 anchor decoding and RT-DETR query ranking with optional class-wise suppression.
  YOLO input preparation and decoding for YOLOv1 to YOLOv8 output layouts,
  including YOLOv8 instance masks. Native YOLOv2-tiny, YOLOv3-tiny and
  YOLOv4-tiny Darknet graphs. A CPU worker for PyTorch, ONNX and Darknet
  exports. Multi-object tracking with a second association pass.
- **`plimzi-video`, `plimzi-photo`, `plimzi-ptcloud`, `plimzi-ml`,
  `plimzi-gapi`, `plimzi-contrib`.** Frame streams, background models and
  trackers. Denoising, exposure fusion and panoramas. Point clouds, RGB-D
  odometry and meshes. Classical estimators, compiled image graphs, and
  extended imaging and quality metrics.
- **Optional backends.** SIMD, multithreading, wgpu, CUDA, FFmpeg and vendor
  workers. All are opt-in and outside the default build.
- **Bindings.** Retain Python as the only language binding. Defer the C ABI,
  Java, JavaScript, Julia and MATLAB wrappers to possible future releases.
- **Documentation.** 31 runnable tutorials, an image processing checklist,
  the OpenCV migration map, benchmarks and release gates.
- **License.** Every package is licensed under Apache-2.0 and ships the
  license text.

#### Fixed

- `Export::VocGrid` clamps YOLOv1 confidences and class scores to [0, 1].
  It previously rejected whole frames, because the linear output layer
  slightly overshoots that range.

#### Known limitations

- Pretrained YOLOv1 accuracy, ID switches during occlusion, and masks on
  larger datasets remain unmeasured.
- DX12 device results and live camera capture are
  unverified.
- A confidential conduct contact and review process are pending.

[Unreleased]: https://github.com/MeAmarP/plimzi/commits/main
