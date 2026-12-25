# Plimzi workflow coverage

This is a pre-alpha implementation. All entries are experimental.
[@MeAmarP](https://github.com/MeAmarP) maintains all 15 Rust crates.
No capability has completed the release gates in
[ROADMAP.md](ROADMAP.md). A module name below indicates a migration starting
point. Only the listed operations are implemented.

**80 of 88 distinct names** have a partial workflow or an explicit replacement.
[Three remain unsupported](#unsupported-directories) and
[five are out of scope](#excluded-directories). Run
`python3 reference/check_coverage.py` for counts by tag. This counts directory
names, including support modules and bindings. It does not measure the
fraction of OpenCV operations implemented.

[The inventory](reference/inventory.json) records the exact upstream commits
and directory names for OpenCV 5.1.0 (23 main and 62 contrib) and 4.14.0
(21 main and 62 contrib), plus matching test-data revisions. A directory
can move or contain only support files. For example, the 5.1.0 main
`ml` directory contains performance files while the implementation lives
in contrib. Plimzi uses one estimator crate for both versions.

## Execution policy

The default operators run scalar code. Enable `parallel` and pass
`imgproc::backend::ThreadedCpu` to `imgproc::backend::grayscale` to request
row-parallel conversion. Each worker uses the reference kernel and reads
host memory directly. The backend trait exposes device and transfer estimates.
Only `Fallback::ScalarIfUnsupported` retries unsupported inputs on the CPU.
Other backend errors propagate. On x86-64 Linux the optional `cuda`
feature uses dynamically loaded `cudarc` bindings and NVRTC 12.8. It
compiles the bundled kernel at initialization. Native calls and kernel
launches are isolated in plimzi-cuda. See the [device tutorial](docs/tutorials/07-cuda.md).

The optional `simd` feature exposes `imgproc::backend::Simd` via `wide`.
The `gpu` feature adds `gpu::Gpu` on Linux and Windows via `wgpu` and
`pollster`. Enumerate hardware with `Gpu::devices()`, select a name with
`Gpu::open` and reuse it for RGB8 or RGBA8. Transfers include padding up
to four pixels. Vulkan passed on Linux hardware. DX12 hardware validation
remains open. See [measurements](reference/BENCHMARKS.md).

## Migration map

Rows apply to the tags that contain the listed directories. Rust paths
are relative to `plimzi`. Use the feature named after the first Rust module
unless specified otherwise. The default facade enables core, imgproc and
Netpbm. The default path uses the CPU. Each crate's
manifest lists internal dependencies. Tests are beside each implementation
or in [integration tests](tests/). The first image pipeline and four filter and resampling
operations have pinned OpenCV comparisons. On the 8×6 fixture filter2D agreed
exactly, Gaussian blur and bilinear resize differed by at most one intensity
level on both versions, and affine warp differed by at most one on 5.1.0
and matched exactly on 4.14.0. [Benchmarks](reference/BENCHMARKS.md) cover the
scalar graph, threaded CPU and CUDA grayscale conversion, image codecs,
feature matching and calibration.

| Upstream directories | Reference workflow or symbols | Rust entry points and supported subset | Evidence and limitations |
| --- | --- | --- | --- |
| core | Mat, ROI, add, mean, solve, dft | `core::{Image, ImageView, ImageViewMut, add, statistics}` and `core::numeric::{Tensor, Matrix, fft}` | Padded mutable regions, masked Gray8 statistics, saturating addition, trailing-axis broadcasting, fixed f64 solves, inverse, streaming QR least squares and 1D power-of-two FFT. `core::storage` stores packed images and f64 tensors in a versioned binary format. |
| core | addWeighted, absdiff, multiply, divide, bitwise operations | `core::{combine, BinaryOp}` | Matching strided 8-bit images. Normalized products and quotients. A zero divisor gives zero. |
| imgproc | equalizeHist, CLAHE, medianBlur, morphologyEx, distanceTransform, watershed | `imgproc::{intensity, spatial, morphology, regions}` | Gray8. [CPU guide](docs/fundamentals.md) covers tile and border rules, reconstruction and active contours. Watershed uses a scalar elevation and fills ridges. |
| imgproc | Scharr, Laplacian, HoughLines, moments, HuMoments, cvtColor | `imgproc::{gradient, spatial::laplacian, shape, color}` | Signed derivatives, normal-form lines, binary shapes and floating-point color coordinates. Hue uses degrees. |
| core | dft, dct | `imgproc::{frequency, basis}` | Complex radix-2 FFT and direct orthonormal block DCT. Compared to both pinned releases on a small fixture. |
| imgproc | filter2D, GaussianBlur, resize, remap, warpAffine, warpPerspective | `imgproc::{filter_2d, gaussian_blur, resize_area, resize_bilinear, remap_bilinear, warp_affine, warp_bilinear}` | Exact area weights for downsampling. Replicated filter and bilinear resize borders. Zero-extended inverse warps. Independent alpha, floating-point weights, one final rounding. Padded edges and fractional maps tested. |
| imgproc | cvtColor, blur, resize | `imgproc::{grayscale, box_blur_3x3, resize_nearest}` and their `_into` forms | Pinned 8×6 RGB fixture produces the same final 4×3 PGM on both tags. Other colors can differ by rounding. Alpha is ignored in grayscale. |
| imgproc | threshold, calcHist, morphologyEx, connectedComponentsWithStats, findContours | `threshold`, `threshold_into`, `otsu_threshold`, `histogram`, `erode_3x3`, `dilate_3x3`, `connected_components`, `contours` in imgproc | Gray8. Four/eight connectivity and closed pixel-edge loops. Holes and diagonal contacts tested. No contour hierarchy. |
| imgproc | Sobel, Canny, matchTemplate, remap, warpPerspective, line, putText | `imgproc::{sobel, canny, match_template, remap_nearest, warp_perspective, line, bitmap_text}` | Signed derivatives, L1 hysteresis, minimum SSD location, inverse nearest maps and caller-supplied bitmap glyphs. Step and translation tests. |
| imgcodecs | imdecode, imencode | `imgcodecs::{decode_netpbm, encode_netpbm}` and `formats` feature for `decode`, `encode` | Binary P5/P6, PNG, JPEG, GIF, TIFF and WebP. Still API returns the first image. Separate `decode16` and `encode16` for PNG/TIFF, `metadata` for EXIF/ICC/XMP inspection, `decode_animation` for GIF/APNG/WebP and `encode_gif` for RGBA8. Tests cover GIF timing and budgets, EXIF orientation and high-depth round trips. No color management. |
| features, features2d | ORB, SIFT, MSER | `features::{orb, sift, nearest_sift, mser}`, `dnn::Network::descriptor` | Gray8 octave FAST with native rotated BRIEF pattern, dominant-orientation DoG descriptors, four-connected min and max trees. Tests use rotated textures, shifted blobs and both polarities. Optional ONNX patch embeddings use caller-supplied weights and L2 normalization. |
| line_descriptor | Binary line matching | `features::{line_descriptor, nearest}` | Gray8 normal samples on supplied segments, reversal-invariant endpoint order. Tested with translation and padding. Custom sampling pattern. |
| features, features2d, xfeatures2d, flann | FAST, goodFeaturesToTrack, cornerHarris, BRIEF, BFMatcher, indexed search | `features::{Detector, brief, nearest, Index}` | Gray8 FAST-9, Shi–Tomasi, Harris, custom BRIEF sampling and exact BK-tree Hamming search. Translated square and brute-force comparisons. No OpenCV descriptor interchange. |
| mcc | Color correction | `contrib::ColorCorrection` | RGB affine fit from paired chart samples. Held-out colors, alpha and degenerate charts tested. No automatic chart localization. |
| ccalib, sfm | Omnidirectional projection and multi-view triangulation | `geometry::{OmniCamera, Observation, reconstruct}` | Fixed mirror parameter calibration and known-pose least squares. Synthetic ray inversion, reprojection error and degeneracy tests. `geometry::bundle_adjust` refines calibrated rigs with complete tracks, two fixed poses and supplied initial estimates. No automatic correspondence discovery. |
| xstereo | Census stereo, also 4.x contrib stereo | `geometry::census_stereo` | Rectified Gray8 pairs, 5×5 Hamming cost, ambiguous minima rejected. Tested with a shifted exposure ramp and flat patches. |
| geometry, calib, calib3d, stereo | findHomography, solvePnP, calibrateCamera, undistort, StereoBM, triangulatePoints | `geometry::{homography, robust_homography, planar_pose, Camera, stereo}` | Four-point fit, sampled consensus, planar pose, known camera-space calibration, two radial coefficients, rectified Gray8 integer disparities. Synthetic pose, outlier and reprojection tests. Use `calibrate_planar` on tilted target views, `calibrate_world` and `solve_pnp` for six or more noncoplanar points and `rectify_stereo` for known rigid poses. Assumes undistorted pixels and zero skew. |
| videostab, superres, rapid | Stabilization, burst reconstruction and outline tracking | `video::{stabilize, super_resolution_2x, track_silhouette}` | Static-anchor translation, four registered half-pixel phases and 2D contour translation. Exact shift, ambiguity and repeated-sample tests. No full rigid pose tracker. |
| video, bgsegm, optflow, tracking | KalmanFilter, background subtraction, optical flow | `video::{Kalman, Background, track_patch, dense_flow, tracker::Tracker}` | Independent scalar trackers and integer patch flow. `objdetect::tracking::MultiTracker` uses class-aware Hungarian assignment with constant velocity and bounded missed frames. Missing observation, padded motion and tie handling tested. Fixed-scale Gray8 linear KCF and rectangular-mask CSRT variants. No scale adaptation or re-detection. |
| cudacodec | H.264 luma I/O | `video::ffmpeg::{Source, Nvenc}` with feature `ffmpeg` | [Requires FFmpeg on PATH](docs/tutorials/06-streaming.md) and NVIDIA codecs for hardware paths. NVENC, NVDEC and software decode tested with generated frames on Linux. Elementary streams and synthesized timestamps only. |
| videoio, highgui | VideoCapture, VideoWriter, imshow | `video::{FrameSource, FrameSink, NetpbmSequence, y4m}` with `ffmpeg::Source::local`, playback and local_media examples | In-memory timestamped PNM, progressive Y4M luma and terminal preview. Truncated chroma and fractional frame rates tested. Trusted regular AVI, MP4/MOV, Matroska/WebM, H.264 and Y4M files via FFmpeg. Reconstructed timestamps. No GUI event loop. Optional Linux V4L2 capture via FFmpeg is unverified on a live device. |
| dpm | Deformable part localization | `contrib::parts::locate` | Single-scale HOG root and independent one-block parts with quadratic deformation costs. Synthetic displacement tests. No pretrained weights, model import or mixtures. |
| face | Classical LBPH recognition | `objdetect::Lbph` | Eight square neighbors, spatial histograms and nearest-sample rejection. Aligned Gray8 crops only. Tested with synthetic textures. No trained assets or face accuracy claims. |
| wechat_qrcode | Upscale and decode small QR symbols | `objdetect::small_qr_codes` with feature `qr-model` | Caller-supplied tiled ONNX upsampler followed by quircs. Generated one-pixel modules, replication weights and original coordinates tested. No WeChat detector or Caffe models. |
| objdetect | SSD and RT-DETR postprocessing | `objdetect::{ssd, rtdetr}` | [SSD300 priors, normalized boxes and RT-DETR query ranking](docs/tutorials/32-detectors.md). Rust decodes probabilities. Optional Python CPU comparison against TorchVision and Transformers on two photos. |
| objdetect | YOLO object detection | `objdetect::yolo::{Tiny, TinyV3, Input, Export, Layout}` and `yolo::runtime::Session` | Native 416 × 416 COCO tiny v2–v4. Optional Python CPU worker for Darknet via OpenCV, ONNX Runtime, torch.export and TorchScript. [Tested v1–v7 output contracts and limits](docs/tutorials/30-yolo-family.md). VOC grid tested with generated data only. [YOLOv8 boxes, recovery and masks](docs/tutorials/31-vision-evaluation.md). |
| objdetect, aruco | QRCodeDetector, barcode, ArUco-style detection, ChArUco | `objdetect::{qr_codes, ean13, markers, charuco::interpolate}` | Multi-scale BOOST/LBP XML stumps via `objdetect::cascade::LbpCascade` with area reduction and window voting. No Haar trees. Variable boxes via `objdetect::{from_labels, decode_boxes, suppress}` from class components or decoded center-size rows with objectness and class probabilities. Gray8 QR, already sampled EAN-13, custom 4×4 dictionaries on square candidates. Generated QR at two scales, rotated markers, checksum and ambiguity tests. Two-marker corner interpolation on black-first boards with sequential IDs. Tested on rotated and partly visible synthetic boards. No built-in dictionaries or image-based corner refinement. |
| cnn_3dobj | Object class and orientation retrieval | `dnn::{PoseIndex, ObjectView}` | Nearest labeled view in normalized ONNX embedding space. Tested with synthetic crops and quaternions. Discrete orientations only. No Caffe, training or pretrained assets. |
| dnn | blobFromImage, readNetFromONNX, forward | `dnn::{blob, Network, Network::segment}` | Dense NCHW segmentation with 2–256 classes. See model contract below. Known classifier result and truncated protobuf tests. |
| dnn_objdetect, dnn_superres, text | Window detection, tiled reconstruction and text decoding | `dnn::Network::{detect, upscale, read_line}` | Caller-supplied static Gray8 patch classifiers or upsamplers. Class-wise suppression, CTC repeat/blank handling and output byte limits tested with synthetic ONNX weights. No pretrained recognition or full-scene text localization. |
| photo, stitching, reg | denoising, inpaint, exposure fusion, tone mapping, panorama registration | `photo::{median, inpaint, fuse, tonemap, stitching}` | Impulse restoration, nearest-seed fill, triangular exposure weighting, global luminance curve, integer voting and Gray8 subpixel translation refinement. Minimum-cost seams across rows or columns. Exact reconstruction of overlapping crops. No general panorama optimizer. |
| viz, ovis | Point cloud visualization and camera overlays | `ptcloud::Scene` with `geometry::{Camera, Pose}` | CPU RGB8 point and triangle rendering with shared depth and back-to-front Gaussian splats. Tests cover occlusion and both windings. No interactive window, scene import, lighting or near-plane clipping. |
| ptcloud, rgbd, surface_matching | RGB-D projection, filtering, registration and mesh export | `ptcloud::{rgbd, normal, voxel_filter, translation, registration, VoxelMap, read_xyz, write_ply}` | Registered RGB with depth in camera units, face normals, corresponding-point translation, XYZ text input and ASCII PLY output. Gated point-to-point ICP, inlier RGB-D track odometry and sparse color fusion tested on synthetic views. ICP also checked on five DynaFu frames. No dense TSDF or loop closure. |
| ml | KNearest, kmeans, regression | `ml::{Knn, kmeans, ridge}` | Fixed f64 vectors. Labeled clusters, vote ties and fitted lines tested. No saved-model interchange. |
| gapi | computation graphs | `gapi::{Graph, Op, Shape}` | Fixed shape DAG with persistent node buffers for gray, threshold, blur and resize. Pointer reuse and streamed PNG mask tests. |
| ximgproc, xphoto, intensity_transform, img_hash | guided filtering, thinning, white balance, gamma, image hash | `contrib::{guided, regions::superpixels, thin, white_balance, gamma, difference_hash}` | Gray8 linear guided and joint bilateral filters with clipped borders, four-connected grayscale SLIC-style regions, Zhang–Suen, RGB gray-world, per-channel gamma, 64-bit horizontal differences. Synthetic skeleton, missing channel and ramp tests. |
| quality | PSNR, SSIM | `photo::psnr` or `contrib::global_ssim` | All-channel PSNR and single-window Gray8 SSIM. Identity and altered inputs tested. |
| hfs | Hierarchical segmentation | `contrib::regions::hierarchy` | Nested single-linkage partitions over Gray8 contrast edges. Padded and diagonal cases tested. No learned HFS boundary model. |
| alphamat, bioinspired, fuzzy, saliency | Alpha matting, retinal processing, fuzzy smoothing, visual saliency | `contrib::imaging::{matte, Retina, fuzzy_smooth, saliency}` | Gray8 weighted trimap diffusion, center-surround and temporal adaptation, triangular membership, normalized contrast. Synthetic edge, uniform image and adaptation tests. |
| shape, xobjdetect | Hausdorff distance, HOG | `contrib::{hausdorff, hog}` | Finite point sets and nine-bin Gray8 gradient features. No trained detector. |
| structured_light, phase_unwrapping, signal | Gray code, phase and Fourier transforms | `contrib::{gray_coordinate, unwrap_phase}`, `core::numeric::fft` | Per-pixel Gray code, one-dimensional phase lines and complex f64 FFT. Low contrast, wrap and inverse tests. |
| freetype | Antialiased labels | `contrib::fonts::label` with feature `fonts` | Gray8 baseline placement, pair kerning and boundary clipping via optional `ab_glyph`. Supply trusted outline font bytes. No complex text shaping or FreeType ABI. |
| cvv | Inspect intermediate images | `contrib::inspect::compare` | Headless Gray8, RGB8 and RGBA8 difference map, peak location and changed-pixel count. Tested with padding, alpha and ties. No interactive debugger. |
| datasets, plot | dataset loading and plotting | `contrib::datasets::{Idx, plot}` | Paired unsigned-byte IDX images and labels, single-series Gray8 plots. Borrowed samples and malformed lengths tested. |
| cudaobjdetect | Cascade mask | `cuda::Operation::Cascade` and `imgproc::contrast_cascade` | Single-scale Gray8 pixel-pair stages. Tested with padded input, signed thresholds, boundary rejection and transfer byte counts. No Haar or LBP XML import. |
| cudalegacy | Image pyramid | `cuda::Operation::PyrDown` and `imgproc::pyr_down` | One 5×5 binomial level per call with replicated edges. GPU exact on odd padded crops and single pixels. No device-resident pyramid cache. |
| cudev | Device image access and borders | [Internal CUDA Raster](crates/plimzi-cuda/src/raster.cuh) | Read-only packed samples with edge replication shared by blur and pyramid kernels. Hardware tested. Internal replacement only, no public C++ templates. |
| cudabgsegm, cudafeatures2d, cudaoptflow, cudastereo | GPU foreground, corners and block matching | `cuda::{Operation, decode_flow}` | Gray8 fixed-background masks, FAST-9 scores after suppression, 3×3 dense flow and stereo. Hardware tests compare each pixel with CPU results. Flow search radius ≤7 and disparity ≤254. |
| cudaarithm, cudafilters, cudaimgproc, cudawarping | GPU arithmetic, blur, color and resize | `cuda::{Cuda, Operation}` | Saturating add, replicated box blur, luma, Gray8 threshold and nearest resize. Exact hardware tests on padded Gray8, RGB8 and RGBA8. Host copies each call. |
| hdf | HDF5 grayscale and RGB storage | [Python hdf extra](bindings/python/README.md) with h5py and NumPy | Single uint8 dataset, bounded pixel count and exclusive creation. Tested with compressed data and invalid shapes. Python only. |
| python | CPython extension | [PyO3 and maturin](bindings/python/README.md) | Packed RGB8 grayscale and Gray8 box blur. Tested on Linux with CPython 3.13. Local builds only. |
| world, ts | aggregate build and testing | Cargo facade, `cargo test --workspace --all-features` and [reference jobs](.github/workflows/reference.yml) | Rust workflow replacements. No OpenCV ABI. |

## Unsupported directories

These are open work items. No exclusion, ownership or hardware support is implied.

| Upstream directories | Remaining work |
| --- | --- |
| dnns_easily_fooled | [Confidence study](reference/RESEARCH.md) checked against ONNX Runtime on a synthetic fixture. Legacy Caffe and evolutionary research scope, ownership and approved models remain undecided. |
| cannops | [Experimental worker](adapters/README.md) for saturated Gray8 addition. CPU contract and CANN headers checked. Needs Ascend hardware, SDK verification and a backend owner. |
| fastcv | [Experimental worker](adapters/README.md) for Gaussian blur and half-size reduction. CPU contract and headers checked. Needs FastCV hardware, SDK verification and a backend owner. |

## Excluded directories

| Upstream directories | Reason |
| --- | --- |
| java, js, julia, matlab | Python is the only maintained language binding. Other bindings are deferred to possible future releases. |
| objc | macOS and Objective-C bindings are outside the current [roadmap](ROADMAP.md). |

## Models, dependencies and fixtures

* The optional ONNX loader accepts a topologically ordered default-domain opset 13 graph with one input and one final output
  in IR versions 7 through 9. Input and output must be static float32
  `[1,N]` or `[1,C,H,W]` tensors. Supported nodes are MatMul with a constant right matrix,
  equal-shape activation or constant-right broadcast Add, Sub, Mul and Div, channel Concat, inference BatchNormalization,
  Identity, Tanh, LeakyRelu, Relu, Sigmoid, single-axis Softmax, Flatten (axis 1), 2D Conv with
  optional bias, MaxPool, AveragePool and GlobalAveragePool. Spatial layers
  allow explicit padding and strides, unit dilation, grouped and depthwise
  convolution and at most
  64 million aggregate kernel taps. The [generated edge model](reference/model.py)
  agrees with ONNX ReferenceEvaluator and ONNX Runtime within 1e-6.
  Reshape, Transpose, Squeeze and Unsqueeze support intermediate ranks
  2–6 with leading dimension one. Shape and axes inputs are embedded
  int64 vectors. The [layout fixture](reference/layout_model.py) checks
  the resulting channel order against two ONNX CPU engines.
  Initializers are embedded and consumed once. The limits are 1 MiB of
  encoded protobuf, 128 nodes, 128 initializers and 65,536 elements per
  activation. Parser overhead is additional. External data, dynamic axes,
  auto padding and quantized models are unsupported.
  The `blob` helper returns NCHW. Check `Network::input_shape` before passing
  its contiguous samples to `run`. The patch-based vision adapters expect Gray8.
* The optional [Rust ONNX Runtime adapter](docs/tutorials/31-vision-evaluation.md#run-the-same-models-directly-from-rust) runs trusted YOLO exports with a dynamically loaded CPU library.
* Optional [Python CPU runners](bindings/python/README.md#run-a-trusted-model) use ONNX Runtime and LiteRT for trusted static float32 models.
* `formats` uses the pure Rust codecs in `image`. `objdetect` uses `roxmltree` for LBP XML, `quircs`
  for QR recognition and `qrcode` as a development-only fixture generator.
  `dnn` uses `prost` with field numbers checked against the pinned
  OpenCV ONNX protobuf schema. [Cargo.lock](Cargo.lock) records versions.
  No pretrained weights or third-party images are distributed.
* To exercise font rendering with a local Latin TrueType file, run
  `PLIMZI_FONT=/path/to/font.ttf cargo test -p plimzi-contrib --features fonts -- --ignored`.
  Tested with DejaVu Sans on Linux. No font assets are shipped.
* Fixtures are generated in tests. As a separate manual check, running
  `measure` on `samples/data/fruits.jpg` in the pinned OpenCV 5.1.0 checkout
  gave an Otsu cutoff of 82 and 71 eight-connected regions after opening.
  The largest region contained 125,048 pixels. This is a reproducibility
  observation for that image and decoder version.
* Linux reference jobs use CMake, Ninja, Python 3, FFmpeg, ffprobe and a C++17 compiler.
  Check out each pinned source under `$work/opencv-$tag`,
  `$work/opencv_contrib-$tag` and `$work/opencv_extra-$tag`, then run
  `bash reference/compare.sh "$tag" "$work"`. Include the DynaFu depth directory
  as shown in [reference CI](.github/workflows/reference.yml).
