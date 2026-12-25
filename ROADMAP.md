# Plimzi roadmap

Plimzi will be a native Rust computer vision library distributed through Cargo. The goal is **workflow parity** with OpenCV's main and contrib modules, with a supported path for each inventoried capability. A Rust API owns its data and exposes types and errors appropriate to Rust. Users can migrate via documented mappings for behavior, formats, and data exchange.

Use [OpenCV 5.1.0](https://github.com/opencv/opencv/releases/tag/5.1.0) as the primary reference and [OpenCV 4.14.0](https://github.com/opencv/opencv/releases/tag/4.14.0) as a migration reference. Build the reference jobs with matching main, contrib, and test data tags where available. The tables consolidate the [5.x main tree](https://github.com/opencv/opencv/tree/5.x/modules), the [5.x contrib tree](https://github.com/opencv/opencv_contrib/tree/5.x/modules), and the [4.x contrib tree](https://github.com/opencv/opencv_contrib/tree/4.x/modules) into work packages. Freeze exact tag inventories as the first tracking task. The [4-to-5 migration guide](https://github.com/opencv/opencv/wiki/OpenCV-4-to-5-migration) explains renamed and moved functionality. Track the [5.1 additions](https://github.com/opencv/opencv/wiki/OpenCV-5.1) in the relevant work packages.

Use the [implementation checklist](docs/implementation.md) to track work by priority. For current implementation status and remaining gaps, see the [migration map](COVERAGE.md). Start with the [hands-on tutorials](docs/README.md) to try supported workflows. Run `python3 reference/check_coverage.py` to reconcile the map against both upstream inventories.

## Current focus

Prioritize portable CPU vision algorithms, inference, object detection,
tracking and segmentation on x86-64 and ARM64. Exercise the same pipeline
on 32-bit Linux x86. Use generated scenes with known labels and local media.
Keep optional accelerators, vendor adapters and live capture outside this
work. Track accuracy and limits separately for each workflow.

Use the [image processing checklist](docs/fundamentals.md) to track CPU
coverage from sampling and intensity transforms through reconstruction,
segmentation and recognition. Record the format, border rules and reference
checks for each operator. Keep unsupported methods visible in the checklist.

### Vision delivery order

1. Keep preprocessing, postprocessing, tracking and classical algorithms in
   Rust. Retain the bounded native DNN engine for small static graphs. Add
   operators when a target model needs them and include a numerical fixture.
2. Offer an opt-in CPU ONNX Runtime backend directly from Rust for larger
   trusted models. Start with YOLO detection and instance segmentation.
   Reuse the same Rust decoders and compare outputs on labeled local files.
   Keep the default build independent of Python and ONNX Runtime. Require
   explicit backend selection and report failures without silent fallback.
3. Measure detection and segmentation on larger labeled sets, then evaluate
   tracker ID switches under occlusion. Extend semantic segmentation, face
   landmarks, pose and optical flow according to measured gaps.
4. Profile latency and peak memory on x86-64 and ARM64 before optimizing.
   Track Python as the only maintained language binding. Keep Python model
   workers available for existing workflows.

## Architecture

Start with a Cargo facade and core, image processing, and codec crates. Add domain crates when a phase requires them. Domain crates depend on core and reuse lower-level algorithms in one direction. The facade reexports the supported surface and enables optional crates through additive Cargo features. Rust algorithms and pure Rust dependencies are allowed in the default build. Default builds require no OpenCV installation or external SDK. Keep system codecs, device capture, graphics, vendor runtimes, and FFI in opt-in adapters.

Use typed owned images and borrowed strided views with checked geometry, explicit channel order, and zero-copy regions of interest. Add mutable views with exclusive borrowing and reusable destination buffers. Introduce matrices and N-D tensors as distinct types with shared layout rules where appropriate. Document accumulation, rounding, saturation, NaN handling, border behavior, and coordinate conventions before the corresponding APIs stabilize.

Begin with scalar CPU implementations as the correctness reference. Add multithreading and SIMD after measuring representative workloads. Backends declare supported operations, formats, and devices and expose transfer costs and failure modes. Missing capabilities return typed errors. Keep CPU fallback explicit and test it. Add optional GPU compute, external inference, and platform services behind those boundaries.

## Main module implementation

| Phase | OpenCV modules | Work and acceptance workflow |
| --- | --- | --- |
| 0–1 | `core` | Ship checked image storage, strides, ROIs, types, and errors. Extend to masks, arithmetic, reductions, broadcasting, N-D arrays, linear algebra, FFT, and serialization. Verify padded buffers, checked overflow, and numerical residuals. |
| 0–1 | `imgproc` | Ship color conversion, blur, and resize. Add thresholding, histograms, gradients, Canny, morphology, contours, connected components, template matching, drawing and text, remap, and warps. Validate a segmentation and measurement pipeline on synthetic and real images. |
| 0–1 | `imgcodecs` | Begin with Netpbm fixtures, then support PNG and JPEG with pure Rust dependencies. Expand to TIFF, WebP, GIF, and other tagged formats, including metadata, alpha, animation, and bit depth per format. Add resource limits and format-specific round trips. |
| 2 | `features` / `features2d`, `flann` | Add FAST, Harris/GFTT, ORB, SIFT, MSER, brute-force matching, then indexed neighbor search. Measure descriptor repeatability, matching precision, and approximate search recall. Add learned features once inference is available. |
| 2 | `geometry`, `calib`, `stereo` / `calib3d` | Add computational geometry, homography and robust estimation, PnP, triangulation, calibration, undistortion, rectification, and stereo matching. Validate reprojection, pose, and disparity on known scenes. |
| 2–3 | `video`, `videoio`, `highgui` | Implement Kalman filtering, background subtraction, sparse/dense optical flow, and tracking primitives. Define frame source/sink APIs with timestamps, then add platform capture and codec adapters. Provide optional viewing and input. Exercise file playback and camera capture on supported systems. |
| 2–3 | `objdetect` | Start with QR, ArUco, ChArUco, and barcode workflows. Add model-based detectors after DNN. Measure detection and decoding against varied images and document model requirements. |
| 3 | `dnn` | Implement preprocessing and postprocessing, a bounded model loader, and native CPU inference for a declared ONNX operator and opset subset. Add an optional ONNX Runtime adapter for broader compatibility. Track TFLite separately. Publish model, operator, dtype, and shape support with numerical tests. |
| 3 | `photo`, `stitching` | Build denoising, inpainting, exposure fusion, and tone mapping. Compose feature matching, camera estimation, seams, and blending into a panorama pipeline. Report image quality and alignment error on fixed inputs. |
| 4 | `ptcloud` and 5.1 3D capabilities | Add cloud I/O, normals, filtering, registration, RGB-D fusion, and mesh output. Stage visual odometry, visualization, and splat support behind tested interfaces. Validate synthetic ground truth and real sequences. |
| 4 | `ml`, `gapi` | Preserve the 4.x main workflows. These modules moved to contrib in 5.x. Implement classical estimators with model interchange where feasible, plus typed graphs, scheduling, memory reuse, and streaming. Validate reference predictions and graph execution. |
| 4+ | `world`, `ts`, `python` | Use the Cargo facade and shared testing harness as counterparts to the aggregate and testing targets. Maintain Python as the sole language binding. Reconsider other languages in future releases. |

## Contrib implementation

Start contrib work once the underlying main algorithms have stable contracts. Assign a maintainer and fixtures to each supported capability. Promote modules individually as they meet the same quality gates as the main crate.

| Track | Upstream modules | First scope and implementation path |
| --- | --- | --- |
| Extended imaging | `ximgproc`, `xphoto`, `intensity_transform`, `quality`, `img_hash` | Native guided/joint filters, thinning, superpixels, white balance, tone curves, PSNR/SSIM, and perceptual image fingerprints. Extend each family from published fixtures. |
| Features and registration | `xfeatures2d`, `line_descriptor`, `shape`, `reg` | Native BRIEF and additional descriptors, line matching, shape distance, and subpixel registration. Track provenance and evaluate rights for each implementation and fixture. |
| Motion | `bgsegm`, `optflow`, `tracking`, `videostab`, `superres` | Add background models, dense flow variants, KCF/CSRT, motion estimation and stabilization, then multi-frame super-resolution. Measure endpoint error, tracking overlap, and output quality. |
| Specialized image algorithms | `alphamat`, `bioinspired`, `fuzzy`, `hfs`, `saliency`, `signal`, `phase_unwrapping` | Native trimap matting, retinal models, fuzzy filters, region segmentation, saliency maps, signal transforms, and phase reconstruction. Start with small known-answer datasets. |
| Calibration and reconstruction | `aruco`, `mcc`, `ccalib`, `rgbd`, `sfm`, `stereo` / `xstereo`, `structured_light`, `surface_matching`, `rapid` | Reuse main marker, color calibration, geometry, stereo, and point-cloud primitives. Add omnidirectional and multi-camera calibration, RGB-D extensions, bundle adjustment, additional stereo costs, Gray code depth, surface matching, and silhouette tracking. |
| Detection and models | `xobjdetect`, `dpm`, `face`, `text`, `wechat_qrcode`, `dnn_objdetect`, `dnn_superres`, `cnn_3dobj` | Native HOG, cascade inference, and classical face models, then reuse the model runner for scene text, QR variants, detection, super-resolution, and object pose. Record model and asset provenance. Assess legacy model-format import or offline conversion per workflow. |
| Inference research | `dnns_easily_fooled` | Track as a research module. Evaluate scope, reference behavior, and ownership before committing to support. |
| Graphs and learning | `gapi`, `ml` | Implement once in the main roadmap above and map both upstream versions to the same Rust API. |
| Data and developer tools | `datasets`, `plot`, `cvv`, `viz`, `ovis`, `freetype`, `hdf` | Publish dataset readers, plotting and inspection tools, and 3D visualization. Add optional font and HDF5 adapters with documented deployment requirements. |
| Acceleration | `cudaarithm`, `cudabgsegm`, `cudacodec`, `cudafeatures2d`, `cudafilters`, `cudaimgproc`, `cudalegacy`, `cudaobjdetect`, `cudaoptflow`, `cudastereo`, `cudawarping`, `cudev`, `cannops`, `fastcv` | Map workloads to shared public algorithms and backend capability tables. Prioritize CPU/SIMD, then a portable GPU backend. Add CUDA, hardware video codecs, Ascend, and FastCV adapters when hardware and owners are available. Validate results and benchmark with transfers included. |

## Milestones and completion criteria

| Milestone | Deliverable |
| --- | --- |
| Foundation | Cargo workspace and a deterministic load → grayscale → blur → resize → save example. Set image and stride invariants with boundary tests. |
| First public alpha | PNG/JPEG workflows, standard image operators, at least two maintained examples, published docs, package metadata, platform CI, and a public coverage table. |
| Vision beta | Feature matching, geometric estimation, camera calibration, stereo, and frame processing. Validate at least one complete workflow per domain with published reference data and results. |
| Stable 1.0 | Stabilize the supported Rust API, pass the release gates for every advertised capability, and validate end-to-end adoption with downstream users. Publish remaining parity gaps. |
| Full scope | Every frozen main and contrib inventory row has native or backend support, or a documented upstream move, replacement, or exclusion with a maintainer decision. Label unsupported or replaced behavior explicitly and track full behavioral parity separately from production readiness. |

For each capability, record the upstream tag and symbol, Rust entry point, dependencies, supported types and configuration, compatibility class, test fixtures, benchmark, owner, and release status. Use exact comparisons where outputs have exact semantics, numeric tolerances for floating-point operations, and quality metrics for estimators and model pipelines. Keep OpenCV reference jobs isolated from the shipped dependency graph and separately compare 4.x behavior where it differs.

Run formatting, Clippy, tests, docs, and package checks for default and supported feature sets. Test Linux x86-64, Linux ARM64 and Windows x86-64 on stable Rust and the published minimum Rust version. macOS and Objective-C bindings are currently outside the project scope. Use property tests for shape and stride invariants, fuzz malformed codecs and model inputs with resource limits, and validate unsafe SIMD and FFI separately. Test backends on real devices for any capability advertised as supported.

Publish latency, throughput, peak memory, and allocation counts for representative resolutions and CPU configurations. Measure scalar, optimized CPU, and hardware paths separately with warmup and setup rules published. Establish regression budgets once reference data is available. Require release candidates to meet the correctness matrix and their advertised performance budgets.

Choose a distinct public name and review crate availability before release. Plimzi is licensed under [Apache-2.0](LICENSE). Record origins and notices for adapted code, dependencies, models, datasets, and fixtures. OpenCV publishes its license terms and licenses current releases under Apache-2.0. [OpenCV licensing](https://opencv.org/license/)

Publish a contributor guide, code of conduct, security contact, contribution terms, and module maintainers before inviting contributions. Use small issue templates for porting requests and attach the acceptance tests and reference version. Version stable APIs with SemVer, publish migration notes and the platform matrix, and package on crates.io with generated Rust API docs. Treat pilot users and maintainers for optional backends as release requirements for the capabilities they support.

## First implementation queue

1. Define the owned image and borrowed view contracts, validate dimensions and strides, and add zero-copy crops.
2. Implement scalar grayscale, a small blur, and nearest-neighbor resize with documented rounding and borders.
3. Add bounded Netpbm decoding and encoding and wire up a runnable Cargo example. Test padded rows, truncated input, and a round trip.
4. Run the Cargo build, formatting, test and lint checks. Add pinned OpenCV comparison jobs and PNG/JPEG support as the first alpha tasks.
