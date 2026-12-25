# Learn Plimzi

Start with three pixels you can check by hand. Later lessons cover reusable frame graphs, GPU execution and multi-camera geometry. Each lesson has a complete program, a result you can verify and an experiment.

Use the [digital image processing guide](fundamentals.md) to find an algorithm by topic and check its limits.

To open a photo right away, jump to [Load JPEG and PNG files](tutorials/04-codecs.md). Both sample photos are included in the checkout.

## Set up once

Use Rust 1.85.1 or newer. Run `rustc --version` and `cargo --version` to check your installation. Start in the root of this checkout. These commands create a sibling project so you can experiment without editing the library.

```sh
cargo new ../plimzi-lab
cd ../plimzi-lab
cargo add plimzi --path ../plimzi
```

This assumes your checkout is named `plimzi`. Adjust the path if you cloned it elsewhere. Plimzi is unpublished, so keep the path dependency. You can run the first lessons without a camera, external files, OpenCV or a GPU.

For each lesson, replace the contents of **plimzi-lab/src/main.rs** with one Rust block at a time. Run `cargo run` in the lab. Optional lessons show a `cargo add` command that enables the features they use. Running that command again can add more features to the same dependency.

## Choose a lesson

| Level | Lesson | What you will check |
| --- | --- | --- |
| Beginner | [1. Your first image](tutorials/01-first-image.md) | RGB ordering, grayscale and a binary file round trip |
| Beginner | [2. Crop a padded image](tutorials/02-views.md) | Borrowing, byte strides and safe in-place edits |
| Beginner | [3. Count bright objects](tutorials/03-measure.md) | Thresholds, connected regions and centroids |
| Beginner | [4. Load JPEG and PNG files](tutorials/04-codecs.md) | File input, pixel formats, decoding limits and PNG transparency |
| Intermediate | [5. Estimate a soft mask](tutorials/05-matting.md) | Foreground seeds, uncertain pixels and contrast |
| Advanced | [6. Process a frame stream](tutorials/06-streaming.md) | Graph scheduling, shape checks and reuse |
| Advanced | [7. Choose a device](tutorials/07-cuda.md) | CUDA correctness, fallback and measured transfer costs |
| Advanced | [8. Reconstruct a landmark](tutorials/08-reconstruction.md) | Camera conventions, parallax and reprojection error |
| Advanced | [9. Validate an ONNX detector](tutorials/09-onnx.md) | Reference probabilities, window stride and suppression |
| Advanced | [10. Verify a camera overlay](tutorials/10-overlays.md) | Occlusion, perspective and image differences |
| Intermediate | [11. Store and resample a crop](tutorials/11-sampling.md) | Byte limits, inverse coordinates and half-pixel shifts |
| Intermediate | [12. Preserve precision and timing](tutorials/12-precision.md) | 16-bit images, metadata and animation budgets |
| Advanced | [13. Measure a feature match](tutorials/13-matching.md) | ORB, SIFT and known translation |
| Advanced | [14. Calibrate and rectify](tutorials/14-calibration.md) | Camera fitting, stereo alignment and depth |
| Advanced | [15. Refine a reconstruction](tutorials/15-bundle.md) | Anchors, pose updates and reprojection error |
| Intermediate | [16. Run a convolution](tutorials/16-convolution.md) | Padded rows, NCHW layout and probability checks |
| Intermediate | [17. Track and stitch](tutorials/17-motion.md) | Motion direction, registration and seams |
| Advanced | [18. Fuse depth frames](tutorials/18-fusion.md) | RGB-D tracks, ICP and voxel colors |
| Advanced | [19. Compare backends](tutorials/19-backends.md) | SIMD, GPU selection and transfer costs |
| Beginner | [20. Analyze local images and videos](tutorials/20-local-media.md) | File decoding, foreground masks and checking timestamps |
| Intermediate | [21. Smooth a noisy edge](tutorials/21-detail.md) | Guided filtering, PSNR and connected superpixels |
| Advanced | [22. Recover ChArUco corners](tutorials/22-charuco.md) | Marker geometry, missing observations and stable corner IDs |
| Advanced | [23. Track motion on the CPU](tutorials/23-cpu-vision.md) | ONNX segmentation, connected regions, detection boxes and multi-object tracking |
| Intermediate | [24. Detect objects in a photograph](tutorials/24-cascade.md) | Integral images, LBP cascades, area averaging and window votes |
| Beginner | [25. Improve contrast](tutorials/25-contrast.md) | Stretching, histogram equalization and entropy |
| Intermediate | [26. Separate touching regions](tutorials/26-basins.md) | Watershed labels, centroids and photo segmentation |
| Advanced | [27. Remove periodic stripes](tutorials/27-frequency.md) | Fourier filtering and signed reconstruction |
| Advanced | [28. Track subtle 16-bit changes](tutorials/28-sensor.md) | Fixed calibration, shape descriptors, IoU, Dice and track IDs |
| Intermediate | [29. Detect and track objects with YOLOv3-tiny](tutorials/29-yolo.md) | COCO boxes, confidence, letterboxing and track IDs |
| Advanced | [30. Choose a YOLO detector through v7](tutorials/30-yolo-family.md) | Native tiny graphs, PyTorch and ONNX exports, output compatibility |
| Advanced | [31. Evaluate YOLOv8 on annotated images](tutorials/31-vision-evaluation.md) | Recovery, instance masks, semantic maps and RGB16 |
| Intermediate | [32. Decode SSD and RT-DETR predictions](tutorials/32-detectors.md) | Anchors, query ranking, suppression and pretrained CPU comparisons |

For a Python example, see the [Python binding tutorial](../bindings/python/README.md).

## Troubleshooting

* **Unresolved import** — check the feature command in the lesson and run `cargo tree -e features` in the lab. Features on the Plimzi dependency are separate from features defined by your application.
* **InvalidBufferLength** — check byte count, channels and any row padding. Lesson 2 shows how to compute the last accessible byte.
* **UnsupportedFormat** — many analysis operators expect Gray8. Call `grayscale` before passing RGB or RGBA into one of them.
* **ShapeMismatch** — compare width, height and format. A graph compiled for one camera resolution needs recompilation after a resolution change.

## Verify the lessons

From the **Plimzi checkout**, run `cargo test -p plimzi --doc --all-features` to execute the programs as documentation tests. Use `cargo doc --workspace --all-features --no-deps --open` to browse the Rust API. See the [support matrix](../COVERAGE.md) for limitations and [benchmarks](../reference/BENCHMARKS.md) for measurement details.
