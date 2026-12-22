# Digital image processing on the CPU

Use this guide to find a method, its assumptions and a way to test it. The topic order follows the [fourth edition contents of *Digital Image Processing* by Rafael C. Gonzalez and Richard E. Woods](https://imageprocessingplace.com/downloads_V3/dip4e_downloads/dip4e_sample_book_material/dip4e_detailed_TOC.pdf). Chapter 1 introduces the field. The remaining chapters provide a checklist of technique families. Each row describes a working subset. The final column gives examples of outstanding work.

Start with [contrast](tutorials/25-contrast.md), then try [separating regions](tutorials/26-basins.md) and [frequency filtering](tutorials/27-frequency.md). All three use the default features on CPU. To check a local photograph, run the following from the workspace root with a new output path.

```sh
cargo run --locked --features formats --example segment -- input.jpg mask.pgm
```

The [example](../examples/segment.rs) converts to gray, removes impulse noise, enhances local contrast, chooses an Otsu cutoff and refines the resulting boundary. White pixels represent the bright class. One object can contain several shades, so inspect the mask before interpreting its area as an object measurement.

## Find an implementation

Paths in the table are relative to `plimzi::imgproc` unless another crate is named. The default build uses Rust on the CPU. Optional features are listed where needed.

| Chapter and task | Available APIs and techniques | Scope and open work |
| --- | --- | --- |
| 2 · Sample, quantize and combine | `resize_nearest`, `resize_bilinear`, `resize_area`, affine and perspective warps, `intensity::Transform::Quantize`, `plimzi::core::combine` for saturation, differences, blending and logic | For monochrome 16-bit data use `gray16::Gray16` for histogram, Otsu, threshold, equalization, smoothing, signed Sobel and inference normalization. See [lesson 28](tutorials/28-sensor.md). |
| 3 · Enhance contrast and spatial detail | `intensity` has LUTs, negative, log, gamma, stretch, slicing, bit planes, equalization, CLAHE and histogram matching or exact specification. `filter_2d`, `gaussian_blur` and `spatial` cover mean, rank, Laplacian and unsharp filters. | Most analytical filters use Gray8. CLAHE rounds tile sizes up independently. Uneven grids can differ from other libraries. |
| 4 · Filter in frequency space | `frequency::fft2` and `Spectrum` support a log display and ideal, Gaussian and Butterworth low, high, band and reject filters. | Use `Spectrum::notch_reject` for a conjugate pair of peaks and `frequency::homomorphic` for illumination. Both take frequencies in cycles per pixel. |
| 5 · Restore and reconstruct | `spatial::order_filter` includes adaptive median and trimmed mean. `spatial::mean_filter` provides geometric, harmonic and contraharmonic restoration. `spatial::local` handles known noise variance. `Spectrum::wiener` restores a known blur. `tomography::radon` supports direct and ramp-filtered backprojection. | Parallel beams at uniform angles. For unknown blur, `blind::deconvolve` alternates image and kernel updates with circular boundaries. The result depends on the chosen support and iteration count. Fan-beam reconstruction remains open. |
| 6 · Analyze transformed coefficients | `basis::{dct2, hadamard2, haar2}` and `pyr_down` cover orthonormal block transforms, multilevel Haar and pyramid reduction. | Direct DCT up to 256 × 256. Hadamard requires power-of-two axes. Haar requires divisibility at each level. `wavelet::cdf53` supports reversible integer lifting with symmetric extension, including odd sizes. |
| 7 · Work with color | `grayscale` and `color` provide RGB conversions to and from HSV, HSI, CMY and full-range BT.601 YCbCr, plus pseudocolor and hue masks. | Use degrees for hue. The red interval can wrap through zero. No ICC profile conversion. |
| 8 · Compress and mark | `intensity::entropy` measures bits per sample. `coding` provides run-length coding with optional left prediction and a fragile bit-plane watermark. Enable `formats` for PNG and JPEG via `plimzi::imgcodecs`. | Run pairs need external dimensions, prediction mode and a decode budget. Robust watermarking and standalone arithmetic coding remain open. |
| 9 · Clean up masks | `morphology::Element` supports flat erosion, dilation, opening, closing, gradient, boundary and both top hats. `hit_or_miss`, `reconstruct` and `fill_holes` share the module. Enable `contrib` for thinning. | Flat elements ignore out-of-frame samples. `morphology::nonflat` accepts signed heights and clips after the final pass. |
| 10 · Detect boundaries and partition regions | `gradient` supports Roberts, Prewitt, Sobel and Scharr. Also see `log_edges`, `canny`, `shape::hough_lines`, Otsu, local mean and Sauvola thresholds, connected components and `regions::{grow, distance_transform, watershed}`. | Euclidean distance to a zero pixel is infinite without background. Watershed assigns every pixel to a seed. `multi_otsu` requires at least one distinct level per class. |
| 11 · Evolve a boundary | `regions::chan_vese` updates a two-phase mask using intensity fit and a four-neighbor perimeter cost. | Discrete descent can reach a local minimum. Both classes must be present. `snake::fit` moves a closed polygon toward strong edges. Supply pixel centers without repeating the first vertex. Self-intersections are possible. |
| 12 · Describe shapes and features | `contours`, `shape::moments` with area, centroid, principal axis and seven Hu invariants. Enable `features` for keypoints and matching in [lesson 13](tutorials/13-matching.md). | Moments measure the entire nonzero set. Isolate one label per object. Pass a loop from `contours` to `shape::fourier_descriptor` with a power-of-two sample count. Compare loops with the same traversal direction. |
| 13 · Classify and recognize | `match_template`, `ml` for nearest neighbors, and `dnn` for bounded CPU inference. Try [lesson 23](tutorials/23-cpu-vision.md). | See [model coverage](../COVERAGE.md) for operator limits. `overlap::evaluate` measures per-class IoU and Dice. General neural network training remains open. |

## Choose the right representation

- Use `grayscale` once for RGB or RGBA inputs. Alpha is ignored. A histogram over a crop excludes row padding.
- Choose `match_histogram` to keep equal pixels equal. Choose `specify` for exact target counts when splitting tied values in raster order is acceptable.
- Use the signed Laplacian or `Spectrum::inverse` when negative values carry information. `Spectrum::image` rounds and clips for display. The spectrum zero-pads to powers of two and filtering wraps on the padded plane.
- Local statistics clip windows at image boundaries. Rank filters replicate edges. Record the boundary rule and neighborhood size when comparing outputs.
- For more than two brightness groups, call `multi_otsu(view, 3)?` and classify each pixel with `cuts.partition_point(|&t| t < pixel)`. The two returned cuts include the highest gray level in each lower class.
- Use the local Wiener estimator for spatially varying smoothing. Frequency-domain Wiener restoration needs a centered blur kernel and a noise-to-signal power ratio. Start with a positive ratio to limit amplification.

## Reproduce the checks

```sh
cargo test --locked -p plimzi-core -p plimzi-imgproc
cargo test --locked -p plimzi --doc
cargo doc --locked -p plimzi-imgproc --no-deps --open
```

Tests include all 512 binary 3×3 masks for distance, color round trips, transform energy and reconstruction, and filtered backprojection of a synthetic disk. CI runs the workspace on Linux x86-64 and ARM64, plus selected 32-bit x86 tests.

With the pinned checkouts described in [the reference workflow](../.github/workflows/reference.yml), run `bash reference/compare.sh 5.1.0 /path/to/scratch` and repeat with `4.14.0`. The [reference program](../reference/pipeline.cpp) and [Rust checks](../reference/filters.rs) use an 8×6 fixture. Median, cross morphology, signed Laplacian and horizontal Scharr require exact agreement. Equalization and CLAHE allow one gray level. Absolute tolerances are 1e−6 for Euclidean distance and 1e−9 for DCT and complex DFT coefficients.

The separate 512×480 fruit photograph regression checks mask dimensions, binary values and foreground area. This verifies repeatability on a fixed image. An annotated dataset would be needed to measure segmentation accuracy.
