//! Follow these lessons in order or select one by subject.
//! Enable all features to see the complete series.
#[doc = include_str!("../docs/tutorials/01-first-image.md")]
pub mod first_image {}
#[doc = include_str!("../docs/tutorials/02-views.md")]
pub mod views {}
#[doc = include_str!("../docs/tutorials/03-measure.md")]
pub mod measure {}
#[cfg(feature = "formats")]
#[doc = include_str!("../docs/tutorials/04-codecs.md")]
pub mod codecs {}
#[cfg(feature = "contrib")]
#[doc = include_str!("../docs/tutorials/05-matting.md")]
pub mod matting {}
#[cfg(all(feature = "gapi", feature = "video"))]
#[doc = include_str!("../docs/tutorials/06-streaming.md")]
pub mod streaming {}

#[cfg(all(feature = "cuda", target_os = "linux", target_arch = "x86_64"))]
#[doc = include_str!("../docs/tutorials/07-cuda.md")]
pub mod cuda {}

#[cfg(feature = "geometry")]
#[doc = include_str!("../docs/tutorials/08-reconstruction.md")]
pub mod reconstruction {}

#[cfg(feature = "dnn")]
#[doc = include_str!("../docs/tutorials/09-onnx.md")]
pub mod onnx {}

#[cfg(all(feature = "geometry", feature = "ptcloud", feature = "contrib"))]
#[doc = include_str!("../docs/tutorials/10-overlays.md")]
pub mod overlays {}

#[doc = include_str!("../docs/tutorials/11-sampling.md")]
pub mod sampling {}

#[cfg(feature = "formats")]
#[doc = include_str!("../docs/tutorials/12-precision.md")]
pub mod precision {}

#[cfg(feature = "features")]
#[doc = include_str!("../docs/tutorials/13-matching.md")]
pub mod matching {}

#[cfg(feature = "geometry")]
#[doc = include_str!("../docs/tutorials/14-calibration.md")]
pub mod calibration {}

#[cfg(feature = "geometry")]
#[doc = include_str!("../docs/tutorials/15-bundle.md")]
pub mod bundle {}

#[cfg(feature = "dnn")]
#[doc = include_str!("../docs/tutorials/16-convolution.md")]
pub mod convolution {}

#[cfg(all(feature = "video", feature = "photo"))]
#[doc = include_str!("../docs/tutorials/17-motion.md")]
pub mod motion {}

#[cfg(all(feature = "geometry", feature = "ptcloud"))]
#[doc = include_str!("../docs/tutorials/18-fusion.md")]
pub mod fusion {}

#[cfg(all(feature = "simd", feature = "gpu", not(target_arch = "wasm32")))]
#[doc = include_str!("../docs/tutorials/19-backends.md")]
pub mod backends {}

#[cfg(all(feature = "contrib", feature = "photo"))]
#[doc = include_str!("../docs/tutorials/21-detail.md")]
pub mod detail {}

#[cfg(feature = "objdetect")]
#[doc = include_str!("../docs/tutorials/22-charuco.md")]
pub mod charuco {}

#[cfg(all(feature = "dnn", feature = "objdetect"))]
#[doc = include_str!("../docs/tutorials/23-cpu-vision.md")]
pub mod cpu_vision {}

#[doc = include_str!("../docs/tutorials/25-contrast.md")]
pub mod contrast {}

#[doc = include_str!("../docs/tutorials/26-basins.md")]
pub mod basins {}

#[doc = include_str!("../docs/tutorials/27-frequency.md")]
pub mod frequency {}

#[cfg(all(feature = "dnn", feature = "objdetect"))]
#[doc = include_str!("../docs/tutorials/28-sensor.md")]
pub mod sensor {}

#[cfg(feature = "objdetect")]
#[doc = include_str!("../docs/tutorials/29-yolo.md")]
pub mod yolo {}

#[cfg(feature = "objdetect")]
#[doc = include_str!("../docs/tutorials/30-yolo-family.md")]
pub mod yolo_family {}

#[doc = include_str!("../docs/tutorials/31-vision-evaluation.md")]
pub mod vision_evaluation {}

#[cfg(feature = "objdetect")]
#[doc = include_str!("../docs/tutorials/32-detectors.md")]
pub mod detectors {}
