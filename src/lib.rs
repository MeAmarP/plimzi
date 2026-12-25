//! Native Rust computer vision primitives.
#![forbid(unsafe_code)]

pub use plimzi_core as core;
pub use plimzi_imgcodecs as imgcodecs;
pub use plimzi_imgproc as imgproc;

#[cfg(feature = "features")]
pub use plimzi_features as features;

#[cfg(feature = "geometry")]
pub use plimzi_geometry as geometry;

#[cfg(feature = "video")]
pub use plimzi_video as video;

#[cfg(feature = "objdetect")]
pub use plimzi_objdetect as objdetect;

#[cfg(feature = "dnn")]
pub use plimzi_dnn as dnn;

#[cfg(feature = "photo")]
pub use plimzi_photo as photo;

#[cfg(feature = "ptcloud")]
pub use plimzi_ptcloud as ptcloud;

#[cfg(feature = "ml")]
pub use plimzi_ml as ml;

#[cfg(feature = "gapi")]
pub use plimzi_gapi as gapi;

#[cfg(feature = "contrib")]
pub use plimzi_contrib as contrib;

pub mod tutorials;

#[cfg(all(feature = "cuda", target_os = "linux", target_arch = "x86_64"))]
pub use plimzi_cuda as cuda;

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
pub mod gpu;

#[cfg(all(feature = "vendor", target_os = "linux"))]
pub mod vendor;

#[cfg(all(feature = "ort", not(target_arch = "wasm32")))]
pub mod onnx;
