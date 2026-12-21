//! Packed image operations for JavaScript typed arrays.
#![forbid(unsafe_code)]
use plimzi::{
    core::{Image, ImageView, PixelFormat},
    imgproc,
};
use wasm_bindgen::prelude::*;

fn view(
    data: &[u8],
    width: f64,
    height: f64,
    format: PixelFormat,
) -> Result<ImageView<'_>, JsError> {
    let dimension = |n: f64| {
        if n.fract() == 0. && n > 0. && n <= u32::MAX as f64 {
            Ok(n as usize)
        } else {
            Err(JsError::new("expected positive integer dimensions"))
        }
    };
    let (w, h) = (dimension(width)?, dimension(height)?);
    if Image::byte_len(w, h, format)? != data.len() {
        return Err(JsError::new("expected tightly packed image bytes"));
    }
    Ok(ImageView::from_bytes(
        w,
        h,
        format,
        w * format.channels(),
        data,
    )?)
}

/// Convert packed RGB8 to Gray8.
#[wasm_bindgen]
pub fn grayscale(data: &[u8], width: f64, height: f64) -> Result<Vec<u8>, JsError> {
    let input = view(data, width, height, PixelFormat::Rgb8)?;
    Ok(imgproc::grayscale(input)?.as_bytes().to_vec())
}

/// Filter packed Gray8 with a replicated-edge 3 by 3 box.
#[wasm_bindgen(js_name = blurGray)]
pub fn blur_gray(data: &[u8], width: f64, height: f64) -> Result<Vec<u8>, JsError> {
    let input = view(data, width, height, PixelFormat::Gray8)?;
    Ok(imgproc::box_blur_3x3(input)?.as_bytes().to_vec())
}
