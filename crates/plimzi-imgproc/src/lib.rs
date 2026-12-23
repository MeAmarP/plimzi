//! Scalar image processing operations on owned buffers or borrowed views.
#![forbid(unsafe_code)]

mod area;
pub use area::resize_area;
mod filter;
pub use filter::{filter_2d, gaussian_blur, gaussian_plane};
use plimzi_core::{Image, ImageError, ImageView, ImageViewMut, PixelFormat};

/// Converts RGB to grayscale with rounded BT.601 luma weights, ignoring alpha, or copies grayscale input.
pub fn grayscale(input: ImageView<'_>) -> Result<Image, ImageError> {
    let mut output = Image::zeros(input.width(), input.height(), PixelFormat::Gray8)?;
    grayscale_into(input, output.view_mut())?;
    Ok(output)
}

/// Writes the result of [grayscale] into an existing strided view.
pub fn grayscale_into(
    input: ImageView<'_>,
    mut output: ImageViewMut<'_>,
) -> Result<(), ImageError> {
    let dst = output.view();
    if (dst.width(), dst.height(), dst.format())
        != (input.width(), input.height(), PixelFormat::Gray8)
    {
        return Err(ImageError::ShapeMismatch);
    }

    for y in 0..output.view().height() {
        let dst = output.row_mut(y).unwrap();
        let src = input.row(y).expect("row within input height");
        match input.format() {
            PixelFormat::Gray8 => dst.copy_from_slice(src),
            PixelFormat::Rgb8 | PixelFormat::Rgba8 => {
                for (pixel, rgb) in dst
                    .iter_mut()
                    .zip(src.chunks_exact(input.format().channels()))
                {
                    let sum =
                        299 * u32::from(rgb[0]) + 587 * u32::from(rgb[1]) + 114 * u32::from(rgb[2]);
                    *pixel = ((sum + 500) / 1000) as u8;
                }
            }
        }
    }
    Ok(())
}

/// Averages each channel over a 3×3 window with replicated edges and nearest rounding.
pub fn box_blur_3x3(input: ImageView<'_>) -> Result<Image, ImageError> {
    let mut output = Image::zeros(input.width(), input.height(), input.format())?;
    box_blur_3x3_into(input, output.view_mut())?;
    Ok(output)
}

/// Writes the result of [box_blur_3x3] into an existing strided view.
pub fn box_blur_3x3_into(
    input: ImageView<'_>,
    mut output: ImageViewMut<'_>,
) -> Result<(), ImageError> {
    let dst = output.view();
    if (dst.width(), dst.height(), dst.format()) != (input.width(), input.height(), input.format())
    {
        return Err(ImageError::ShapeMismatch);
    }
    let channels = input.format().channels();
    for y in 0..output.view().height() {
        let dst = output.row_mut(y).unwrap();
        let above = y.saturating_sub(1);
        let below = (y + 1).min(input.height() - 1);
        let rows = [above, y, below].map(|row| input.row(row).expect("clamped row index"));
        for (x, pixel) in dst.chunks_exact_mut(channels).enumerate() {
            let left = x.saturating_sub(1) * channels;
            let middle = x * channels;
            let right = (x + 1).min(input.width() - 1) * channels;
            for (channel, value) in pixel.iter_mut().enumerate() {
                let sum: u16 = rows
                    .iter()
                    .map(|row| {
                        u16::from(row[left + channel])
                            + u16::from(row[middle + channel])
                            + u16::from(row[right + channel])
                    })
                    .sum();
                *value = ((sum + 4) / 9) as u8;
            }
        }
    }
    Ok(())
}

/// Resizes by nearest neighbor, mapping each destination index using floor scaling.
pub fn resize_nearest(
    input: ImageView<'_>,
    width: usize,
    height: usize,
) -> Result<Image, ImageError> {
    let mut output = Image::zeros(width, height, input.format())?;
    resize_nearest_into(input, output.view_mut())?;
    Ok(output)
}

/// Writes the result of [resize_nearest] into an existing strided view.
pub fn resize_nearest_into(
    input: ImageView<'_>,
    mut output: ImageViewMut<'_>,
) -> Result<(), ImageError> {
    let (width, height) = (output.view().width(), output.view().height());
    if output.view().format() != input.format() {
        return Err(ImageError::ShapeMismatch);
    }
    let channels = input.format().channels();
    for y in 0..output.view().height() {
        let dst = output.row_mut(y).unwrap();
        let source_y = (y as u128 * input.height() as u128 / height as u128) as usize;
        let src = input.row(source_y).expect("scaled row index");
        for (x, pixel) in dst.chunks_exact_mut(channels).enumerate() {
            let source_x = (x as u128 * input.width() as u128 / width as u128) as usize;
            let start = source_x * channels;
            pixel.copy_from_slice(&src[start..start + channels]);
        }
    }
    Ok(())
}

mod multilevel;
pub use multilevel::multi_otsu;
mod segmentation;
pub use segmentation::{
    Component, Components, Connectivity, class_components, connected_components, dilate_3x3,
    erode_3x3, histogram, otsu_threshold, threshold, threshold_into,
};

fn require_gray(input: ImageView<'_>) -> Result<(), ImageError> {
    if input.format() != PixelFormat::Gray8 {
        return Err(ImageError::UnsupportedFormat);
    }
    Ok(())
}

fn filled<T: Clone>(len: usize, value: T) -> Result<Vec<T>, ImageError> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|_| ImageError::AllocationFailed)?;
    data.resize(len, value);
    Ok(data)
}

mod edges;
pub use edges::{Derivative, canny, gradient, log_edges, sobel};

mod transform;
pub use transform::{TemplateMatch, match_template, remap_nearest, warp_perspective};

mod drawing;
pub use drawing::{bitmap_text, contours, line};

pub mod backend;

mod pyramid;
pub use pyramid::pyr_down;

mod cascade;
pub use cascade::{ContrastStage, contrast_cascade};

mod linear;
pub use linear::{remap_bilinear, resize_bilinear, warp_affine, warp_bilinear};

pub mod basis;
pub mod blind;
mod clahe;
pub mod coding;
pub mod color;
pub mod color16;
pub mod frequency;
pub mod gray16;
pub mod intensity;
mod means;
pub mod morphology;
pub mod overlap;
pub mod regions;
pub mod shape;
pub mod snake;
pub mod spatial;
pub mod tomography;
pub mod wavelet;
