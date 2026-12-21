//! Python bridge for packed RGB8 and Gray8 buffers.
#![forbid(unsafe_code)]
use plimzi::{
    core::{Image, ImageError, ImageView, PixelFormat},
    imgproc,
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};

fn process<'py>(
    py: Python<'py>,
    data: &[u8],
    width: usize,
    height: usize,
    format: PixelFormat,
    op: fn(ImageView<'_>) -> Result<Image, ImageError>,
) -> PyResult<Bound<'py, PyBytes>> {
    let invalid = |e: ImageError| PyValueError::new_err(e.to_string());
    let expected = Image::byte_len(width, height, format).map_err(invalid)?;
    if data.len() != expected {
        return Err(invalid(ImageError::InvalidBufferLength));
    }
    let view = ImageView::from_bytes(width, height, format, width * format.channels(), data)
        .map_err(invalid)?;
    let result = py.detach(|| op(view)).map_err(invalid)?;
    Ok(PyBytes::new(py, result.as_bytes()))
}

/// Convert exactly width * height RGB byte triples to Gray8 bytes.
#[pyfunction]
fn grayscale<'py>(
    py: Python<'py>,
    data: &[u8],
    width: usize,
    height: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    process(
        py,
        data,
        width,
        height,
        PixelFormat::Rgb8,
        imgproc::grayscale,
    )
}

/// Apply a replicated-edge 3 by 3 box filter to packed Gray8 bytes.
#[pyfunction]
fn blur_gray<'py>(
    py: Python<'py>,
    data: &[u8],
    width: usize,
    height: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    process(
        py,
        data,
        width,
        height,
        PixelFormat::Gray8,
        imgproc::box_blur_3x3,
    )
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(grayscale, module)?)?;
    module.add_function(wrap_pyfunction!(blur_gray, module)?)
}
