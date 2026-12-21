//! Narrow C ABI for packed image operations. See plimzi.h.
#![deny(unsafe_op_in_unsafe_fn)]
use plimzi::{
    core::{Image, ImageView, ImageViewMut, PixelFormat},
    imgproc::{box_blur_3x3_into, grayscale_into},
};

/// Apply an image operation using caller-owned buffers.
///
/// # Safety
/// The input must be readable and initialized and the output must be writable
/// and initialized for their stated lengths. Each buffer must lie within one
/// allocation. Neither buffer may be mutated by other threads during the call.
/// The caller must grant exclusive access to output for the entire call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plimzi_filter_u8(
    op: u32,
    src: *const u8,
    src_len: usize,
    width: usize,
    height: usize,
    dst: *mut u8,
    dst_len: usize,
) -> i32 {
    let format = match op {
        1 => PixelFormat::Rgb8,
        2 => PixelFormat::Gray8,
        _ => return 1,
    };
    if src.is_null()
        || dst.is_null()
        || Image::byte_len(width, height, format) != Ok(src_len)
        || Image::byte_len(width, height, PixelFormat::Gray8) != Ok(dst_len)
        || (src.addr() < dst.addr().saturating_add(dst_len)
            && dst.addr() < src.addr().saturating_add(src_len))
    {
        return 1;
    }
    std::panic::catch_unwind(|| {
        // SAFETY: caller supplies live buffers, lengths are checked to fit
        // isize, and the ranges have been checked for overlap.
        let input = unsafe { std::slice::from_raw_parts(src, src_len) };
        let output = unsafe { std::slice::from_raw_parts_mut(dst, dst_len) };
        let Ok(input) =
            ImageView::from_bytes(width, height, format, width * format.channels(), input)
        else {
            return 1;
        };
        let Ok(output) = ImageViewMut::from_bytes(width, height, PixelFormat::Gray8, width, output)
        else {
            return 1;
        };
        let result = match op {
            1 => grayscale_into(input, output),
            _ => box_blur_3x3_into(input, output),
        };
        if result.is_ok() { 0 } else { 2 }
    })
    .unwrap_or(2)
}

#[test]
fn respects_adjacent_ranges_and_rejects_overlaps() {
    let mut bytes = [255u8, 0, 0, 42, 99];
    let base = bytes.as_mut_ptr();
    // SAFETY: One live initialized array, exclusive access throughout.
    // The bridge rejects overlapping ranges before constructing references.
    unsafe {
        assert_eq!(plimzi_filter_u8(1, base, 3, 1, 1, base.add(3), 1), 0);
        assert_eq!(plimzi_filter_u8(1, base, 3, 1, 1, base.add(2), 1), 1);
        assert_eq!(plimzi_filter_u8(1, base.add(1), 3, 1, 1, base, 1), 0);
        assert_eq!(plimzi_filter_u8(2, base.add(1), 3, 3, 1, base, 3), 1);
    }
    assert_eq!(bytes, [9, 0, 0, 76, 99]);
}
