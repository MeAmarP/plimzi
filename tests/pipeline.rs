use plimzi::{
    core::{ImageError, ImageView, PixelFormat},
    imgcodecs::{DecodeError, decode_netpbm, encode_netpbm},
    imgproc::{box_blur_3x3, grayscale, resize_nearest},
};

#[test]
fn cropped_padded_rows_exclude_padding() {
    let data = [1, 2, 3, 255, 4, 5, 6];
    let view = ImageView::from_bytes(3, 2, PixelFormat::Gray8, 4, &data).unwrap();
    let crop = view.crop(1, 0, 2, 2).unwrap();
    assert_eq!(grayscale(crop).unwrap().as_bytes(), &[2, 3, 5, 6]);
    assert!(matches!(
        view.crop(2, 1, 2, 1),
        Err(ImageError::OutOfBounds)
    ));
}

#[test]
fn refuses_invalid_buffer_layouts() {
    assert!(matches!(
        ImageView::from_bytes(2, 2, PixelFormat::Rgb8, 5, &[0; 12]),
        Err(ImageError::InvalidStride)
    ));
    assert!(matches!(
        ImageView::from_bytes(1, 2, PixelFormat::Gray8, usize::MAX, &[]),
        Err(ImageError::LayoutOverflow)
    ));
}

#[test]
fn image_pipeline_preserves_expected_luma_and_dimensions() {
    let input = decode_netpbm(b"P6\n# red and green\n2 1\n255\n\xff\0\0\0\xff\0", 6).unwrap();
    let gray = grayscale(input.view()).unwrap();
    assert_eq!(gray.as_bytes(), &[76, 150]);
    let blur = box_blur_3x3(gray.view()).unwrap();
    assert_eq!(blur.as_bytes(), &[101, 125]);
    let resized = resize_nearest(blur.view(), 1, 1).unwrap();
    let mut encoded = Vec::new();
    encode_netpbm(resized.view(), &mut encoded).unwrap();
    assert_eq!(encoded, b"P5\n1 1\n255\ne");
    assert_eq!(decode_netpbm(&encoded, 1).unwrap(), resized);
}

#[test]
fn preserves_leading_whitespace_and_hash_pixels() {
    let image = decode_netpbm(b"P5\n2 1\n255\n\n#", 2).unwrap();
    assert_eq!(image.as_bytes(), b"\n#");
}

#[test]
fn rejects_truncated_and_oversized_rasters() {
    assert!(matches!(
        decode_netpbm(b"P6\n1 1\n255\n\x00\x01", 3),
        Err(DecodeError::InvalidRasterSize)
    ));
    assert!(matches!(
        decode_netpbm(b"P5\n1 1\n255\n\xff", 0),
        Err(DecodeError::LimitExceeded)
    ));
}
