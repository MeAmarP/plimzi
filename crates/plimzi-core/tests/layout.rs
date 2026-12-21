use plimzi_core::{ImageError, ImageView, ImageViewMut, PixelFormat, storage};

#[test]
fn cropped_records_round_trip_active_pixels_and_preserve_padding() {
    for format in [PixelFormat::Gray8, PixelFormat::Rgb8, PixelFormat::Rgba8] {
        for w in 1..=19 {
            for h in 1..=9 {
                for padding in [0, 1, 4, 31] {
                    let channels = format.channels();
                    let stride = w * channels + padding;
                    let len = stride * h - padding;
                    let source: Vec<_> = (0..len).map(|k| (k * 47 + k / 5) as u8).collect();
                    let view = ImageView::from_bytes(w, h, format, stride, &source).unwrap();
                    assert!(matches!(
                        ImageView::from_bytes(w, h, format, stride, &source[..len - 1]),
                        Err(ImageError::InvalidBufferLength)
                    ));
                    let (x, y) = (w / 3, h / 2);
                    let part = view.crop(x, y, w - x, h - y).unwrap();
                    let size = (w - x) * (h - y) * channels;
                    let packed = storage::encode_image(part).unwrap();
                    assert!(storage::decode_image(&packed, size - 1).is_err());
                    let decoded = storage::decode_image(&packed, size).unwrap();
                    let mut dest = vec![0xa5; stride * h];
                    ImageViewMut::from_bytes(w, h, format, stride, &mut dest)
                        .unwrap()
                        .crop(x, y, w - x, h - y)
                        .unwrap()
                        .copy_from(decoded.view())
                        .unwrap();
                    for (i, &byte) in dest.iter().enumerate() {
                        let active =
                            i / stride >= y && (x * channels..w * channels).contains(&(i % stride));
                        assert_eq!(byte, if active { source[i] } else { 0xa5 });
                    }
                }
            }
        }
    }
}
