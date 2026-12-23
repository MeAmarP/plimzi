//! Detect low-resolution QR codes in a caller-supplied crop.
use crate::{QrCode, qr_codes};
use plimzi_core::ImageView;
use plimzi_dnn::{ModelError, Network};

/// Run a tiled Gray8 enlargement network before QR detection. Supply
/// the network's square input tile side and integer enlargement factor.
/// Caps the enlarged image at 8 megapixels and 16384 per axis. Returned
/// corners are rounded down to pixels in the original crop. Extraction
/// and payload errors are reported per candidate as in [qr_codes].
pub fn small_qr_codes(
    input: ImageView<'_>,
    model: &Network,
    tile: usize,
    scale: usize,
) -> Result<Vec<Result<QrCode, quircs::ExtractError>>, ModelError> {
    if input
        .width()
        .max(input.height())
        .checked_mul(scale)
        .is_none_or(|n| n > 16384)
    {
        return Err(ModelError::LimitExceeded);
    }
    let large = model.upscale(input, tile, scale, 8_388_608)?;
    let mut candidates = qr_codes(large.view()).map_err(|_| ModelError::LimitExceeded)?;
    for code in candidates.iter_mut().flatten() {
        for (x, y) in &mut code.corners {
            *x = x.div_euclid(scale as i32);
            *y = y.div_euclid(scale as i32);
        }
    }
    Ok(candidates)
}

#[cfg(test)]
mod tests {
    use super::*;
    use plimzi_core::PixelFormat;

    #[test]
    fn recovers_one_pixel_modules_with_an_onnx_replication_filter() {
        // Generated with ONNX helper.make_model, checked with checker.check_model.
        // Opset 13, MatMul of a single normalized intensity with sixteen ones.
        let model = Network::from_onnx(&[
            8, 7, 58, 142, 1, 10, 17, 10, 1, 120, 10, 1, 119, 18, 1, 121, 34, 6, 77, 97, 116, 77,
            117, 108, 18, 2, 113, 114, 42, 75, 8, 1, 8, 16, 16, 1, 34, 64, 0, 0, 128, 63, 0, 0,
            128, 63, 0, 0, 128, 63, 0, 0, 128, 63, 0, 0, 128, 63, 0, 0, 128, 63, 0, 0, 128, 63, 0,
            0, 128, 63, 0, 0, 128, 63, 0, 0, 128, 63, 0, 0, 128, 63, 0, 0, 128, 63, 0, 0, 128, 63,
            0, 0, 128, 63, 0, 0, 128, 63, 0, 0, 128, 63, 66, 1, 119, 90, 19, 10, 1, 120, 18, 14,
            10, 12, 8, 1, 18, 8, 10, 2, 8, 1, 10, 2, 8, 1, 98, 19, 10, 1, 121, 18, 14, 10, 12, 8,
            1, 18, 8, 10, 2, 8, 1, 10, 2, 8, 16, 66, 4, 10, 0, 16, 13,
        ])
        .unwrap();
        let qr = qrcode::QrCode::new(b"tiny").unwrap();
        let side = qr.width() + 8;
        let mut data = vec![255; side * side];
        for y in 0..qr.width() {
            for x in 0..qr.width() {
                if qr[(x, y)] == qrcode::Color::Dark {
                    data[(y + 4) * side + x + 4] = 0;
                }
            }
        }
        let input = ImageView::from_bytes(side, side, PixelFormat::Gray8, side, &data).unwrap();
        let codes = small_qr_codes(input, &model, 1, 4).unwrap();
        assert_eq!(codes.len(), 1);
        let code = codes[0].as_ref().unwrap();
        assert_eq!(code.payload.as_ref().unwrap(), b"tiny");
        assert_eq!(code.corners[0], (4, 4));
        assert!(small_qr_codes(input, &model, 1, 2).is_err());
        assert!(matches!(
            small_qr_codes(input, &model, 1, usize::MAX),
            Err(ModelError::LimitExceeded)
        ));
    }
}
