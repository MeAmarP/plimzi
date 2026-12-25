//! QR codes, barcodes, square markers, board corners and texture recognition.
#![forbid(unsafe_code)]
use plimzi_core::{Image, ImageError, ImageView, PixelFormat};

#[derive(Debug)]
pub struct QrCode {
    /// Clockwise, starting at the symbol's top left, in view coordinates.
    pub corners: [(i32, i32); 4],
    /// Binary payload. A damaged candidate does not discard other detections.
    pub payload: Result<Vec<u8>, quircs::DecodeError>,
}

/// Detects QR codes using quircs. The input is limited to 8 megapixels
/// to keep intensity sums representable by the detector.
pub fn qr_codes(
    input: ImageView<'_>,
) -> Result<Vec<Result<QrCode, quircs::ExtractError>>, ImageError> {
    if input.format() != PixelFormat::Gray8 {
        return Err(ImageError::UnsupportedFormat);
    }
    let (w, h) = (input.width(), input.height());
    if w * h > 8_388_608 || w.max(h) > 16384 {
        return Err(ImageError::InvalidParameter);
    }
    let mut packed = Image::zeros(w, h, input.format())?;
    packed.view_mut().copy_from(input)?;
    let mut detector = quircs::Quirc::default();
    Ok(detector
        .identify(w, h, packed.as_bytes())
        .map(|candidate| {
            candidate.map(|code| QrCode {
                corners: code.corners.map(|p| (p.x, p.y)),
                payload: code.decode().map(|data| data.payload),
            })
        })
        .collect())
}

/// Decodes a left-to-right EAN-13 scan sampled at the 95 module centers.
/// True is a dark bar. Guard patterns, parity and check digit must all match.
pub fn ean13(bits: &[bool; 95]) -> Option<[u8; 13]> {
    const L: [u8; 10] = [
        0b0001101, 0b0011001, 0b0010011, 0b0111101, 0b0100011, 0b0110001, 0b0101111, 0b0111011,
        0b0110111, 0b0001011,
    ];
    const PARITY: [u8; 10] = [
        0, 0b001011, 0b001101, 0b001110, 0b010011, 0b011001, 0b011100, 0b010101, 0b010110, 0b011010,
    ];
    let read = |start: usize, len: usize| {
        bits[start..start + len]
            .iter()
            .fold(0u8, |v, &b| (v << 1) | u8::from(b))
    };
    if read(0, 3) != 5 || read(45, 5) != 10 || read(92, 3) != 5 {
        return None;
    }
    let mut digits = [0u8; 13];
    let mut parity = 0;
    for i in 0..6 {
        let left = read(3 + 7 * i, 7);
        parity <<= 1;
        digits[i + 1] = if let Some(d) = L.iter().position(|&v| v == left) {
            d as u8
        } else {
            parity |= 1;
            L.iter().position(|&v| v == (!left).reverse_bits() >> 1)? as u8
        };
        let right = read(50 + 7 * i, 7) ^ 127;
        digits[i + 7] = L.iter().position(|&v| v == right)? as u8;
    }
    digits[0] = PARITY.iter().position(|&v| v == parity)? as u8;
    let sum: u16 = digits
        .iter()
        .enumerate()
        .map(|(i, &d)| u16::from(d) * if i % 2 == 0 { 1 } else { 3 })
        .sum();
    (sum % 10 == 0).then_some(digits)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reads_generated_qr_with_padding_at_two_scales() {
        let code = qrcode::QrCode::new(b"Plimzi").unwrap();
        let n = code.width();
        for scale in [4, 7] {
            let side = (n + 8) * scale;
            let stride = side + 5;
            let mut bytes = vec![255; stride * side];
            for y in 0..n * scale {
                for x in 0..n * scale {
                    if code[(x / scale, y / scale)] == qrcode::Color::Dark {
                        bytes[(4 * scale + y) * stride + 4 * scale + x] = 0;
                    }
                }
            }
            let input =
                ImageView::from_bytes(side, side, PixelFormat::Gray8, stride, &bytes).unwrap();
            let codes = qr_codes(input).unwrap();
            assert_eq!(codes.len(), 1);
            assert_eq!(
                codes[0].as_ref().unwrap().payload.as_ref().unwrap(),
                b"Plimzi"
            );
        }
    }
    #[test]
    fn verifies_ean_guards_and_checksum() {
        let pattern = "101 0001101 0100111 0101111 0111101 0001001 0110011 01010 1000010 1000010 1000010 1110100 1000010 1100110 101";
        let mut bits: [bool; 95] = pattern
            .bytes()
            .filter(|&b| b != b' ')
            .map(|b| b == b'1')
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        assert_eq!(ean13(&bits), Some([4, 0, 0, 6, 3, 8, 1, 3, 3, 3, 9, 3, 1]));
        bits[85..92].copy_from_slice(&[true, true, true, false, false, true, false]);
        assert_eq!(ean13(&bits), None);
    }
}

pub mod cascade;
pub mod charuco;
mod detection;
pub use detection::{Detection, decode_boxes, from_labels, suppress};
pub mod markers;
pub mod tracking;

mod lbph;
pub use lbph::Lbph;

#[cfg(feature = "qr-model")]
mod small_qr;
#[cfg(feature = "qr-model")]
pub use small_qr::small_qr_codes;
pub mod rtdetr;
pub mod ssd;
pub mod yolo;
