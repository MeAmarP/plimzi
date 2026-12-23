#![no_main]
use libfuzzer_sys::fuzz_target;
use plimzi::{
    core::storage::{decode_image, decode_tensor},
    dnn::Network,
    imgcodecs::{DecodeLimits, decode, decode_animation, decode_netpbm, decode16, metadata},
};

fuzz_target!(|bytes: &[u8]| {
    const LIMITS: DecodeLimits = DecodeLimits {
        input_bytes: 4096,
        raster_bytes: 64 << 10,
    };
    if bytes.len() > LIMITS.input_bytes {
        return;
    }
    let budget = LIMITS.raster_bytes;
    if let Ok(image) = decode_netpbm(bytes, budget) {
        assert!(image.as_bytes().len() <= budget);
    }
    if let Ok(image) = decode(bytes, LIMITS) {
        assert!(image.as_bytes().len() <= budget);
    }
    let _ = decode16(bytes, LIMITS);
    if let Ok(frames) = decode_animation(bytes, LIMITS, 4) {
        assert!(frames.len() <= 4);
        assert!(
            frames
                .iter()
                .map(|f| f.image.as_bytes().len())
                .sum::<usize>()
                <= budget
        );
    }
    let _ = metadata(bytes, LIMITS, 1024);
    let _ = decode_image(bytes, budget);
    let _ = decode_tensor(bytes, budget);
    let _ = Network::from_onnx(bytes);
});
