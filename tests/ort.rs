#![cfg(all(feature = "ort", not(target_arch = "wasm32")))]
use plimzi::{
    core::{ImageView, PixelFormat},
    objdetect::yolo::Export,
    onnx::Yolo,
};

#[test]
#[ignore = "requires ORT_DYLIB_PATH"]
fn detects_bright_frames_in_process() {
    let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/brightness.onnx");
    let mut net = Yolo::open(model, Export::Channels { classes: 1 }, [2, 2]).unwrap();
    for (pixels, count) in [([255; 4], 1), ([0; 4], 0)] {
        let image = ImageView::from_bytes(2, 2, PixelFormat::Gray8, 2, &pixels).unwrap();
        let objects = net.detect(image, 0.5, 0.45).unwrap();
        assert_eq!(objects.len(), count);
        if let Some(b) = objects.first() {
            assert_eq!(b.class, 1);
            assert_eq!(b.bounds, [0., 0., 2., 2.]);
        }
    }
}
