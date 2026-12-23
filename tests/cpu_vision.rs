#![cfg(all(feature = "dnn", feature = "objdetect"))]
use plimzi::{
    dnn::Network,
    imgproc::Connectivity,
    objdetect::{from_labels, tracking::MultiTracker},
};

// One bright and one dark moving rectangle against a fixed reference.
// Their changed pixels, masks and source coordinates are known exactly.
#[test]
fn segments_and_tracks_both_contrast_polarities_after_occlusion() {
    const W: usize = 160;
    const H: usize = 96;
    let bytes = std::fs::read("crates/plimzi-dnn/tests/data/motion.onnx").unwrap();
    let network = Network::from_onnx(&bytes).unwrap();
    let mut tracker = MultiTracker::new(0.25, 1).unwrap();
    let mut input = vec![0.; 2 * W * H];
    input[W * H / 2..W * H].fill(1.);
    for t in 0..5 {
        input.copy_within(..W * H, W * H);
        let mut expected = Vec::new();
        let mut ids = Vec::new();
        for (id, x, y, value) in [(1, 10 + t * 4, 20, 1.), (2, 120 - t * 4, 60, 0.)] {
            if t == 2 && id == 1 {
                continue;
            }
            for row in y..y + 10 {
                let start = W * H + row * W + x;
                input[start..start + 14].fill(value);
            }
            expected.push([x - 1, y - 1, x + 15, y + 11].map(|v| v as f32));
            ids.push(id);
        }
        let mask = network.segment(&input, 0.75).unwrap();
        // The blur expands each side by one pixel, excluding the four corners.
        assert_eq!(
            mask.labels.as_bytes().iter().filter(|&&x| x == 1).count(),
            (16 * 12 - 4) * expected.len()
        );
        let detections =
            from_labels(mask.labels.view(), &mask.scores, Connectivity::Eight, 64).unwrap();
        assert_eq!(
            detections.iter().map(|d| d.bounds).collect::<Vec<_>>(),
            expected
        );
        assert!(detections.iter().all(|d| d.class == 1 && d.score > 0.99));
        assert_eq!(tracker.update(&detections).unwrap(), ids);
    }
}

#[test]
fn tracks_low_bit_motion_from_padded_sensor_rows() {
    use plimzi::imgproc::{contours, gray16::Gray16, shape::fourier_descriptor};
    const W: usize = 160;
    const H: usize = 96;
    const STRIDE: usize = W + 4;
    let net = Network::from_onnx(include_bytes!(
        "../crates/plimzi-dnn/tests/data/motion.onnx"
    ))
    .unwrap();
    let mut tracker = MultiTracker::new(0.25, 1).unwrap();
    let mut input = vec![0.; 2 * W * H];
    let mut raw = vec![u16::MAX; STRIDE * H];
    for row in raw.chunks_exact_mut(STRIDE) {
        row[..W].fill(32768);
    }
    let reference = Gray16::new(&raw, W, H, STRIDE).unwrap();
    assert!(reference.normalize_into(&mut input, 32768, 32769).is_err());
    assert!(
        reference
            .normalize_into(&mut input[..W * H], 32768, 32768)
            .is_err()
    );
    reference
        .normalize_into(&mut input[..W * H], 32768, 32769)
        .unwrap();
    let mut descriptors = Vec::new();
    for left in [10, 14, 18] {
        for row in raw.chunks_exact_mut(STRIDE).skip(20).take(10) {
            row[..W].fill(32768);
            row[left..left + 14].fill(32769);
        }
        let frame = Gray16::new(&raw, W, H, STRIDE).unwrap();
        frame
            .normalize_into(&mut input[W * H..], 32768, 32769)
            .unwrap();
        let mask = net.segment(&input, 0.75).unwrap();
        let boxes = from_labels(mask.labels.view(), &mask.scores, Connectivity::Eight, 64).unwrap();
        assert_eq!(tracker.update(&boxes).unwrap(), [1]);
        assert_eq!(
            boxes[0].bounds,
            [(left - 1) as f32, 19., (left + 15) as f32, 31.]
        );
        let mut truth = frame.threshold(32768).unwrap();
        for label in truth.as_bytes_mut() {
            *label = u8::from(*label != 0);
        }
        let scores =
            plimzi::imgproc::overlap::evaluate(mask.labels.view(), truth.view(), None).unwrap();
        // The motion model's blur expands a 14×10 rectangle to 188 pixels.
        assert_eq!(scores[1].iou(), Some(140. / 188.));
        let paths = contours(mask.labels.view()).unwrap();
        assert_eq!(paths.len(), 1);
        descriptors.push(fourier_descriptor(&paths[0], 64).unwrap());
    }
    assert!(descriptors.windows(2).all(|pair| pair[0] == pair[1]));
}
