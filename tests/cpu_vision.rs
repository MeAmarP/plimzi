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
