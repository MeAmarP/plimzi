//! Facade-level checks across independently enabled domain crates.
#[cfg(all(feature = "features", feature = "geometry", feature = "photo"))]
#[test]
fn matches_registers_and_stitches_two_crops() {
    use plimzi::{
        core::{Image, PixelFormat},
        features::{Detector, brief, nearest},
        geometry::{project, robust_homography},
        photo::stitching::blend,
    };
    let mut seed = 55u32;
    let data = (0..80 * 64)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        })
        .collect();
    let scene = Image::from_vec(80, 64, PixelFormat::Gray8, data).unwrap();
    let left = scene.view().crop(0, 0, 64, 64).unwrap();
    let right = scene.view().crop(16, 0, 64, 64).unwrap();
    let describe = |view| {
        Detector::ShiTomasi
            .detect(view, 0.08, 100)
            .unwrap()
            .into_iter()
            .filter_map(|p| Some(([p.x as f64, p.y as f64], brief(view, p.x, p.y).ok()?)))
            .unzip::<_, _, Vec<_>, Vec<_>>()
    };
    let (positions, train) = describe(left);
    let (queries, keys) = describe(right);
    let matches: Vec<_> = queries
        .into_iter()
        .zip(keys)
        .filter_map(|(p, key)| {
            let (i, d) = nearest(&key, &train)?;
            (d < 40).then_some((p, positions[i]))
        })
        .collect();
    let (h, inliers) = robust_homography(&matches, 0.01, 128).unwrap();
    assert!(inliers.len() >= 12);
    let [dx, dy] = project(h, [0., 0.]).unwrap();
    assert!((dx - 16.).hypot(dy) < 1e-8);
    assert_eq!(
        blend(left, right, (dx.round() as isize, dy.round() as isize)).unwrap(),
        scene
    );
}

#[cfg(all(feature = "formats", feature = "gapi", feature = "video"))]
#[test]
fn segments_timestamped_frames_and_saves_png_masks() {
    use plimzi::{
        core::{ImageView, PixelFormat},
        gapi::{Graph, Op},
        imgcodecs::{DecodeLimits, Format, decode, encode},
        imgproc::{Connectivity, connected_components},
        video::{FrameSource, NetpbmSequence},
    };
    use std::time::Duration;
    let mut source = NetpbmSequence::new(
        [
            (Duration::ZERO, b"P6 2 1 255 \xff\0\0\0\xff\0"),
            (Duration::from_secs(1), b"P6 2 1 255 \0\xff\0\xff\0\0"),
        ]
        .into_iter(),
        6,
    );
    let input = ImageView::from_bytes(2, 1, PixelFormat::Rgb8, 6, &[0; 6]).unwrap();
    let mut graph =
        Graph::compile(input.into(), &[(0, Op::Gray), (1, Op::Threshold(100))]).unwrap();
    for x in [1, 0] {
        let frame = source.next_frame().unwrap().unwrap();
        let mask = graph.run(frame.image.view()).unwrap().get(2).unwrap();
        let bytes = encode(mask, Format::Png).unwrap();
        let restored = decode(
            &bytes,
            DecodeLimits {
                input_bytes: bytes.len(),
                raster_bytes: 2,
            },
        )
        .unwrap();
        let objects = connected_components(restored.view(), Connectivity::Four).unwrap();
        assert_eq!(objects.regions.len(), 1);
        assert_eq!(objects.regions[0].x, x);
    }
}
