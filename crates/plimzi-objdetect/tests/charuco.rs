use plimzi_core::{ImageError, ImageView, PixelFormat};
use plimzi_geometry::project;
use plimzi_objdetect::{
    charuco::interpolate,
    markers::{Marker, detect},
};

#[test]
fn recovers_all_intersections_from_a_padded_rotated_board() {
    let codes = [0x8e61u16, 0x51ba, 0x991e, 0x8125, 0x5432, 0x39ae];
    let (width, height, stride) = (120, 160, 127);
    let mut bytes = vec![255; height * stride];
    for y in 0..120 {
        for x in 0..160 {
            let (i, j) = (x / 40, y / 40);
            let (u, v) = (x % 40 / 4, y % 40 / 4);
            let dark = if (i + j) % 2 == 0 {
                true
            } else if (2..8).contains(&u) && (2..8).contains(&v) {
                let code = codes[(4 * j + i) / 2];
                !(3..7).contains(&u)
                    || !(3..7).contains(&v)
                    || code & (1 << (15 - ((v - 3) * 4 + u - 3))) == 0
            } else {
                false
            };
            if dark {
                bytes[x * stride + width - 1 - y] = 0;
            }
        }
    }
    let image = ImageView::from_bytes(width, height, PixelFormat::Gray8, stride, &bytes).unwrap();
    let markers = detect(image, &codes, 127, 0).unwrap();
    assert_eq!(markers.len(), 6);
    let corners = interpolate(&markers, [4, 3], 0.6, 1e-6).unwrap();
    assert_eq!(corners.len(), 6);
    for (id, corner) in corners.iter().enumerate() {
        let (x, y) = (id % 3 + 1, id / 3 + 1);
        assert_eq!((corner.id, corner.grid), (id, [x, y]));
        assert!((corner.pixel[0] - (119.5 - 40. * y as f64)).abs() < 1e-6);
        assert!((corner.pixel[1] - (40. * x as f64 - 0.5)).abs() < 1e-6);
    }
}

fn perspective([x, y]: [f64; 2]) -> [f64; 2] {
    project([[40., 1., 11.], [4., 35., 20.], [0.1, 0.07, 1.]], [x, y]).unwrap()
}

fn marker(id: usize, x: f64, y: f64) -> Marker {
    Marker {
        id,
        corners: [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]
            .map(|[u, v]| perspective([x + u, y + v])),
        errors: 0,
    }
}

#[test]
fn preserves_corner_ids_under_occlusion_and_rejects_disagreement() {
    let mut visible = [marker(3, 1., 2.), marker(1, 0., 1.), marker(2, 2., 1.)];
    let corners = interpolate(&visible, [3, 3], 0.5, 1e-6).unwrap();
    assert_eq!(corners.len(), 2);
    for (i, c) in corners.iter().enumerate() {
        assert_eq!(c.id, i + 2);
        let [u, v] = perspective([i as f64 + 1., 2.]);
        assert!((u - c.pixel[0]).hypot(v - c.pixel[1]) < 1e-6);
    }
    for p in &mut visible[0].corners {
        p[0] += 3.;
    }
    assert!(interpolate(&visible, [3, 3], 0.5, 2.).unwrap().is_empty());
    assert_eq!(interpolate(&visible, [3, 3], 0.5, 4.).unwrap().len(), 2);
}

#[test]
fn rejects_invalid_boards_and_marker_geometry() {
    let m = marker(0, 1., 0.);
    let invalid = Err(ImageError::InvalidParameter);
    for (size, ratio, gap) in [
        ([1, 3], 0.5, 1.),
        ([usize::MAX, 2], 0.5, 1.),
        ([3, 3], 1., 1.),
        ([3, 3], 0., 1.),
        ([3, 3], 0.5, f64::NAN),
    ] {
        assert_eq!(interpolate(&[], size, ratio, gap), invalid);
    }
    assert_eq!(
        interpolate(&[m.clone(), m.clone()], [3, 3], 0.5, 1.),
        invalid
    );
    let mut reversed = m.clone();
    reversed.corners.reverse();
    let collapsed = Marker {
        corners: [[0., 0.]; 4],
        ..m
    };
    for bad in [reversed, collapsed, marker(4, 0., 0.)] {
        assert_eq!(interpolate(&[bad], [3, 3], 0.5, 1.), invalid);
    }
}

#[test]
fn rejects_a_horizon_between_marker_and_square_edges() {
    let mut m = marker(0, 1., 0.);
    m.corners = [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]
        .map(|p| project([[1., 0., 0.], [0., 1., 0.], [-1.1, 0., 1.]], p).unwrap());
    assert_eq!(
        interpolate(&[m], [2, 2], 0.5, 1.),
        Err(ImageError::InvalidParameter)
    );
}

#[test]
fn numbers_odd_and_even_rectangles_in_board_order() {
    for cols in 2..=7 {
        for rows in 2..=7 {
            let mut markers = Vec::new();
            for y in 0..rows {
                for x in 0..cols {
                    if (x + y) % 2 == 1 {
                        markers.push(marker(markers.len(), x as f64, y as f64));
                    }
                }
            }
            let corners = interpolate(&markers, [cols, rows], 0.5, 1e-6).unwrap();
            assert_eq!(corners.len(), (cols - 1) * (rows - 1));
            for (id, c) in corners.iter().enumerate() {
                assert_eq!(c.id, id);
                assert_eq!(c.grid, [id % (cols - 1) + 1, id / (cols - 1) + 1]);
            }
        }
    }
}
