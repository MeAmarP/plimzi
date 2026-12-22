# 22. Recover ChArUco corners on a partly visible board

Run `cargo add plimzi --path ../plimzi --features objdetect` in the lab.
A ChArUco board combines a chessboard with numbered markers. Each
intersection touches two white squares. From the corners of each marker
we can predict the position of that intersection. If the two predictions
agree within a pixel tolerance, we keep their midpoint.

Use three squares across and three down. The upper-left square is black.
The numbers below are marker IDs. Each marker occupies half its square's
side length and has the same orientation as the board.

```text
black   0   black
  1   black   2
black   3   black
```

Assume a front view with 40 pixels per square. Marker 0 is hidden.
Enter the other three detections with their corners in clockwise order
starting at each marker's own upper left.

```rust
use plimzi::objdetect::{charuco::interpolate, markers::Marker};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let marker = |id, x: f64, y: f64| Marker {
        id,
        corners: [[x, y], [x + 20., y], [x + 20., y + 20.], [x, y + 20.]],
        errors: 0,
    };
    let visible = [
        marker(1, 10., 50.),
        marker(2, 90., 50.),
        marker(3, 50., 90.),
    ];
    let corners = interpolate(&visible, [3, 3], 0.5, 1.)?;
    assert_eq!(corners.len(), 2);
    for (i, c) in corners.iter().enumerate() {
        assert_eq!(c.id, i + 2);
        assert_eq!(c.grid, [i + 1, 2]);
        assert!((c.pixel[0] - 40. * (i + 1) as f64).abs() < 1e-6);
        assert!((c.pixel[1] - 80.).abs() < 1e-6);
    }
    Ok(())
}
```

The four interior corners are numbered left to right, then top to bottom.
Only the lower two have both neighbors. Use IDs 2 and 3 to match corners
between views. Array positions change when visibility changes.

Try adding `marker(0, 50., 10.)` and printing the result before the
assertions. Expect all four corners. Then shift marker 3 three pixels
to the right. The lower two predictions should fail the one-pixel check.

For a local image, see the [rotated Gray8 board test](../../crates/plimzi-objdetect/tests/charuco.rs).
It passes `markers::detect` a custom dictionary in board order. The
detector expects separated, roughly axis-aligned marker squares. For
oblique views you can supply decoded quadrilaterals directly. Interpolation
does not refine the estimates from image gradients. Before using a board
for [calibration](14-calibration.md), multiply each grid coordinate by
the physical square length and collect enough corners at several tilts.
