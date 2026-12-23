# 10. Verify a camera overlay

**Goal** — use a synthetic camera to decide which of two landmarks is hidden by a triangle. Check the entire image with a difference map.

Run `cargo add plimzi --path ../plimzi --features geometry,ptcloud,contrib` in the lab. Revisit lesson 8 if you need a refresher on world-to-camera coordinates. Here the two frames coincide, so the pose leaves all points unchanged.

The camera has focal lengths of four pixels and its central pixel is (4, 4). The triangle is two meters away. Its projected corners are (2, 2), (6, 2) and (4, 6). The center row is three pixels wide inside the triangle. Both landmarks fall on this row.

```rust
use plimzi::contrib::inspect::compare;
use plimzi::core::{Image, PixelFormat};
use plimzi::geometry::{Camera, Pose};
use plimzi::ptcloud::Scene;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let camera = Camera { fx: 4., fy: 4., cx: 4., cy: 4. };
    let pose = Pose {
        rotation: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        translation: [0.; 3],
    };
    let background = Image::zeros(9, 9, PixelFormat::Rgb8)?;
    let mut scene = Scene::new(camera, background.view())?;
    scene.triangle(pose, [[-1., -1., 2.], [1., -1., 2.], [0., 1., 2.]], [0, 0, 100]);
    let mut before = background.clone();
    before.view_mut().copy_from(scene.image())?;

    scene.points(pose, &[
        ([0., 0., 3.], [255, 0, 0]),
        ([0.25, 0., 1.], [0, 200, 0]),
    ]);
    let report = compare(before.view(), scene.image(), 0)?;
    println!("{} changed, peak {:?}", report.changed, report.peak);
    assert_eq!(report.changed, 1);
    assert_eq!(report.peak, Some((5, 4, 200)));
    assert_eq!(scene.depth()[4 * 9 + 4], 2.);
    assert_eq!(scene.depth()[4 * 9 + 5], 1.);
    Ok(())
}
```

**Check your result.** The red point projects to the center. The depth buffer already contains 2 there, so the red point at 3 is hidden. The nearer green point replaces a blue pixel at (5, 4). Its largest channel change is 200. The comparison uses the maximum absolute change across channels, so blue's change of 100 does not add to that peak.

**Try it.** Move the red point to a depth of 0.5. Expect two changed pixels and a new peak of 255 at (4, 4). Then raise the comparison tolerance to 200. The green point remains visible, but only the red point exceeds the tolerance. To inspect the per-pixel errors, save `report.difference` as a PGM with the encoder from lesson 1.
