# 17. Follow a square and stitch two views

Run `cargo add plimzi --path ../plimzi --features video,photo`.
Imagine a camera panning right. As its crop moves right, a stationary
object appears to move left. We will check both coordinate systems using
a repeatable texture. Both views share one allocation.

```rust
use plimzi::{
    core::{Image, PixelFormat},
    photo::stitching,
    video::tracker::{Method, Tracker},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut seed = 71u32;
    let bytes = (0..64*40).map(|_| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    }).collect();
    let scene = Image::from_vec(64, 40, PixelFormat::Gray8, bytes)?;
    let a = scene.view().crop(0, 0, 52, 40)?;
    let next = scene.view().crop(2, 0, 52, 40)?;
    for method in [Method::Kcf, Method::Csrt] {
        let mut tracker = Tracker::new(a, [20, 12], 16, method)?;
        let position = tracker.update(next)?.ok_or("target lost")?;
        println!("{method:?} at {position:?}");
        assert_eq!(position, [18, 12]);
    }

    let b = scene.view().crop(12, 0, 52, 40)?;
    assert_eq!(stitching::translation(a, b)?, Some((12, 0)));
    let panorama = stitching::stitch(a, b)?.ok_or("no agreed shift")?;
    assert_eq!(panorama, scene);
    Ok(())
}
```

The tracker predicts a target's top-left pixel. The stitcher finds the
second image's origin in the first image, then cuts a seam through their
overlap. Both trackers assume a fixed square size. For a flat or weak
observation `update` can return `None` and keep the last model.

Try swapping the views in `translation`. Expect a shift of −12 pixels.
Then replace the scene with a uniform image. Consider why it supplies
neither a distinctive target nor enough feature matches.
