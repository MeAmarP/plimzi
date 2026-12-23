//! Controlled camera translations of a pinned photograph.
use plimzi::{
    imgcodecs::{DecodeLimits, decode},
    imgproc::grayscale,
    photo::stitching,
    video::tracker::{Method, Tracker},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os().nth(1).ok_or("expected fruits.jpg")?;
    let image = decode(
        &std::fs::read(path)?,
        DecodeLimits {
            input_bytes: 1 << 20,
            raster_bytes: 2 << 20,
        },
    )?;
    let view = image.view();
    let w = view.width() - 96;
    let a = view.crop(0, 0, w, view.height())?;
    let b = view.crop(96, 0, w, view.height())?;
    assert_eq!(stitching::stitch(a, b)?.ok_or("no registration")?, image);
    let gray = grayscale(view)?;
    let patch = plimzi::imgproc::remap_bilinear(gray.view(), 192, 128, |x, y| {
        (x as f64 + 86.25, y as f64 + 56.625)
    })?;
    let [x, y] = stitching::refine_translation(gray.view(), patch.view(), [86., 57.])?
        .ok_or("subpixel registration failed")?;
    let error = (x - 86.25).hypot(y - 56.625);
    println!("Subpixel alignment error {error:.6} pixels");
    assert!(error < 0.01);
    let frame = |x| gray.view().crop(x, 12, 400, 300);
    for method in [Method::Kcf, Method::Csrt] {
        let mut tracker = Tracker::new(frame(0)?, [160, 110], 32, method)?;
        let mut worst = 1.0_f64;
        for dx in [1, 3, 4, 6, 4, 2, 0] {
            let [x, y] = tracker.update(frame(dx)?)?.ok_or("lost target")?;
            let area = 32usize.saturating_sub(x.abs_diff(160 - dx))
                * 32usize.saturating_sub(y.abs_diff(110));
            let iou = area as f64 / (2 * 32 * 32 - area) as f64;
            worst = worst.min(iou);
        }
        println!("{method:?} minimum IoU {worst:.4}");
        assert!(worst >= 0.80);
    }
    Ok(())
}
