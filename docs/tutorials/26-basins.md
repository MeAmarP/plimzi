# 26. Separate touching regions and measure a shape

**Goal** — turn two known locations into separate labels using a watershed. Use the default features.

Imagine a height map where darker pixels fill first. Place a marker at the bottom of each basin. The bright center column delays the point at which the two growing regions meet.

```rust
use plimzi::core::{Image, PixelFormat::Gray8};
use plimzi::imgproc::{Connectivity, regions::watershed, shape::moments};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let hills = Image::from_vec(5, 3, Gray8, [0, 10, 220, 10, 0].repeat(3))?;
    let mut markers = [0_u32; 15];
    markers[5] = 1;
    markers[9] = 2;
    let labels = watershed(hills.view(), &markers, Connectivity::Four)?;
    for row in labels.chunks_exact(5) {
        println!("{row:?}");
        assert_eq!(&row[..2], &[1, 1]);
        assert_eq!(&row[3..], &[2, 2]);
    }
    let right = labels.iter().map(|&v| if v == 2 { 255 } else { 0 }).collect();
    let mask = Image::from_vec(5, 3, Gray8, right)?;
    let region = moments(mask.view())?.ok_or("empty mask")?;
    assert_eq!(region.area, 6);
    assert_eq!(region.centroid, [3.5, 1.]);
    Ok(())
}
```

**Check your result.** Each row reads `[1, 1, 1, 2, 2]`. The first marker wins equal-height ties here. The center column gets a label. Filtering for label 2 leaves a rectangle two pixels wide and three high.

**Try it.** Swap the two marker IDs while keeping their positions. Which marker reaches the center column first? For touching white blobs on black, start with `regions::distance_transform`, then convert larger finite distances to lower elevations so the centers form basins.

**Use a photograph.** From the checkout, run `cargo run --features formats --example segment -- docs/images/coffee.jpg mask.pgm` with a fresh output path. This example instead uses a median filter, local contrast equalization, an Otsu threshold and two-phase Chan–Vese refinement. Open the PGM to inspect the bright regions. For the bundled coffee photo, expect 131872 foreground pixels. The reported centroid covers all white pixels combined. Reduce the perimeter penalty in `examples/segment.rs` to see how small details affect it.
