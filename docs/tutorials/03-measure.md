# 3. Count bright objects

**Goal** — turn brightness into a binary mask and measure two groups. This uses the default features.

A **mask** records which pixels belong to a selection. Here pixels strictly brighter than a cutoff become 255. All remaining pixels become zero. Otsu's method chooses a cutoff from the distribution of intensities.

```rust
use plimzi::core::{Image, PixelFormat};
use plimzi::imgproc::{Connectivity, connected_components, otsu_threshold, threshold};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let image = Image::from_vec(4, 3, PixelFormat::Gray8, vec![
        200, 200,  10,  10,
         10,  10, 200,  10,
         10,  10, 200, 200,
    ])?;
    let cutoff = otsu_threshold(image.view())?;
    let mask = threshold(image.view(), cutoff)?;
    let four = connected_components(mask.view(), Connectivity::Four)?;
    let eight = connected_components(mask.view(), Connectivity::Eight)?;
    println!("cutoff {cutoff}, regions {} and {}", four.regions.len(), eight.regions.len());
    assert_eq!(cutoff, 10);
    assert_eq!(four.regions.len(), 2);
    assert_eq!(four.regions[0].centroid, (0.5, 0.0));
    assert_eq!(eight.regions.len(), 1);
    assert_eq!(eight.regions[0].area, 5);
    Ok(())
}
```

**Check your result.** The two groups touch at a corner. Four-connectivity permits steps up, down, left and right. Eight-connectivity also permits diagonal steps and merges the groups. Pixel centers use zero-based coordinates, so the first centroid lies halfway between columns 0 and 1.

**Try it.** Replace the 10 in row 1, column 1 with 200. Predict the effect on both region counts, then update the assertions. To measure a real photo, run `cargo run --features formats --example measure -- docs/images/coffee.jpg` in the Plimzi checkout. Expect a cutoff of 105 and 118 regions. These are connected patches of bright pixels, so a single cup can contain many regions. The example also removes small foreground features with erosion followed by dilation.
