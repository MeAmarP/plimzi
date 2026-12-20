# 2. Crop a padded image

**Goal** — change just the second column in a borrowed image. This uses the default features.

A camera can place the starts of consecutive rows farther apart than the number of bytes in each row. That distance in bytes is the **stride**. Here the pixels occupy three bytes per row and the stride is five. The dashes are padding.

```text
offset   0   1   2   3   4
row 0   10  20  30   -   -
row 1   40  50  60
```

The last row needs no trailing padding. For this view the minimum length is `(height - 1) * stride + width * channels = 8`.

```rust
use plimzi::core::{ImageViewMut, PixelFormat};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut bytes = [10, 20, 30, 99, 99, 40, 50, 60];
    {
        let mut frame = ImageViewMut::from_bytes(
            3, 2, PixelFormat::Gray8, 5, &mut bytes,
        )?;
        let mut column = frame.crop(1, 0, 1, 2)?;
        assert_eq!(column.view().stride(), 5);
        for y in 0..2 {
            column.row_mut(y).unwrap()[0] = 200;
        }
    }
    println!("{bytes:?}");
    assert_eq!(bytes, [10, 200, 30, 99, 99, 40, 200, 60]);
    Ok(())
}
```

**Check your result.** Offsets 1 and 6 change in the original array. A crop borrows the same storage. The inner braces make it clear when exclusive access ends. Row access returns an option and both row numbers used here are in bounds.

**Try it.** Move the crop to `(2, 0, 1, 2)` and update the expected pixels. Then try a width of two from that position. The crop should return an out-of-bounds error before modifying any pixels.
