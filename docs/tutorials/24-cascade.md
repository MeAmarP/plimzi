# 24. Detect objects in a photograph with a CPU cascade

Start with a trusted OpenCV checkout and a local JPEG or PNG. This
example uses a trained frontal-face detector. It finds candidate regions
without identifying anyone. The Rust implementation needs no OpenCV
libraries. The sample model and photos remain in the external checkout.

## Run the example

From the Plimzi root, set `cv` to the path of a local OpenCV 5.1.0 or
4.14.0 source tree. The example uses the same XML file on both tags.

```sh
cv=/path/to/opencv
model="$cv/modules/java/test/common_test/res/raw/lbpcascade_frontalface.xml"
cargo run --locked --release --features formats,objdetect --example detect_lbp -- \
  "$model" "$cv/samples/data/messi5.jpg"
```

The first row after the CSV header should give a box near
`[229, 95, 262, 129]`. These are the left, top, right and bottom
coordinates in pixels. Subtract left from right to get the width.
The fifth column counts votes. A vote is one neighboring window that
also passed the cascade. It is not a calibrated confidence percentage.

## How the detector works

1. Convert the photo to grayscale. Use area averages to build progressively
   smaller images so the same classifier can search different object sizes.
2. Build an integral image at each scale. Four lookups give the intensity
   sum of any rectangle, regardless of its area.
3. Compare eight surrounding block sums with the center block. This
   eight-bit local binary pattern selects one of two values in each weak
   classifier. If a stage falls below its threshold, skip the window.
4. Combine overlapping positive windows. The example requires eight votes
   and suppresses nearby duplicates. The library returns class 1 for a hit.

## Check the limitations

In [the example](../../examples/detect_lbp.rs), the arguments after the
image are the scale factor, stride and minimum votes. Change the stride
from 1 to 2 and compare the boxes. Larger strides save work and can miss
objects. Lower vote thresholds admit more isolated detections.

The [regression check](../../reference/check_lbp.py) verifies a top box
on each of two photographs and no detections on a fruit image. The sports
photograph produced three candidates, including two extra boxes. These
are small regression fixtures. A labeled test set is needed to measure
precision and recall.

Use BOOST/LBP XML with 256 categories and single-split trees. Haar and
deeper trees are unsupported. The detector limits XML to 2 MiB, frames
to 16 million pixels, work to 100 million weak classifier evaluations,
and positive windows to 4096. Reduce the image or increase stride if the
search exceeds a limit. See [the motion lesson](23-cpu-vision.md) to
associate boxes over time.
