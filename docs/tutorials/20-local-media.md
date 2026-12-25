# 20. Analyze local images and videos

This lab reads a still and a clip from disk. It never requests camera input
or writes pixels. Use trusted files and install FFmpeg and ffprobe on your
PATH. Run from the Plimzi checkout. Use the bundled coffee photo and replace the clip path with your own. For still images alone, see [lesson 4](04-codecs.md).

## First run

```sh
cargo run --locked --release --example local_media --features formats,ffmpeg -- \
  docs/images/coffee.jpg "samples/clip.mp4"
```

The example converts the photo to grayscale and finds an Otsu threshold,
which splits darker and lighter pixels. The number ranges from 0 to 255.
The clip is independent. Its first frame initializes a background model.
Each later frame contributes 5% to the running average. A pixel counts
as foreground if its luma differs from the previous average by more
than 20 levels. The output shows the largest fraction that changed in
any one frame. Camera movement and lighting can change this fraction
even when all objects are still.

## Verify a folder

In Bash, expand the clip names with a wildcard. Python runs the Rust
example and asks ffprobe to decode and count the video frames separately.

```sh
python3 reference/check_media.py docs/images/coffee.jpg samples/*.mp4
```

Each CSV row gives the clip name, image width, image height, threshold,
video width, video height, frame count, last timestamp in nanoseconds
and peak foreground fraction. Compare the count with decoded frames.
Some containers have missing or misleading frame totals in their headers.
Times start at zero and follow the Y4M output rate. Gaps in source
timestamps are discarded. The tool checks the last generated timestamp
to within one millisecond for streams with matching average and nominal rates.

## Experiment

Open [the example](../../examples/local_media.rs). Try a rate of zero
to freeze the first frame, then increase the threshold to 50. Run both
settings on the same clip. Keep the mask outside the loop so
`Background::apply_into` can reuse its storage. A size change requires
a fresh background model. The example limits one luma frame to
4096 × 2160 bytes. FFmpeg manages separate decoding buffers.

To repeat the public comparison, use the pinned OpenCV samples
`fruits.jpg` and `tree.avi`. Expect a still threshold of 82,
68 decoded frames and about 35% peak foreground. The [reference
workflow](../../.github/workflows/reference.yml) verifies both file digests.
