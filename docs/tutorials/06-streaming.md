# 6. Process a frame stream

**Goal** — compile a branched graph once, run it on two timestamped frames and verify that an output buffer survives across calls.

Run `cargo add plimzi --path ../plimzi --features video,gapi` in the lab. Node zero denotes the source. Each pair gives the index of an earlier image and the operation to run on it. Node 1 converts the frame to grayscale. Nodes 2 and 3 both read node 1, so the mask uses the original luma even though the graph also computes a blur.

```rust
use plimzi::core::{PixelFormat, ImageError};
use plimzi::gapi::{Graph, Op, Shape};
use plimzi::video::{FrameSource, NetpbmSequence};
use std::time::Duration;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let frames = [
        (Duration::ZERO, b"P6 2 1 255 \xff\0\0\0\xff\0"),
        (Duration::from_millis(40), b"P6 2 1 255 \0\xff\0\xff\0\0"),
    ];
    let mut source = NetpbmSequence::new(frames.into_iter(), 6);
    let shape = Shape { width: 2, height: 1, format: PixelFormat::Rgb8 };
    let mut graph = Graph::compile(shape, &[
        (0, Op::Gray), (1, Op::Blur), (1, Op::Threshold(100)),
    ])?;
    let mut address = None;
    let mut count = 0;
    while let Some(frame) = source.next_frame()? {
        let outputs = graph.run(frame.image.view())?;
        let mask = outputs.get(3).ok_or(ImageError::OutOfBounds)?;
        let row = mask.row(0).ok_or(ImageError::OutOfBounds)?;
        println!("{} ms {row:?}", frame.timestamp.as_millis());
        assert_eq!(row, [[0, 255], [255, 0]][count]);
        if let Some(first) = address {
            assert_eq!(first, row.as_ptr());
        }
        address = Some(row.as_ptr());
        count += 1;
    }
    assert_eq!(count, 2);
    Ok(())
}
```

**Check your result.** At 0 ms the right pixel is selected. At 40 ms the left pixel is selected. The pointer comparison checks reuse of this output buffer. It tells you nothing about allocations made by frame decoding.

The graph owns the node buffers. Consume each output before calling `run` again. If an output must outlive the next frame, copy its active rows into an owned image. A change to width, height or format requires a new graph.

**Try it.** Make node 3 depend on node 2. The blurred intensities are 101 and 125, so both exceed 100. Predict and then verify the new masks. Use `cargo bench --bench pipeline --features gapi` in the Plimzi checkout to time a larger graph after warmup.

## Optional exercise with a compressed stream

From the Plimzi checkout, try the same frame source interface with a trusted FFmpeg installation on your PATH. Generate a one-second elementary H.264 stream in a fresh file. This exercise requires FFmpeg with libx264.

```sh
ffmpeg -n -loglevel error -f lavfi -i testsrc2=s=192x128:r=5 -frames:v 5 -c:v libx264 lesson.h264
cargo run --features ffmpeg --example h264 -- lesson.h264
```

Expect five mean luma values with timestamps spaced 200 ms apart. Add `--nvdec` after the filename to try NVIDIA hardware decoding with FFmpeg's h264_cuvid decoder and a compatible driver. The adapter reconstructs time from the frame rate. Use constant-rate input when comparing timestamps. It reads only luma and limits each returned frame to 4096 × 2160 bytes in this example. FFmpeg's own memory use is separate.

For hardware encoding, create a `video::ffmpeg::Nvenc` sink with a fresh file, even dimensions and a positive frame rate. Send Gray8 frames in order and call `finish()` to flush delayed frames and check the exit status. With both NVIDIA codecs installed, run `cargo test -p plimzi-video --features ffmpeg --lib hardware_round_trip -- --ignored` to exercise the round trip on synthetic frames.
