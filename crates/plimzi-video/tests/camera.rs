#![cfg(all(target_os = "linux", feature = "ffmpeg"))]

/// Opt in by setting PLIMZI_CAMERA to the selected /dev/videoN index.
/// Keep frames in memory and release the capture immediately after the test.
#[test]
#[ignore = "requires a user-selected V4L2 device and FFmpeg"]
fn live_capture() -> Result<(), Box<dyn std::error::Error>> {
    use plimzi_video::{FrameSource, ffmpeg::Source};
    let device = std::env::var_os("PLIMZI_CAMERA")
        .ok_or("set PLIMZI_CAMERA to the selected device index")?;
    let mut camera = Source::v4l2(
        device.to_str().ok_or("expected a device index")?.parse()?,
        16 << 20,
    )?;
    let a = camera.next_frame()?.ok_or("expected first frame")?;
    let b = camera.next_frame()?.ok_or("expected second frame")?;
    assert!(b.timestamp > a.timestamp);
    assert_eq!(a.image.view().width(), b.image.view().width());
    assert_eq!(a.image.view().height(), b.image.view().height());
    Ok(())
}
