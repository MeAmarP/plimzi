# 8. Reconstruct a landmark from two cameras

**Goal** — recover the location of one scene point and check how a bad measurement affects the answer.

Run `cargo add plimzi --path ../plimzi --features geometry` in the lab. You need the cameras' focal lengths and principal points in pixels, plus their positions and orientations. This example uses two ideal cameras facing along positive Z. The right camera is 20 cm to the right. Its world-to-camera translation is therefore **negative** 0.2 meters along X.

```rust
use plimzi::geometry::{Camera, Observation, Pose, reconstruct};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let camera = Camera { fx: 500.0, fy: 500.0, cx: 320.0, cy: 240.0 };
    let observe = |x: f64, u: f64| Observation {
        camera,
        pose: Pose {
            rotation: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            translation: [-x, 0., 0.],
        },
        pixel: [u, 240.0],
    };
    let mut views = [observe(0.0, 320.0), observe(0.2, 295.0)];
    let fit = reconstruct(&views).ok_or("insufficient parallax or invalid camera")?;
    println!("position {:?}, RMS {} px", fit.position, fit.rms_pixels);
    assert!((fit.position[2] - 4.0).abs() < 1e-9);
    assert!(fit.rms_pixels < 1e-8);

    views[1].pixel[1] += 2.0;
    let noisy = reconstruct(&views).ok_or("invalid rays")?;
    assert!(noisy.rms_pixels > 0.9);
    Ok(())
}
```

**Check your result.** The first solution is near `[0, 0, 4]` meters. For this parallel rig, you can independently compute depth as `focal length × baseline / disparity`. The horizontal disparity is 320 − 295 = 25 pixels, so the result is 500 × 0.2 / 25 = 4 meters.

For arbitrary known poses, the solver minimizes squared distances from a point to the observation rays. The reported RMS measures a different quantity, the pixel error after projection. A low RMS alone cannot establish scale. An incorrect baseline can produce a plausible projection with the wrong depth.

**Try it.** Set both horizontal pixel coordinates to 320 and remove the vertical perturbation. The rays are parallel and depth cannot be determined. Then double the baseline while retaining the original pixel observations. Predict which components of the result should change.
