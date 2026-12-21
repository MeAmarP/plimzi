# 15. Refine a three-camera reconstruction

**Goal** — improve initial 3D coordinates and a third camera pose using measurements from all three views. Run `cargo add plimzi --path ../plimzi --features geometry` in the lab.

The first two cameras have known poses. Keeping these anchors fixed gives the reconstruction a scale and a coordinate frame. Every camera must see every landmark in the same order. The measurements here are ideal. We deliberately perturb the starting depths and third camera position.

```rust
use plimzi::geometry::{BundleView, Camera, Pose, bundle_adjust};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let camera = Camera { fx: 500., fy: 520., cx: 320., cy: 240. };
    let poses = [0., -0.8, -0.4].map(|x| Pose {
        rotation: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        translation: [x, 0., 0.],
    });
    let points = [
        [-1., 1., 4.], [1., 1., 5.], [0., -1., 4.],
        [1., -1., 6.], [-1., -1., 5.], [0., 0., 6.],
    ];
    let pixels = poses.map(|pose| {
        points.map(|p| camera.project(pose.transform(p)).expect("positive depth"))
    });
    let mut views: Vec<_> = poses.into_iter().zip(&pixels)
        .map(|(pose, pixels)| BundleView { camera, pose, pixels }).collect();
    views[2].pose.translation[1] += 0.1;
    let initial = points.map(|[x, y, z]| [x, y, z + 0.2]);
    let fit = bundle_adjust(&views, &initial, 50).ok_or("invalid tracks or initialization")?;
    println!("RMS {:.4} to {:.4} pixels", fit.initial_rms, fit.rms_pixels);
    assert!(fit.rms_pixels < 0.01);
    assert_eq!(fit.poses[1].translation, poses[1].translation);
    assert!((fit.landmarks[0][2] - 4.).abs() < 0.01);
    Ok(())
}
```

**Check your result.** The final root mean square pixel error falls below 0.01 on these noise-free measurements. Check the estimated depth as well. A small pixel error alone cannot prove that the supplied baseline was correct.

**Try it.** Reduce the iteration budget to one and print the residuals before the assertions. The solver alternates landmark updates and pose updates. With real data, reject mismatches before refinement and report error on held-out points.
