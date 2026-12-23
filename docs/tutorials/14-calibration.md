# 14. Calibrate and rectify a stereo rig

**Goal** — estimate camera parameters from known landmarks, align two cameras with different orientations and recover depth. Run `cargo add plimzi --path ../plimzi --features geometry` in the lab. Use undistorted pixels throughout.

A calibration observation pairs a known 3D location in meters with a measured pixel. This example generates measurements with a known solution. A single flat target cannot constrain this fit, so we sample three depth planes. For a flat target photographed at several angles, use `calibrate_planar` instead.

```rust
use plimzi::geometry::{Camera, Pose, calibrate_world, project, rectify_stereo, solve_pnp};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let camera = Camera { fx: 400., fy: 420., cx: 300., cy: 180. };
    let right = Pose {
        rotation: [[0.8, -0.6, 0.], [0.6, 0.8, 0.], [0., 0., 1.]],
        translation: [-0.4, -0.3, 0.],
    };
    let mut a = Vec::new();
    let mut b = Vec::new();
    for z in [4., 5., 6.] {
        for x in [-1., 0., 1.] {
            for y in [-1., 1.] {
                let p = [x, y, z];
                a.push((p, camera.project(p).ok_or("left depth")?));
                b.push((p, camera.project(right.transform(p)).ok_or("right depth")?));
            }
        }
    }
    let left = calibrate_world(&a).ok_or("degenerate calibration")?;
    let pose = solve_pnp(camera, &b).ok_or("bad pose")?;
    let rig = rectify_stereo((left.camera, left.pose), (camera, pose), camera)
        .ok_or("invalid baseline")?;
    let l = project(rig.left, a[0].1).ok_or("left projection")?;
    let r = project(rig.right, b[0].1).ok_or("right projection")?;
    assert!((l[1] - r[1]).abs() < 1e-8);
    let xyz = rig.camera.triangulate(l, l[0] - r[0], rig.baseline).ok_or("disparity")?;
    println!("baseline {:.3} m, depth {:.3} m", rig.baseline, xyz[2]);
    assert!((xyz[2] - 4.).abs() < 1e-8);
    Ok(())
}
```

**Check your result.** The right camera center is 0.5 m along X in world coordinates. The supplied translation is its negative rotated into camera coordinates. After rectification the first point has a disparity of 50 pixels, giving a depth of 4 m. Use `rig.apply` to warp whole images onto the same grid.

**Try it.** Supply only `&a[..6]` to `calibrate_world`. All six landmarks lie at depth 4 m. The solver rejects the rank-deficient configuration.
