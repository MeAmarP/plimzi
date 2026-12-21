# 18. Register depth frames and accumulate color

Run `cargo add plimzi --path ../plimzi --features geometry,ptcloud`.
A camera observes a point at depth two. The focal length is two pixels,
so a one-pixel shift corresponds to one world unit at this depth.
The two RGB samples below represent the same point in different views.

```rust
use plimzi::{
    core::{Image, PixelFormat},
    geometry::{Camera, Pose},
    ptcloud::{Scene, Splat, VoxelMap, registration::{Track, icp, odometry}},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let camera = Camera { fx: 2., fy: 2., cx: 0., cy: 0. };
    let first = Pose {
        rotation: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        translation: [0., 0., 0.],
    };
    let tracks = [[0., 0.], [2., 0.], [0., 2.], [2., 2.]].map(|[x, y]| Track {
        previous: ([x, y], 2.),
        current: ([x + 1., y], 2.),
    });
    let second = odometry(camera, first, &tracks).ok_or("ambiguous fit")?;
    assert_eq!(second.translation, [1., 0., 0.]);

    let points = [[0., 0., 2.], [2., 0., 2.], [0., 2., 2.], [2., 2., 2.]];
    let observed = points.map(|p| second.transform(p));
    let guess = Pose { translation: [0.8, 0., 0.], ..first };
    let fit = icp(&points, &observed, guess, 0.5, 10).ok_or("no nearby pairs")?;
    assert!(fit.rms < 1e-9);

    let rgb = Image::from_vec(2, 1, PixelFormat::Rgb8, vec![100, 0, 0, 0, 0, 100])?;
    let mut map = VoxelMap::new(0.25, 100)?;
    map.integrate(camera, first, rgb.view(), &[2., 0.])?;
    map.integrate(camera, fit.pose, rgb.view(), &[0., 2.])?;
    assert_eq!(map.samples().collect::<Vec<_>>(), [([0., 0., 2.], [50, 0, 50], 2)]);
    let splats: Vec<_> = map.samples().map(|(center, rgb, _)| Splat {
        center, rgb, sigma: 0.5, opacity: 1.,
    }).collect();
    let background = Image::zeros(2, 1, PixelFormat::Rgb8)?;
    let mut scene = Scene::new(camera, background.view())?;
    scene.splats(first, &splats)?;
    assert_eq!(&scene.image().row(0).unwrap()[..3], &[50, 0, 50]);
    Ok(())
}
```

Odometry fits known inlier correspondences from a larger calibration view.
ICP estimates correspondences by proximity and needs a good starting
pose. Both return transforms into camera space. The map inverts the pose
before grouping samples by world coordinates. Zero depth means missing
data. A voxel stores the mean position, color and observation count.

The renderer places a Gaussian at each voxel centroid. At full opacity
the center pixel takes the fused color. Set opacity to 0.5 to blend the
color halfway toward the black background. Draw opaque geometry first.

Try a distance gate of 0.1. The initial error is 0.2, so no pairs qualify.
For larger clouds downsample first with `voxel_filter`. Each iteration
compares every source point to every target point.
