# 32. Decode SSD and RT-DETR predictions

A detector produces a box row and a class score row for each prediction.
This lesson starts with a single box you can check by hand. The optional
second part runs pretrained models on the bundled [CC0 photos](../../NOTICES.md#data-and-tools).

## Decode one box in Rust

In the lab run `cargo add plimzi --path ../plimzi --features objdetect`.
Paste the program into `src/main.rs` and run `cargo run`.

```rust
use plimzi::objdetect::{rtdetr, ssd};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let image = [200, 100];
    let boxes = [0.5, 0.5, 0.5, 0.5];
    let ssd = ssd::decode_normalized(&boxes, &[0.1, 0.2, 0.7], image, 3, 0.5, 0.45)?;
    let queries = rtdetr::top_k(&boxes, &[0.2, 0.7], image, 2, 0.5, 1)?;
    assert_eq!(ssd, queries);
    assert_eq!(queries[0].class, 2);
    assert_eq!(queries[0].bounds, [50., 25., 150., 75.]);
    println!("{:?}", queries[0]);
    Ok(())
}
```

Both inputs describe a box centered at (100, 50), 100 pixels wide and
50 pixels high. The result gives left, top, right and bottom pixel boundaries.
Right and bottom are exclusive. Both APIs use one-based foreground IDs.

- **SSD** includes background in column zero. Pass softmax probabilities.
  The decoder chooses the strongest foreground class per prior, clips boxes,
  drops empty boxes and runs class-wise non-maximum suppression (NMS).
  For encoded offsets use `ssd::decode` with priors in network order.
  `AnchorSet::ssd300()` supplies TorchVision's 8,732 priors for a 300 × 300 input.
  Custom grids support up to 1,048,576 priors. List each ratio explicitly,
  including reciprocals. A unit ratio adds a geometric-mean square.
- **RT-DETR** takes independent sigmoid probabilities without a background
  column. `top_k` ranks query/class pairs without suppression. Try changing
  the scores to `[0.8, 0.7]` and requesting two results. Both classes survive
  for the same box. Use `rtdetr::decode` to keep the best class per query
  and apply class-wise NMS instead.

The NMS paths accept up to 4,096 candidates after filtering. Both
`from_combined` functions expect all box rows followed by all score rows,
with no padding. The normalized decoders assume direct resizing. Undo any
letterboxing before mapping predictions to the original photo.

## Compare pretrained CPU models

Run from the checkout root. Python performs inference and passes little-endian
32-bit floats to the [Rust example](../../examples/decode_detectors.rs).
The [comparison script](../../reference/check_detectors.py) checks file
hashes before loading the models. Review the model terms before downloading.
These optional packages and weights stay outside the Rust build.

```sh
work=$(mktemp -d)
python3 -m venv "$work/env"
py="$work/env/bin/python"
"$py" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0
"$py" -m pip install transformers==4.49.0 numpy==2.2.6
mkdir "$work/rtdetr"
curl -fL https://download.pytorch.org/models/ssd300_vgg16_coco-b556d3b4.pth -o "$work/ssd.pth"
for file in config.json model.safetensors; do
  curl -fL "https://huggingface.co/PekingU/rtdetr_r50vd/resolve/main/$file" -o "$work/rtdetr/$file"
done
"$py" reference/check_detectors.py "$work" docs/images/chelsea.png docs/images/coffee.jpg
```

Each CSV row gives class ID, confidence, left, top, right and bottom.
TorchVision uses COCO category IDs with gaps. The RT-DETR checkpoint uses
contiguous labels, shifted up by one here. The same cat has different IDs.

| Photo | SSD300 VGG16 | RT-DETR R50vd |
| --- | --- | --- |
| Chelsea | 1 detection, ID 17 | 1 detection, ID 16 |
| Coffee | 2 detections | 3 detections |

At a 0.5 cutoff the script checks the ordered class IDs, scores within
0.000001 and clipped coordinates within 0.01 pixel. This checks decoding
agreement on two images. It does not measure model accuracy. At lower
cutoffs TorchVision can retain multiple foreground classes per prior.
