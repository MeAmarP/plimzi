# 9. Validate an ONNX detector end to end

**Goal** — separate model correctness from window selection and postprocessing. In the lab run `cargo add plimzi --path ../plimzi --features dnn`.

The tiny graph below has one Softmax node and no trained weights. Its two inputs are normalized neighboring intensities. Class zero wins when the left pixel is brighter. Class one wins when the right pixel is brighter. This makes the graph useful for finding rising edges. The serialized bytes are inline so the lab runs offline without a separate model file.

```rust
use plimzi::core::{ImageView, PixelFormat};
use plimzi::dnn::{ModelError, Network, Window};

// IR 7, opset 13, input and output are float32 rows of length 2.
const MODEL: &[u8] = &[
    8,7,58,85,10,25,10,6,112,105,120,101,108,115,18,6,115,99,111,
    114,101,115,34,7,83,111,102,116,109,97,120,18,4,101,100,103,
    101,90,24,10,6,112,105,120,101,108,115,18,14,10,12,8,1,18,8,
    10,2,8,1,10,2,8,2,98,24,10,6,115,99,111,114,101,115,18,14,
    10,12,8,1,18,8,10,2,8,1,10,2,8,2,66,4,10,0,16,13,
];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let net = Network::from_onnx(MODEL)?;
    let scores = net.run(&[0.0, 1.0])?;
    assert!((scores[1] - 0.7310586).abs() < 1e-6);
    assert_eq!(net.run(&[0.0]), Err(ModelError::InvalidInput));

    let row = ImageView::from_bytes(6, 1, PixelFormat::Gray8, 6, &[0, 255, 0, 0, 0, 255])?;
    let window = Window { width: 2, height: 1 };
    let hits = net.detect(row, window, 1, 0.7, 0.5)?;
    let positions: Vec<_> = hits.iter().map(|d| d.x).collect();
    assert_eq!(positions, [0, 4]);
    println!("rising edges at {positions:?}");
    Ok(())
}
```

**Check your result.** ONNX 1.24.0's checker accepted the graph and its reference evaluator returned `[0.2689414, 0.7310586]` for the first patch. Start with this single patch. If its scores agree but the final boxes differ, check window stride, score cutoff and intersection-over-union (IoU). IoU is the fraction of the combined area covered by both boxes. The detector suppresses lower-ranked boxes of the same class when their IoU exceeds the limit.

**Try it.** Raise the score cutoff to 0.75. Even the strongest edge should disappear. Then restore 0.7 and use a stride of three. The window starting at column four is now skipped.

For your own model, first check that it has a topologically ordered graph of supported nodes and static float32 rows. Use a bounded read of at most 1 MiB plus one byte and reject excess input. `detect` divides Gray8 samples by 255 before inference. Do not normalize them twice. More than 4096 candidates returns `LimitExceeded` before suppression. Increase the stride or raise the score threshold if necessary.

## Run a residual branch and a gated branch

This second offline model takes two pixels in one channel. It computes
`x * sigmoid(x)` and `relu(x) + x`, then concatenates those two planes
with the original input along the channel axis. The negative pixel makes
it easy to spot accidental overwrites of the shared input.

```rust
use plimzi::dnn::Network;
let model = Network::from_onnx(&[
    8,9,58,175,1,10,12,10,1,120,18,1,114,34,4,82,101,108,117,10,
    15,10,1,120,18,1,115,34,7,83,105,103,109,111,105,100,10,14,10,1,
    120,10,1,115,18,1,109,34,3,77,117,108,10,14,10,1,114,10,1,120,
    18,1,97,34,3,65,100,100,10,42,10,1,109,10,1,97,10,1,120,18,
    1,121,34,6,67,111,110,99,97,116,42,20,10,4,97,120,105,115,24,253,
    255,255,255,255,255,255,255,255,1,160,1,2,18,8,98,114,97,110,99,104,
    101,115,90,27,10,1,120,18,22,10,20,8,1,18,16,10,2,8,1,10,
    2,8,1,10,2,8,1,10,2,8,2,98,27,10,1,121,18,22,10,20,
    8,1,18,16,10,2,8,1,10,2,8,3,10,2,8,1,10,2,8,2,
    66,4,10,0,16,13,
])?;
assert_eq!(model.output_shape(), &[1, 3, 1, 2]);
let output = model.run(&[-1., 2.])?;
// CPU ONNX Runtime reference, in channel order.
for (a, b) in output.iter().zip([-0.26894143, 1.7615942, -1., 4., -1., 2.]) {
    assert!((a - b).abs() < 1e-6);
}
# Ok::<(), plimzi::dnn::ModelError>(())
```

List producers before consumers and keep the sole output last. All nodes
must contribute to it. Add, Sub, Mul and Div require identical activation
shapes when both inputs vary. Only a constant right operand can broadcast.
Concat accepts axis 1 or its negative equivalent for rows and NCHW.
Each intermediate stays within 65,536 floats. Branches can keep several
intermediates alive until their last consumer finishes.

## Change tensor layout without mixing channels

Run `cargo test -p plimzi-dnn reorders_planes_like_onnx_runtime` from
the workspace root. The offline model in `crates/plimzi-dnn/tests/data/layout.onnx`
starts with a row of six samples. Here is how to follow each transformation.

| Operation | Shape | Effect |
| --- | --- | --- |
| Reshape with `[0,2,-1]` | `[1,2,3]` | Copy the batch size and infer three pixels per plane |
| Unsqueeze at `[-1,2]` | `[1,2,1,3,1]` | Insert two unit dimensions |
| Transpose with `[0,3,2,1,4]` | `[1,3,1,2,1]` | Place the two samples for each pixel together |
| Squeeze at `[2,-1]` | `[1,3,2]` | Remove the two unit dimensions |
| Flatten | `[1,6]` | Return the row in pixel order |

Only Transpose moves samples. An input of `[0,1,2,3,4,5]` produces
`[0,3,1,4,2,5]`. To regenerate the fixture, install NumPy, ONNX and
ONNX Runtime in a Python environment and run `python reference/layout_model.py`.
The script checks the expected values with both reference engines before writing.

Keep the leading dimension at one and intermediate ranks between two and six.
Use a separate constant int64 vector for each shape or axes input. Dynamic
shape calculations are unsupported. External input and output still use rows
or NCHW tensors.
