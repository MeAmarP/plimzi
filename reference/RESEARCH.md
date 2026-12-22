# Model confidence experiment

Run `cargo run --locked --features dnn --example confidence` from the
workspace root. For an independent check, install the Python ONNX extra
as in [the binding tutorial](../bindings/python/README.md) and run
`python -m unittest discover -s tests -p test_inference.py` in `bindings/python`.

The fixture is the local [two-channel edge classifier](model.py). Its eight
pixels have only two possible values. Enumerate all 256 patterns twice,
mapping each bit to zero or the chosen scale. Bit zero is the first pixel
of the first row. Record the largest Softmax score per class, the first
pattern reaching that score, and how often either score reaches 0.99.

| Scale | Class 0 maximum | Class 1 maximum | Patterns ≥ 0.99 |
| ---: | ---: | ---: | ---: |
| 1 | 0.5621765 | 0.7772999 | 0 |
| 8 | 0.97702265 | 0.99973875 | 8 |

The first maximizing patterns are 72 and 23 at both scales. The Rust and
ONNX Runtime checks require these exact indices and counts, with an
absolute tolerance of 0.000001 for scores. Rescaling the same patterns
can change confidence markedly. No accuracy or semantic label follows
from a large score.

## Research scope

The pinned OpenCV contrib `dnns_easily_fooled` directory distributes
instructions and scripts for the Nguyen, Yosinski and Clune experiments.
Its Caffe gradient-ascent and Sferes evolutionary workflows involve
separate toolchains and trained models. See the
[upstream experiment description](https://github.com/opencv/opencv_contrib/blob/b67a855188a3d683813731010f6d39ac614733a4/modules/dnns_easily_fooled/README.md).

Keep this small diagnostic confined to reference tooling. It measures
sensitivity to preprocessing and does not reproduce the paper. Before
committing to a supported research workflow, name an owner, select a
redistributable model and dataset, define recognition and confidence
criteria, and record the experimental protocol and reference results.
