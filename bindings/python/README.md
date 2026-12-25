# Try Plimzi from Python

This experimental PyO3 package builds separately from the root workspace. Use Rust 1.85.1 or newer and CPython 3.10 or newer. Tested on x86-64 Linux with CPython 3.13. From `bindings/python` in the checkout, create a virtual environment and build the extension locally.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'maturin>=1.8,<2'
maturin develop --locked
python -m unittest discover -s tests
```

Repeat the first Rust lesson with Python bytes. The Rust extension borrows immutable input, releases the GIL during processing and copies the result into a new bytes object. Rows are tightly packed. Each operation requires positive dimensions and an exact byte count.

```python
from plimzi import grayscale, blur_gray

rgb = bytes.fromhex("ff0000 00ff00 0000ff")
gray = grayscale(rgb, 3, 1)
print(list(gray))                 # [76, 150, 29]
print(list(blur_gray(gray, 3, 1)))  # [101, 85, 69]
```

Try passing `rgb` to `blur_gray` with the same dimensions. The filter expects one byte per pixel, so the call raises `ValueError`. Run `maturin build --release --locked` to produce a local wheel. The package depends on the parent Rust checkout at build time.

## Store the result in HDF5

Use `maturin develop --locked --extras hdf` to install h5py and NumPy. From the same Python session as above, try a round trip in a temporary directory.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from plimzi import hdf

with TemporaryDirectory() as folder:
    path = Path(folder) / "gray.h5"
    hdf.save(path, gray, 3, 1)
    assert hdf.load(path, max_bytes=3) == (gray, 3, 1, 1)
```

Files contain a single uint8 dataset named `image` with shape (height, width) or (height, width, 3) for `rgb=True`. Existing files are protected. Try reducing the limit to 2. The reader checks the uncompressed pixel count before loading the dataset. Use trusted files. The byte limit excludes HDF5 metadata, decompression buffers and additional copies.

## Run a trusted model

From `bindings/python`, install either extra or both with
`maturin develop --locked --extras onnx,lite`. Each CPU runner accepts
one static float32 input and returns one finite float32 output. Keep the
session around for repeated calls. The external runtimes have their own
memory and operator support, outside the native Rust loader's limits.

```python
from pathlib import Path
import numpy as np
from plimzi.inference import Lite, Onnx

relu = Lite(Path("tests/relu.tflite").read_bytes())
assert relu.run(np.array([[-2, 3]], np.float32)).tolist() == [[0, 3]]
edges = Onnx(Path("../../crates/plimzi-dnn/tests/data/edges.onnx").read_bytes())
x = np.array([0, 1, 0, 2, 1, 1, 1, 0], np.float32).reshape(1, 1, 2, 4)
np.testing.assert_allclose(edges.run(x), [[0.43782347, 0.5621765]], atol=1e-6)
```

The synthetic fixtures come from `reference/lite_model.py` and
`reference/model.py`. The fixture generators are only needed to rebuild them.
