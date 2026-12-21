# Try Plimzi from Python

This experimental PyO3 package builds separately from the root workspace. Use Rust 1.85 or newer and CPython 3.10 or newer. Tested on x86-64 Linux with CPython 3.13. From `bindings/python` in the checkout, create a virtual environment and build the extension locally.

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
