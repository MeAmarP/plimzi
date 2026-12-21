# Try the MEX adapter

The MEX source targets the MATLAB C API. CI exercises it with GNU Octave on Linux. Validation in MATLAB itself remains open. Build the native bridge from `bindings/matlab` with Rust 1.85 or newer and a C compiler.

```sh
cargo build --manifest-path ../native/Cargo.toml --locked --release
export LD_LIBRARY_PATH="$PWD/../native/target/release${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkoctfile --mex plimzi_filter.c -L../native/target/release -lplimzi_native
octave-cli --quiet --eval 'test_plimzi'
```

For MATLAB, start MATLAB from the same shell after setting the library path. In a fresh build directory containing the source and its relative header path, use `mex plimzi_filter.c -L../native/target/release -lplimzi_native` and run `test_plimzi`. Keep Octave and MATLAB builds separate.

Try these commands in the interpreter.

```matlab
rgb = zeros(1, 3, 3, 'uint8');
for i = 1:3
    rgb(1, i, i) = 255;
end
gray = plimzi_filter(rgb)
blurred = plimzi_filter(gray)
```

An RGB array selects grayscale conversion. A two-dimensional array selects the box blur. Expect rows of 76, 150, 29 and 101, 85, 69 respectively. The adapter copies channel planes and changes the row order in memory. The test uses a second row to detect transposition errors.
