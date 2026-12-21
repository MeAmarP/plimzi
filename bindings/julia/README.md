# Try Plimzi from Julia

Use Julia 1.10 and Rust 1.85 or newer on Linux. The package loads the sibling native library directly. From `bindings/julia`, build and test it.

```sh
cargo build --manifest-path ../native/Cargo.toml --locked --release
julia --project=. test/runtests.jl
julia --project=.
```

In the REPL, create a row of three primary colors.

```julia
using Plimzi
rgb = zeros(UInt8, 1, 3, 3)
for i in 1:3
    rgb[1, i, i] = 255
end
gray = grayscale(rgb)
@assert gray == UInt8[76 150 29]
@assert blur_gray(gray) == UInt8[101 85 69]
```

Julia stores arrays in column-major order. The wrapper copies and reorders each input before calling Rust. Pass height × width × 3 for RGB and height × width for Gray8. Try adding a second row of zeros, as in the test, to see how the blur mixes neighboring rows.
