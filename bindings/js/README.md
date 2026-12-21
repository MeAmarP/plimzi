# Try Plimzi from Node.js

Build this separate WebAssembly package from `bindings/js` using Rust 1.85.1 and Node.js 22. This combination was tested on x86-64 Linux. Node 12 cannot load the generated module. Keep the CLI version aligned with the pinned Rust dependency.

```sh
rustup target add wasm32-unknown-unknown
cargo install --locked wasm-bindgen-cli --version 0.2.100 --bin wasm-bindgen
cargo build --locked --target wasm32-unknown-unknown --release
wasm-bindgen --target nodejs --out-dir pkg target/wasm32-unknown-unknown/release/plimzi_js.wasm
node test.js
```

A successful test exits silently. Start `node` in this directory and repeat lesson 1 with typed arrays.

```js
const { grayscale, blurGray } = require("./pkg/plimzi_js.js");
const rgb = Uint8Array.of(255, 0, 0, 0, 255, 0, 0, 0, 255);
const gray = grayscale(rgb, 3, 1);
console.log([...gray]);                 // [76, 150, 29]
console.log([...blurGray(gray, 3, 1)]);  // [101, 85, 69]
```

Both functions copy packed rows into WebAssembly and return a new `Uint8Array`. Use positive integer dimensions and exactly three bytes per pixel for RGB or one for Gray8. Try a width of 2. The extra pixel causes an exception. Keep inputs small enough for the input and output copies in the WebAssembly heap.
