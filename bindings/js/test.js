const assert = require("assert").strict;
const { grayscale, blurGray } = require("./pkg/plimzi_js.js");

const rgb = Uint8Array.of(255, 0, 0, 0, 255, 0, 0, 0, 255);
const gray = grayscale(rgb, 3, 1);
assert.deepEqual(gray, Uint8Array.of(76, 150, 29));
assert.deepEqual(blurGray(gray, 3, 1), Uint8Array.of(101, 85, 69));
for (const width of [0, -1, 3.1, NaN, Infinity, 2 ** 32 + 3]) {
    assert.throws(() => grayscale(rgb, width, 1), /positive integer/);
}
assert.throws(() => grayscale(rgb, 1, 1), /tightly packed/);
assert.throws(() => blurGray(gray, 4, 1), /tightly packed/);
