@group(0) @binding(0) var<storage, read> pixels: array<u32>;
@group(0) @binding(1) var<storage, read_write> gray: array<u32>;

fn byte_at(i: u32) -> u32 {
    return (pixels[i / 4u] >> (8u * (i % 4u))) & 255u;
}

fn convert(word: u32, channels: u32) {
    if word >= arrayLength(&gray) { return; }
    var packed = 0u;
    for (var j = 0u; j < 4u; j++) {
        let i = (4u * word + j) * channels;
        let sum = 299u * byte_at(i) + 587u * byte_at(i + 1u) + 114u * byte_at(i + 2u);
        packed |= ((sum + 500u) / 1000u) << (8u * j);
    }
    gray[word] = packed;
}

@compute @workgroup_size(128)
fn rgb(@builtin(global_invocation_id) id: vec3<u32>) { convert(id.x, 3u); }

@compute @workgroup_size(128)
fn rgba(@builtin(global_invocation_id) id: vec3<u32>) { convert(id.x, 4u); }
