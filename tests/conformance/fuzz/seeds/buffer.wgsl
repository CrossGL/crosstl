struct Values {
    data: array<u32>,
}

@group(0) @binding(0) var<storage, read> src: Values;
@group(0) @binding(1) var<storage, read_write> dst: Values;

fn transform(x: u32) -> u32 {
    var result = x;
    for (var i = 0u; i < 3u; i++) {
        result ^= result >> (i + 1u);
    }
    return result;
}

@compute @workgroup_size(32)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if (index < arrayLength(&src.data) && index < arrayLength(&dst.data)) {
        dst.data[index] = transform(src.data[index]);
    }
}
