"""GLSL buffer blocks of one runtime-sized array in the rust-gpu output.

``layout(std430, binding = 0) buffer B { float data[]; } b;`` is a storage buffer of one runtime-sized array. rust-gpu
binds it as a slice entry parameter, ``&mut [f32]`` (``&[f32]`` when the block is ``readonly``), so ``b.data[i]``
indexes the slice and ``b.data.length()`` is its length. A 3-vector array is a slice of padded ``Vec4`` elements,
which have the std430 stride of a ``vec3`` (16 bytes). Blocks of any other shape stay typed refusals: std140 rounds a
``float`` array's stride up to 16 bytes, which a ``&[f32]`` slice does not have, and a block with more than one member
or more than one variable is not a slice. Each crate compiles with rust-gpu for Vulkan 1.1 when rust-gpu is available.
"""

from __future__ import annotations

import re

import pytest

import crosstl
from crosstl.translator.codegen.rust_refusals import RustLoweringRefused

from .test_codegen.test_rust_codegen import (
    assert_generated_rust_smoke_compiles,
    generate_code,
    parse_code,
    tokenize_code,
)


def _rust(code: str) -> str:
    return generate_code(parse_code(tokenize_code(code)))


def _compact(code: str) -> str:
    return re.sub(r"\s+", "", code)


def test_anonymous_glsl_block_is_a_storage_slice(tmp_path):
    source = tmp_path / "counts.comp"
    source.write_text(
        """#version 460
layout(local_size_x = 64) in;
layout(std430, binding = 1) buffer Counts { uint counts[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < uint(counts.length())) {
        counts[i] = counts[i] + 1u;
        atomicAdd(counts[0], 1u);
    }
}
""",
        encoding="utf-8",
    )
    rust = crosstl.translate(str(source), backend="rust")
    compact = _compact(rust)
    assert "binding=1)]" in compact
    assert ":&mut[u32]" in compact
    assert ".len()asu32)asi32" in compact
    assert "structCounts" not in compact
    assert_generated_rust_smoke_compiles(rust, tmp_path)


def test_readonly_and_vec3_blocks_are_slices(tmp_path):
    rust = _rust("""
shader main {
    layout(std430, binding = 0) readonly buffer In {
        float vin[];
    } src;
    layout(std430, binding = 1) buffer Out {
        vec3 vout[];
    } dst;
    compute {
        layout(local_size_x = 64) in;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            if (i < uint(dst.vout.length())) {
                dst.vout[i] = vec3(src.vin[i], 0.0, float(src.vin.length()));
            }
        }
    }
}
""")
    compact = _compact(rust)
    assert "binding=0)]src:&[f32]" in compact
    assert "binding=1)]dst:&mut[Vec4]" in compact
    assert "dst[iasusize]=" in compact
    assert ").extend(dst[iasusize].w);" in compact
    assert "structIn" not in compact and "structOut" not in compact
    assert_generated_rust_smoke_compiles(rust, tmp_path)


def test_a_vec3_store_leaves_the_padding_as_it_is(tmp_path):
    # Bytes 12 to 15 of an element belong to no component: WGSL, GLSL and HLSL stores do not write them.
    source = tmp_path / "padding.wgsl"
    source.write_text(
        """@group(0) @binding(0) var<storage, read_write> o: array<vec3<f32>>;
@group(0) @binding(1) var<storage, read_write> n: array<vec3<i32>>;
fn next(count: ptr<function, u32>) -> u32 { *count = *count + 1u; return *count; }
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    o[id.x] = vec3<f32>(1.0, 2.0, 3.0);
    o[id.x + 1u] += o[id.x];
    var count = 0u;
    n[next(&count)] = vec3<i32>(1, 2, 3);
    n[3].y = 4;
}
""",
        encoding="utf-8",
    )
    rust = crosstl.translate(str(source), backend="rust", format_output=False)
    assert (
        "o[id.x as usize] = (Vec3::new(1.0, 2.0, 3.0)).extend(o[id.x as usize].w);"
        in rust
    )
    assert (
        "{ let __index = (id.x + 1) as usize; o[__index] = "
        "(o[__index].truncate() + (o[id.x as usize].truncate())).extend(o[__index].w); }"
        in rust
    )
    # The index is evaluated once.
    assert (
        "{ let __index = next(&mut count) as usize; n[__index] = "
        "(IVec3::new(1, 2, 3)).extend(n[__index].w); }" in rust
    )
    assert "n[3].y = 4;" in rust
    assert_generated_rust_smoke_compiles(rust, tmp_path)


def test_block_member_stores_reach_the_slice_in_a_helper(tmp_path):
    rust = _rust("""
shader main {
    layout(std430, binding = 0) buffer Data {
        float values[];
    } data;
    void scale(uint i, float factor) {
        data.values[i] = data.values[i] * factor;
    }
    compute {
        layout(local_size_x = 64) in;
        void main() {
            scale(gl_GlobalInvocationID.x, 2.0);
        }
    }
}
""")
    compact = _compact(rust)
    assert "data:&mut[f32]" in compact
    assert "structData" not in compact
    assert_generated_rust_smoke_compiles(rust, tmp_path)


@pytest.mark.parametrize(
    "declarations, body",
    [
        pytest.param(
            "layout(std140, binding = 0) buffer Old { float olds[]; } o;",
            "o.olds[gl_GlobalInvocationID.x] = 1.0;",
            id="std140-stride",
        ),
        pytest.param(
            "layout(std430, binding = 0) buffer Two { float head; float tail[]; } t;",
            "t.tail[gl_GlobalInvocationID.x] = t.head;",
            id="two-members",
        ),
        pytest.param(
            "layout(std430, binding = 0) buffer Pair { float v[]; } a;\n"
            "    buffer Pair b @glsl_buffer_block(std430) @binding(1);",
            "a.v[gl_GlobalInvocationID.x] = b.v[gl_GlobalInvocationID.x];",
            id="two-variables-of-one-block",
        ),
        pytest.param(
            "layout(std430, binding = 0) buffer Data { float v[]; } data;\n"
            "    float first(Data d) { return d.v[0]; }",
            "data.v[gl_GlobalInvocationID.x] = first(data);",
            id="block-passed-whole",
        ),
    ],
)
def test_other_block_shapes_stay_refused(declarations, body):
    code = f"""
shader main {{
    {declarations}
    compute {{
        layout(local_size_x = 64) in;
        void main() {{
            {body}
        }}
    }}
}}
"""
    with pytest.raises(
        RustLoweringRefused, match="not lowered to a rust-gpu resource binding"
    ):
        _rust(code)


def test_struct_element_block_keeps_its_descriptor_set(tmp_path):
    rust = _rust("""
shader main {
    struct Particle {
        vec4 position;
        float mass;
    };
    layout(std430, set = 2, binding = 4) buffer ParticleBlock {
        Particle particles[];
    } particleBlock;
    compute {
        layout(local_size_x = 64) in;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            particleBlock.particles[i].mass = particleBlock.particles[i].position.w * 2.0;
        }
    }
}
""")
    compact = _compact(rust)
    assert "descriptor_set=2,binding=4)]particleBlock:&mut[Particle]" in compact
    assert "particleBlock[iasusize].mass=" in compact
    assert "structParticleBlock" not in compact
    assert_generated_rust_smoke_compiles(rust, tmp_path)
