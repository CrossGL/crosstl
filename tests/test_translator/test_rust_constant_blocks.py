"""CrossGL constant blocks in the rust-gpu output (:mod:`crosstl.translator.codegen.rust_gpu_constant_blocks`).

A ``cbuffer`` becomes a ``#[repr(C)]`` struct that places every member at the byte its block layout (std140, std430
for a push constant, or the ``@buffer_layout`` it names) gives it, and an entry-point parameter bound as a uniform
or push constant; every read of a member reads through that parameter. Each generated crate compiles with rust-gpu.
"""

from __future__ import annotations

import struct

import pytest

import crosstl
from crosstl.translator.codegen.rust_refusals import RustLoweringRefused
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool
from tools.coverage import execution, lowering

from .test_codegen.test_rust_codegen import (
    assert_generated_rust_smoke_compiles,
    generate_code,
    parse_code,
    tokenize_code,
)


def _rust(source):
    return generate_code(parse_code(tokenize_code(source)))


def _kernel(block, body, helpers=""):
    return f"""
        shader Probe {{
            {block}
            compute {{
                layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
                buffer float* outp;
                {helpers}
                void main() {{
                    uint i = gl_GlobalInvocationID.x;
                    {body}
                }}
            }}
        }}
        """


def _flat(code):
    return " ".join(code.split())


LOWERINGS = [
    pytest.param(
        "cbuffer Params @binding(3) { float scale; vec3 tint; };",
        "outp[i] = scale + tint.y;",
        [
            "pub struct Params { pub scale: f32,",
            "#[spirv(uniform, descriptor_set = 0, binding = 3)] params: &Params",
            "(params.scale + params.tint.y)",
        ],
        id="explicit-binding",
    ),
    pytest.param(
        # std140 puts the vec4 after the vec3 at offset 16; the vec3 ends at 12, so a u32 fills bytes 12..16.
        "cbuffer Params { vec3 a; vec4 b; };",
        "outp[i] = a.x + b.w;",
        ["pub a: Vec3,", "pub b: Vec4,", "(params.a.x + params.b.w)"],
        id="std140-vec4-after-vec3",
    ),
    pytest.param(
        "cbuffer Params { bool enabled; bvec2 lanes; };",
        "outp[i] = (enabled && lanes.y) ? 1.0 : 0.0;",
        [
            "pub enabled: u32,",
            "pub lanes: UVec2,",
            "(params.enabled != 0)",
            "(params.lanes).cmpne(UVec2::new(0, 0)).y",
        ],
        id="bool-as-u32",
    ),
    pytest.param(
        # std140 gives every element of a scalar array its own 16-byte register.
        "cbuffer Params { float weights[4]; int counts[2]; };",
        "outp[i] = weights[i % 4u] + float(counts[1]);",
        [
            "pub weights: [Vec4; 4],",
            "pub counts: [IVec4; 2],",
            "params.weights[(i % 4) as usize].x",
            "params.counts[1].x",
        ],
        id="std140-scalar-arrays",
    ),
    pytest.param(
        "cbuffer Params { bool flags[3]; };",
        "outp[i] = flags[i % 3u] ? 1.0 : 0.0;",
        ["pub flags: [UVec4; 3],", "(params.flags[(i % 3) as usize].x != 0)"],
        id="std140-bool-array",
    ),
    pytest.param(
        # A std140 mat3 holds each 12-byte column in a 16-byte register.
        "cbuffer Params { mat3 m; };",
        "vec3 r = m * vec3(1.0, 2.0, 3.0); outp[i] = r.z + m[1].y;",
        [
            "pub m: [Vec4; 3],",
            "Mat3::from_cols_array(&[params.m[0].x, params.m[0].y, params.m[0].z, params.m[1].x,",
            "Vec3::new(params.m[1].x, params.m[1].y, params.m[1].z).y",
        ],
        id="std140-mat3-registers",
    ),
    pytest.param(
        "cbuffer Params { mat4 model; vec4 tint; };",
        "vec4 r = model * tint; outp[i] = r.w;",
        ["pub model: Mat4,", "(params.model * params.tint)"],
        id="mat4",
    ),
    pytest.param(
        "cbuffer Params @push_constant { float scale; vec3 tint; };",
        "outp[i] = scale * tint.z;",
        [
            "#[spirv(push_constant)] params: &Params",
            "(params.scale * params.tint.z)",
        ],
        id="push-constant",
    ),
    pytest.param(
        "cbuffer Params { float weights[3]; };",
        "float w[3] = weights; outp[i] = w[i % 3u];",
        ["[params.weights[0].x, params.weights[1].x, params.weights[2].x]"],
        id="whole-array-read",
    ),
    pytest.param(
        "struct Flags { float a; bool on; }; cbuffer Params { Flags flags; Flags more[2]; };",
        "outp[i] = flags.on && more[i % 2u].on ? flags.a : 0.0;",
        [
            "pub struct Flags_std140 { pub a: f32, pub on: u32, pub _pad0: u32, pub _pad1: u32, }",
            "pub flags: Flags_std140, pub more: [Flags_std140; 2],",
            "(params.flags.on != 0)",
            "(params.more[(i % 2) as usize].on != 0)",
        ],
        id="padded-structs",
    ),
    pytest.param(
        # The rows of the matrix are the registers of the held struct.
        "struct S { @row_major mat3 m; float t; }; cbuffer Params { S s; };",
        "S copy = s; vec3 r = copy.m * vec3(1.0, 2.0, 3.0); outp[i] = r.y + s.m[1].x + s.t;",
        [
            "pub struct S_std140 { pub m: [Vec4; 3], pub t: f32,",
            "let copy: S = S::new(",
        ],
        id="row-major-matrix-in-struct",
    ),
]


@pytest.mark.parametrize("block, body, expected", LOWERINGS)
def test_constant_blocks_lower_to_uniform_structs(block, body, expected, tmp_path):
    code = _rust(_kernel(block, body))
    flat = _flat(code)
    for text in expected:
        assert _flat(text) in flat, text
    assert_generated_rust_smoke_compiles(code, tmp_path)


def test_helper_reads_the_block_through_a_parameter(tmp_path):
    code = _rust(
        _kernel(
            "cbuffer Params { float scale; };",
            "outp[i] = scaled(float(i));",
            helpers="float scaled(float x) { return x * scale; }",
        )
    )
    assert "params.scale" in code
    assert_generated_rust_smoke_compiles(code, tmp_path)


def test_storage_buffers_take_the_lowest_free_bindings(tmp_path):
    code = _rust(
        _kernel("cbuffer Params @binding(0) { float scale; };", "outp[i] = scale;")
    )
    assert "#[spirv(uniform, descriptor_set = 0, binding = 0)] params: &Params" in code
    assert "#[spirv(storage_buffer, descriptor_set = 0, binding = 1)]" in code
    assert_generated_rust_smoke_compiles(code, tmp_path)


def test_a_block_bound_past_the_storage_buffers_leaves_them_at_the_first_slots(
    tmp_path,
):
    # The host binds a kernel's storage buffers at slots 0..n and its constants block where the source puts it, as
    # the GLSL, HLSL and Metal outputs number them; a block at binding 3 must not push the buffers to 4 and 5.
    code = _rust("""
        shader Probe {
            cbuffer Params @binding(3) { float scale; };
            compute {
                layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
                buffer float* fin;
                buffer float* outp;
                void main() {
                    uint i = gl_GlobalInvocationID.x;
                    outp[i] = fin[i] * scale;
                }
            }
        }
        """)
    flat = _flat(code)
    assert "#[spirv(uniform, descriptor_set = 0, binding = 3)] params: &Params" in flat
    assert "#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] fin:" in flat
    assert "#[spirv(storage_buffer, descriptor_set = 0, binding = 1)] outp:" in flat
    assert_generated_rust_smoke_compiles(code, tmp_path)


def test_automatic_resources_fill_the_slots_an_explicit_block_leaves_free(tmp_path):
    code = _rust("""
        shader Probe {
            cbuffer Params @binding(1) { float scale; };
            compute {
                layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
                buffer float* fin;
                buffer float* outp;
                buffer float* extra;
                void main() {
                    uint i = gl_GlobalInvocationID.x;
                    outp[i] = fin[i] * scale + extra[i];
                }
            }
        }
        """)
    flat = _flat(code)
    assert "#[spirv(uniform, descriptor_set = 0, binding = 1)] params: &Params" in flat
    assert "#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] fin:" in flat
    assert "#[spirv(storage_buffer, descriptor_set = 0, binding = 2)] outp:" in flat
    assert "#[spirv(storage_buffer, descriptor_set = 0, binding = 3)] extra:" in flat
    assert_generated_rust_smoke_compiles(code, tmp_path)


@pytest.mark.parametrize(
    "block, body, message",
    [
        pytest.param(
            "cbuffer Params { float weights[]; };",
            "outp[i] = weights[0];",
            "unsized arrays in uniform blocks are not supported",
            id="unsized-array",
        ),
        pytest.param(
            "cbuffer Params { float weights[65]; };",
            "float w[65] = weights; outp[i] = w[0];",
            "is read as a whole array of more than 64 elements",
            id="whole-array-read",
        ),
        pytest.param(
            # HLSL places d right after the 36 bytes of the struct, whose Rust form is a multiple of 16 bytes.
            "struct S { float a; vec4 b; float c; }; cbuffer Params @buffer_layout(hlsl_cbuffer) { S s; float d; };",
            "outp[i] = s.c + d;",
            "'d' overlaps the member before it",
            id="hlsl-member-in-struct-padding",
        ),
    ],
)
def test_blocks_the_struct_cannot_hold_are_refused(block, body, message):
    with pytest.raises(RustLoweringRefused, match=message):
        _rust(_kernel(block, body))


PADDED = """#version 450
layout(local_size_x = 1) in;
struct Q { float a; vec3 b[2]; mat3 m; };
struct P { float a; int n[3]; Q q; vec2 k; };
layout(std140, binding = 0) uniform U { vec3 v; P p; float w[4]; P arr[2]; float last; };
layout(std430, binding = 1) buffer B { float o[]; };
float first(P x) { return x.a + float(x.n[2]) * 3.0 + x.q.b[1].y * 5.0 + x.q.m[2][1] * 7.0 + x.k.y * 11.0; }
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i > 0u) { return; }
    o[0] = v.z;
    o[1] = first(p);
    o[2] = first(arr[i + 1u]);
    float t[4] = w;
    o[3] = t[0] + t[3] * 3.0;
    o[4] = arr[1].q.b[i + 1u].z;
    Q q = arr[0].q;
    o[5] = q.m[2][1] + q.a * 3.0;
    o[6] = last;
    o[7] = float(arr[1].n[i + 2u]);
}
"""


def test_padded_structs_are_read_at_their_std140_offsets(tmp_path):
    if not lowering.can_lower("rust"):
        pytest.skip("rust-gpu is not installed")
    path = tmp_path / "padded.comp"
    path.write_text(PADDED)
    code = crosstl.translate(str(path), backend="rust", format_output=False)
    (tmp_path / "padded.spvasm").write_text(execution.as_spirv("rust", code))
    binary = tmp_path / "padded.spv"
    run_tool(["spirv-as", str(tmp_path / "padded.spvasm"), "-o", str(binary)])
    # Byte offsets under std140: Q is a@0, b@16, m@48 in 96 bytes; P is a@0, n@16, q@64, k@160 in 176 bytes.
    p, w, arr, last = 16, 192, 256, 608
    integers = {
        (base + 16 + 16 * i) // 4 for base in (p, arr, arr + 176) for i in range(3)
    }
    word = [
        struct.unpack("<f", struct.pack("<i", k))[0] if k in integers else float(k)
        for k in range(last // 4 + 1)
    ]

    def first(base):
        offsets = {0: 1, 48: 3, 64 + 32 + 4: 5, 64 + 48 + 32 + 4: 7, 164: 11}
        return sum((base + offset) // 4 * scale for offset, scale in offsets.items())

    _, out = run_compute(tmp_path, binary, [("f", word), ("f", [0.0] * 8)])
    q = arr + 64
    assert out == [
        2.0,
        first(p),
        first(arr + 176),
        w // 4 + (w + 48) // 4 * 3,
        (arr + 176 + 64 + 32 + 8) // 4,
        (q + 48 + 32 + 4) // 4 + q // 4 * 3,
        last // 4,
        (arr + 176 + 48) // 4,
    ]


def test_declared_compute_builtin_input_is_an_entry_parameter(tmp_path):
    """A stage variable ``@input`` with a compute built-in reads the built-in, not a zero-valued static."""
    code = _rust("""
        shader Probe {
            compute {
                layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
                buffer float* outp;
                uint3 gl_GlobalInvocationID @input @gl_GlobalInvocationID;
                void main() {
                    outp[gl_GlobalInvocationID[0]] = 1.0;
                }
            }
        }
        """)
    assert "#[spirv(global_invocation_id)] gl_GlobalInvocationID: UVec3" in code
    assert "GL_GLOBAL_INVOCATION_ID" not in code
    assert_generated_rust_smoke_compiles(code, tmp_path)


def test_module_scope_stage_input_left_by_the_shared_passes_is_refused():
    """A module-scope ``@input`` that is not a compute built-in has no entry parameter to read, so it is refused."""
    source = """
        shader Probe {
            compute {
                layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
                buffer float* outp;
                float level @input @location(0);
                void main() {
                    outp[0] = level;
                }
            }
        }
        """
    with pytest.raises(RustLoweringRefused, match="module-scope input 'level'"):
        _rust(source)
