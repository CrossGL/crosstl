"""Metal argument buffers for runtime texture arrays and arrays that exceed the direct binding limits.

``uniform sampler2D tex[];`` indexed at run time is a runtime descriptor array whose length the host chooses. A Metal
entry point binds a fixed number of textures, so the generator sized the array from the values its index could take
(``int(x) & 1`` gave ``array<texture2d<float>, 2>``) and refused an index with no bound. An argument buffer, a
buffer of structures that each hold a texture, is Metal's array of unknown length.
"""

import re
import shutil
import subprocess
import textwrap

import pytest

import crosstl
from crosstl._crosstl import _translate_with_codegen
from crosstl.translator.codegen.resource_array_bounds import (
    ResourceArrayIndexUnboundedError,
)
from crosstl.translator.refusals import MetalRefusal

COMPUTE = textwrap.dedent("""
    shader S {
        DECLARATIONS
        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer float* fin;
            buffer float* outp;
            void main() {
                uint i = gl_GlobalInvocationID.x;
                int k = int(fin[0]);
                BODY
            }
        }
    }
    """)

# The AIR of an argument buffer: a structure type that holds a texture (tools/coverage/decorations.py).
ARGUMENT_BUFFER = re.compile(
    r'^%struct\.\w+ = type \{[^\n]*%"struct\.metal::texture\w*"', re.MULTILINE
)


def _translate(tmp_path, source):
    path = tmp_path / "shader.cgl"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="metal", format_output=False)


def _compute(declarations, body):
    return COMPUTE.replace("DECLARATIONS", declarations).replace("BODY", body)


def _flat(text):
    """``text`` on one line, with one space between tokens and the pointer star written ``T *name``."""
    return re.sub(r"\s*\*\s*(?=\w)", " *", " ".join(text.split()))


def _air(tmp_path, metal):
    """The AIR text xcrun compiles ``metal`` to, or None without the Metal compiler."""
    xcrun = shutil.which("xcrun")
    if xcrun is None:
        return None
    shader = tmp_path / "out.metal"
    shader.write_text(metal, encoding="utf-8")
    air = tmp_path / "out.ll"
    result = subprocess.run(
        [xcrun, "-sdk", "macosx", "metal", "-std=metal3.0", "-S", "-emit-llvm"]
        + ["-c", str(shader), "-o", str(air)],
        capture_output=True,
        text=True,
        check=False,
    )
    if "unable to find utility" in result.stderr:
        return None
    assert result.returncode == 0, result.stderr
    return air.read_text(encoding="utf-8")


def _assert_argument_buffer(tmp_path, metal):
    air = _air(tmp_path, metal)
    if air is not None:
        assert ARGUMENT_BUFFER.search(air), "no argument buffer structure in the AIR"


def test_combined_sampler_array_indexed_at_run_time_is_an_argument_buffer(tmp_path):
    metal = _translate(
        tmp_path,
        _compute(
            "uniform sampler2D tex[];",
            "outp[i] = textureLod(tex[k & 1], vec2(fin[i], 0.5), 0.0).x;",
        ),
    )
    flat = _flat(metal)
    assert (
        "struct tex_slot { texture2d<float> texture; sampler sampler_state; };" in flat
    )
    assert re.search(r"const device tex_slot \*tex \[\[buffer\(\d+\)\]\]", flat)
    assert "tex[k & 1].texture.sample(tex[k & 1].sampler_state," in flat
    assert "array<texture2d<float>" not in flat
    _assert_argument_buffer(tmp_path, metal)


def test_unbounded_index_translates_instead_of_refusing(tmp_path):
    metal = _translate(
        tmp_path,
        _compute(
            "uniform sampler2D tex[];",
            "outp[i] = textureLod(tex[k], vec2(fin[i], 0.5), 0.0).x;",
        ),
    )
    assert "tex[k].texture.sample(tex[k].sampler_state," in _flat(metal)
    _assert_argument_buffer(tmp_path, metal)


def test_program_scope_array_with_nonuniform_index_and_glsl_binding(tmp_path):
    source = textwrap.dedent("""
        shader S {
            layout(binding = 0) uniform sampler2D tex[];
            compute {
                layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
                layout(std430, binding = 0) buffer Data { float v[]; } data;
                void main() {
                    int k = int(data.v[0]);
                    data.v[1] = textureLod(tex[nonuniformEXT(k)], vec2(0.5), 0.0).x;
                }
            }
        }
        """)
    metal = _translate(tmp_path, source)
    flat = _flat(metal)
    # The GLSL binding names a texture unit, so the argument buffer takes a buffer slot the block does not hold.
    data_slot = re.search(r"\*data \[\[buffer\((\d+)\)\]\]", flat).group(1)
    tex_slot = re.search(r"\*tex \[\[buffer\((\d+)\)\]\]", flat).group(1)
    assert data_slot != tex_slot
    assert "nonuniformEXT" not in flat
    _assert_argument_buffer(tmp_path, metal)


def test_separate_texture_array_samples_through_its_sampler(tmp_path):
    metal = _translate(
        tmp_path,
        _compute(
            "texture2D tex[];\nsampler smp;",
            "outp[i] = textureLod(tex[k], smp, vec2(0.5), 0.0).x;",
        ),
    )
    flat = _flat(metal)
    assert "struct tex_slot { texture2d<float> texture; };" in flat
    assert "tex[k].texture.sample(smp," in flat
    _assert_argument_buffer(tmp_path, metal)


def test_hlsl_unbounded_texture_array_keeps_its_register(tmp_path):
    source = textwrap.dedent("""
        StructuredBuffer<float> fin : register(t0);
        RWStructuredBuffer<float> outp : register(u0);
        Texture2D tex[] : register(t1);
        SamplerState smp : register(s0);
        [numthreads(1, 1, 1)]
        void main(uint3 id : SV_DispatchThreadID) {
            uint k = uint(fin[0]);
            outp[id.x] = tex[k].SampleLevel(smp, float2(0.5, 0.5), 0.0).x;
        }
        """)
    path = tmp_path / "shader.hlsl"
    path.write_text(source, encoding="utf-8")
    metal = crosstl.translate(str(path), backend="metal", format_output=False)
    flat = _flat(metal)
    assert "const device tex_slot *tex [[buffer(1)]]" in flat
    assert "tex[k].texture.sample(smp," in flat
    _assert_argument_buffer(tmp_path, metal)


def test_texel_calls_read_the_element_texture(tmp_path):
    metal = _translate(
        tmp_path,
        _compute(
            "uniform isampler2D tex[];",
            "ivec2 size = textureSize(tex[k], 0);\n"
            "outp[i] = float(texelFetch(tex[k], ivec2(0, 0), 0).x + size.x);",
        ),
    )
    flat = _flat(metal)
    assert "struct tex_slot { texture2d<int> texture; sampler sampler_state; };" in flat
    assert "tex[k].texture.read(" in flat
    assert "tex[k].texture.get_width(" in flat
    _assert_argument_buffer(tmp_path, metal)


def test_helper_function_takes_the_argument_buffer(tmp_path):
    source = textwrap.dedent("""
        shader S {
            uniform sampler2D tex[];
            float lookup(int k) { return textureLod(tex[k], vec2(0.5), 0.0).x; }
            compute {
                layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
                buffer float* fin;
                buffer float* outp;
                void main() { outp[0] = lookup(int(fin[0])); }
            }
        }
        """)
    metal = _translate(tmp_path, source)
    flat = _flat(metal)
    assert "float lookup(int k, const device tex_slot *tex)" in flat
    _assert_argument_buffer(tmp_path, metal)


def test_slot_type_avoids_resource_and_helper_parameter_names(tmp_path):
    source = _compute(
        """
        uniform sampler2D tex_slot;
        uniform sampler2D tex[];
        float lookup(int tex_slot2) {
            return textureLod(tex[tex_slot2], vec2(0.5), 0.0).x;
        }
        """,
        "outp[i] = lookup(k) + textureLod(tex_slot, vec2(0.5), 0.0).x;",
    )
    metal = _translate(tmp_path, source)
    flat = _flat(metal)
    assert "struct tex_slot3 {" in flat
    assert "float lookup(int tex_slot2, const device tex_slot3 *tex)" in flat
    assert "texture2d<float> tex_slot [[texture(" in flat
    assert "const device tex_slot3 *tex [[buffer(" in flat
    _assert_argument_buffer(tmp_path, metal)


def test_slot_type_avoids_the_constant_buffer_parameter(tmp_path):
    metal = _translate(
        tmp_path,
        _compute(
            "cbuffer Tex_slot @binding(3) { float gain; }; uniform sampler2D tex[];",
            "outp[i] = gain * textureLod(tex[k], vec2(0.5), 0.0).x;",
        ),
    )
    assert "constant Tex_slot& tex_slot [[buffer(3)]]" in _flat(metal)
    assert "const device tex_slot2 *tex [[buffer(" in _flat(metal)
    _assert_argument_buffer(tmp_path, metal)


def test_slot_type_avoids_a_helper_function_name(tmp_path):
    source = _compute(
        """
        uniform sampler2D tex[];
        float tex_slot(int index) { return textureLod(tex[index], vec2(0.5), 0.0).x; }
        """,
        "outp[i] = tex_slot(k);",
    )
    metal = _translate(tmp_path, source)
    assert "struct tex_slot2 {" in _flat(metal)
    assert "tex_slot(k, tex)" in metal
    _assert_argument_buffer(tmp_path, metal)


def test_fragment_stage_array(tmp_path):
    source = textwrap.dedent("""
        shader S {
            uniform sampler2D tex[];
            uniform int layer;
            fragment {
                vec4 main(vec2 uv @ TEXCOORD0) @ gl_FragColor { return texture(tex[layer], uv); }
            }
        }
        """)
    metal = _translate(tmp_path, source)
    assert "tex[layer].texture.sample(tex[layer].sampler_state, uv)" in _flat(metal)
    _assert_argument_buffer(tmp_path, metal)


@pytest.mark.parametrize(
    ("declaration", "texture"),
    [
        ("uniform samplerCubeArray tex[];", "texturecube_array<float>"),
        ("uniform usampler3D tex[];", "texture3d<uint>"),
        ("uniform sampler2DArray tex[];", "texture2d_array<float>"),
    ],
)
def test_texture_dimensions(tmp_path, declaration, texture):
    metal = _translate(
        tmp_path,
        _compute(declaration, "outp[i] = float(textureSize(tex[k], 0).x);"),
    )
    assert f"struct tex_slot {{ {texture} texture;" in _flat(metal)
    _assert_argument_buffer(tmp_path, metal)


def test_constant_indices_keep_the_implicitly_sized_array(tmp_path):
    metal = _translate(
        tmp_path,
        _compute(
            "uniform sampler2D tex[];",
            "outp[i] = textureLod(tex[1], vec2(0.5), 0.0).x;",
        ),
    )
    flat = _flat(metal)
    assert "array<texture2d<float>, 2> tex [[texture(0)]]" in flat
    assert "tex_slot" not in flat


def test_combined_sampler_index_with_side_effects_is_not_duplicated(tmp_path):
    source = _compute(
        "uniform sampler2D tex[];",
        "int j = 0;\noutp[i] = textureLod(tex[j++], vec2(0.5), 0.0).x;",
    )
    # Sampling the element twice would increment j twice, so the array keeps the sized path, which refuses it.
    with pytest.raises(ResourceArrayIndexUnboundedError):
        _translate(tmp_path, source)


def test_glsl_large_combined_array_binds_one_buffer_of_texture_sampler_pairs(tmp_path):
    path = tmp_path / "lookup.frag"
    path.write_text(
        textwrap.dedent("""
            #version 460
            layout(location = 0) flat in uint idx;
            layout(location = 0) out vec4 value;
            layout(set = 0, binding = 1) uniform sampler2D entries[225];
            void main() { value = texture(entries[idx], vec2(0.5)); }
            """),
        encoding="utf-8",
    )
    metal, codegen = _translate_with_codegen(
        str(path), backend="metal", format_output=False
    )
    flat = _flat(metal)
    assert (
        "struct entries_slot { texture2d<float> texture; sampler sampler_state; };"
        in flat
    )
    assert "entries[input.idx].texture.sample(entries[input.idx].sampler_state," in flat
    assert "[[sampler(" not in flat and "[[texture(" not in flat
    (record,) = codegen.resource_binding_records()
    assert record["name"] == "entries"
    assert record["namespace"] == "buffer" and record["count"] == 1
    assert record["type"] == "StructuredBuffer<entries_slot>"
    assert f"const device entries_slot *entries [[buffer({record['binding']})]]" in flat
    _assert_argument_buffer(tmp_path, metal)


@pytest.mark.parametrize("binding", ["", "layout(set = 1, binding = 2)"])
def test_sixteen_samplers_fit_at_allocated_slot_zero(tmp_path, binding):
    metal = _translate(
        tmp_path,
        _compute(
            f"{binding} uniform sampler2D tex[16];",
            "outp[i] = textureLod(tex[k], vec2(0.5), 0.0).x;",
        ),
    )
    assert "array<sampler, 16> texSampler [[sampler(0)]]" in _flat(metal)
    assert "tex_slot" not in metal


@pytest.mark.parametrize(("size", "binding"), [(16, 1), (1, 16)])
def test_sampler_range_overflows_even_with_constant_index(tmp_path, size, binding):
    metal = _translate(
        tmp_path,
        _compute(
            f"const int N = {size}; layout(binding = {binding}) uniform sampler2D tex[N];",
            "outp[i] = textureLod(tex[0], vec2(0.5), 0.0).x;",
        ),
    )
    assert "tex[0].texture.sample(tex[0].sampler_state," in _flat(metal)
    _assert_argument_buffer(tmp_path, metal)


def test_texel_fetch_uses_only_the_texture_table(tmp_path):
    metal = _translate(
        tmp_path,
        _compute(
            "uniform sampler2D tex[128];",
            "outp[i] = texelFetch(tex[k], ivec2(0), 0).x;",
        ),
    )
    assert "array<texture2d<float>, 128> tex [[texture(0)]]" in _flat(metal)
    assert "[[sampler(" not in metal and "tex_slot" not in metal


def test_separate_textures_overflow_without_moving_the_sampler(tmp_path):
    metal = _translate(
        tmp_path,
        _compute(
            "texture2D tex[129]; sampler state;",
            "outp[i] = textureLod(tex[k], state, vec2(0.5), 0.0).x;",
        ),
    )
    flat = _flat(metal)
    assert "struct tex_slot { texture2d<float> texture; };" in flat
    assert "sampler state [[sampler(0)]]" in flat
    assert "tex[k].texture.sample(state," in flat
    _assert_argument_buffer(tmp_path, metal)


def test_separate_sampler_array_keeps_the_direct_texture_table(tmp_path):
    metal = _translate(
        tmp_path,
        _compute(
            "texture2D tex[17]; sampler states[17];",
            "outp[i] = textureLod(tex[k], states[k], vec2(0.5), 0.0).x;",
        ),
    )
    flat = _flat(metal)
    assert "array<texture2d<float>, 17> tex [[texture(0)]]" in flat
    assert "struct states_slot { sampler sampler_state; };" in flat
    assert "tex[k].sample(states[k].sampler_state," in flat
    _air(tmp_path, metal)


def test_oversized_combined_array_refuses_an_index_with_side_effects(tmp_path):
    source = _compute(
        "uniform sampler2D tex[17];",
        "outp[i] = textureLod(tex[k++], vec2(0.5), 0.0).x;",
    )
    with pytest.raises(
        MetalRefusal, match="array 'tex' needs sampler slots 0 through 16"
    ):
        _translate(tmp_path, source)
