"""MSL section 6.16: the ``half`` forms of the normalized packing functions."""

import pytest

import crosstl

FORMS = ["unorm4x8", "snorm4x8", "unorm2x16", "snorm2x16"]


@pytest.mark.parametrize("target", ["metal", "directx", "opengl"])
@pytest.mark.parametrize("form", FORMS)
def test_half_forms_are_the_float_functions(tmp_path, form, target):
    vector = "half4" if form.endswith("4x8") else "half2"
    path = tmp_path / "kernel.metal"
    path.write_text(
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void run(device uint* w [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
        f"    {vector} h = unpack_{form}_to_half(w[i]);\n"
        f"    w[i] = pack_half_to_{form}(h * 0.5h);\n"
        "}\n",
        encoding="utf-8",
    )
    text = crosstl.translate(str(path), target, format_output=False)
    # Apple's GPUs round the subnormal 16-bit components their own way, so those calls stay the library's.
    unpacked = "half" if form.endswith("2x16") else "float"
    expected = {
        "metal": [f"unpack_{form}_to_{unpacked}(", f"pack_float_to_{form}("],
        "directx": [f"unpack{form.capitalize()}(", f"_pack{form.capitalize()}("],
        "opengl": [f"unpack{form.capitalize()}(", f" pack{form.capitalize()}("],
    }
    assert all(name in text for name in expected[target])


def test_a_function_of_the_program_keeps_its_name(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text(
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "half4 unpack_unorm4x8_to_half(uint v) { return half4(half(v)); }\n"
        "kernel void run(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
        "    o[i] = unpack_unorm4x8_to_half(i).x;\n"
        "}\n",
        encoding="utf-8",
    )
    text = crosstl.translate(str(path), "directx", format_output=False)
    assert "unpackUnorm4x8" not in text


USES = """#include <metal_stdlib>
using namespace metal;
template <typename T> T twice(T v) { return v + v; }
half pick(half2 v) { return v.x; }
kernel void run(device uint* a [[buffer(0)]], device half2* o [[buffer(1)]], device float2* p [[buffer(2)]],
                uint i [[thread_position_in_grid]]) {
    auto v = metal::unpack_unorm2x16_to_half(a[i]) * 0.5h;
    o[i] = v + unpack_snorm2x16_to_half(a[i]).yx;
    p[i] = float2(twice(unpack_unorm2x16_to_half(a[i] >> 1))) * pick(unpack_snorm2x16_to_half(3u));
    a[i] = twice(pack_float_to_unorm2x16(p[i]));
}
"""


@pytest.mark.parametrize(
    "target", ["metal", "directx", "opengl", "vulkan", "wgsl", "slang", "cuda"]
)
def test_results_of_packing_functions_have_a_type(tmp_path, target):
    path = tmp_path / "kernel.metal"
    path.write_text(USES, encoding="utf-8")
    text = crosstl.translate(str(path), target, format_output=False)
    if target == "metal":
        assert "half2 v = (unpack_unorm2x16_to_half(" in text.replace(
            "= unpack", "= (unpack"
        )
        assert "twice_half2" in text and "twice_uint" in text
    else:
        assert "_to_half" not in text


@pytest.mark.parametrize("target", ["metal", "directx"])
def test_glsl_conversions_stay_conversions(tmp_path, target):
    path = tmp_path / "kernel.comp"
    path.write_text(
        "#version 450\n#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require\n"
        "layout(local_size_x = 1) in;\n"
        "layout(std430, binding = 0) buffer A { uint a[]; };\n"
        "void main() {\n"
        "    f16vec2 h = f16vec2(unpackUnorm2x16(a[0]));\n"
        "    a[1] = packUnorm2x16(vec2(h));\n"
        "}\n",
        encoding="utf-8",
    )
    text = crosstl.translate(str(path), target, format_output=False)
    assert "_to_half" not in text
