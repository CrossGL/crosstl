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
    expected = {
        "metal": [f"unpack_{form}_to_float", f"pack_float_to_{form}"],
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
