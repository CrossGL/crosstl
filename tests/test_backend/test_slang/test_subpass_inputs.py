"""Vulkan's input attachments in Slang and HLSL, ``SubpassInput<T>``, and in the targets that read a texture instead."""

import pytest

import crosstl

SLANG = """
[[vk::input_attachment_index(0)]] SubpassInput<float> depth;
[[vk::input_attachment_index(1)]] SubpassInputMS<uint2> ids;
[[vk::input_attachment_index(2)]] SubpassInput color;
float twice(SubpassInput<float> x) { return x.SubpassLoad() * 2; }
[shader("fragment")] float4 main() : SV_Target {
    uint2 id = ids.SubpassLoad(1);
    float d = depth.SubpassLoad();
    return float4(twice(depth), d, id) + color.SubpassLoad();
}
"""


def _translate(tmp_path, target, suffix=".slang"):
    path = tmp_path / f"program{suffix}"
    source = SLANG if suffix == ".slang" else SLANG.replace('[shader("fragment")] ', "")
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("suffix", [".slang", ".hlsl"])
def test_reads_have_the_components_of_the_element(tmp_path, suffix):
    code = _translate(tmp_path, "cgl", suffix)
    for written in (
        "usubpassInputMS ids",
        "subpassLoad(ids, 1).xy;",
        "= subpassLoad(depth).x;",
        "return subpassLoad(x).x * 2;",
        "+ subpassLoad(color);",
    ):
        assert written in code


def test_slang_writes_subpass_inputs(tmp_path):
    code = _translate(tmp_path, "slang")
    assert "[[vk::input_attachment_index(1)]]" in code
    assert "SubpassInputMS<uint4> ids" in code
    assert "ids.SubpassLoad(1).xy" in code


def test_spirv_declares_input_attachments(tmp_path):
    code = _translate(tmp_path, "vulkan")
    assert code.count("InputAttachmentIndex") == 3
    assert "SubpassData 0 0 1 2 Unknown" in code


def test_wgsl_reads_a_texture_at_the_pixel(tmp_path):
    code = _translate(tmp_path, "wgsl")
    assert "textureLoad(ids, vec2<i32>(cgl_FragCoord.xy), 1).xy" in code
    assert "InputAttachment" not in code
