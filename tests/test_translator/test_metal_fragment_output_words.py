"""MSL exports stencil and coverage as scalar uint even for signed or array parameters."""

import pytest

import crosstl
from crosstl.translator.refusals import MetalRefusal
from tests.metal_compute_dispatch import compile_metal_library


def _metal(tmp_path, declaration, target):
    path = tmp_path / "fragment.cgl"
    path.write_text(f"""
        shader Probe {{
            fragment {{
                void main(vec2 uv @location(0), out vec4 color @gl_FragColor,
                          out {declaration}) {{
                    color = vec4(uv, 0.0, 1.0);
                    {target} = 1;
                    if (uv.x < 0.5) {{
                        return;
                    }}
                    {target} = 2;
                }}
            }}
        }}
        """)
    return crosstl.translate(str(path), backend="metal", format_output=False)


@pytest.mark.parametrize(
    "declaration, target, local, attribute, value",
    [
        (
            "uint mask[1] @gl_SampleMask",
            "mask[0]",
            "uint mask[1] = {};",
            "sample_mask",
            "mask[0]",
        ),
        (
            "int mask[1] @gl_SampleMask",
            "mask[0]",
            "int mask[1] = {};",
            "sample_mask",
            "uint(mask[0])",
        ),
        (
            "int mask @gl_SampleMask",
            "mask",
            "int mask = int(0);",
            "sample_mask",
            "uint(mask)",
        ),
        (
            "uint mask @gl_SampleMask",
            "mask",
            "uint mask = uint(0);",
            "sample_mask",
            "mask",
        ),
        (
            "int stencil @gl_FragStencilRefEXT",
            "stencil",
            "int stencil = int(0);",
            "stencil",
            "uint(stencil)",
        ),
        (
            "uint stencil @gl_FragStencilRefEXT",
            "stencil",
            "uint stencil = uint(0);",
            "stencil",
            "stencil",
        ),
    ],
)
def test_fragment_word_is_exported_at_both_exits(
    tmp_path, declaration, target, local, attribute, value
):
    code = _metal(tmp_path, declaration, target)
    name = target.split("[")[0]
    assert f"uint {name} [[{attribute}]];" in code
    assert local in code
    assert code.count(f"_crossglOutput.{name} = {value};") == 2, code
    assert "float4 color [[color(0)]];" in code


@pytest.mark.parametrize(
    "declaration, target",
    [
        ("uint mask[2] @gl_SampleMask", "mask[0]"),
        ("float mask @gl_SampleMask", "mask"),
        ("int stencil[1] @gl_FragStencilRefEXT", "stencil[0]"),
    ],
)
def test_fragment_word_never_truncates_an_unsupported_output(
    tmp_path, declaration, target
):
    with pytest.raises(MetalRefusal, match="one 32-bit integer word"):
        _metal(tmp_path, declaration, target)


@pytest.mark.parametrize(
    "declaration, target",
    [
        ("uint mask[1] @gl_SampleMask", "mask[0]"),
        ("int stencil @gl_FragStencilRefEXT", "stencil"),
    ],
)
def test_fragment_word_compiles_with_metal(tmp_path, declaration, target):
    code = _metal(tmp_path, declaration, target)
    compile_metal_library(
        code, tmp_path, "CROSSTL_REQUIRE_METAL_FRAGMENT_OUTPUT_WORDS_COMPILE"
    )
