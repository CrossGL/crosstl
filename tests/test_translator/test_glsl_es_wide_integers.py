"""64-bit integers of GLSL and SPIR-V programs in GLSL ES and WebGL output, which have no type for them."""

from __future__ import annotations

import pytest

import crosstl
from tools.coverage import validators

SWITCH = """#version 450
#extension EXTENSION : require
layout(location = 0) flat in uint a;
layout(location = 0) out vec4 color;
void main() {
    uint64_t wide = uint64_t(a) << 33;
    color = vec4(0);
    switch (wide) {
    case 0ul: color.x = 1.0; break;
    case 8589934592ul: color.x = 2.0; break;
    default: color.x = 3.0;
    }
}
"""


def _translate(tmp_path, name, source, target):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def _accepted(target, code, stage):
    if validators.available(target):
        verdict = validators.validate(target, code, stage)
        assert verdict.accepted, verdict.log + code


@pytest.mark.parametrize("target", ("gles", "webgl"))
@pytest.mark.parametrize(
    "extension",
    ("GL_ARB_gpu_shader_int64", "GL_EXT_shader_explicit_arithmetic_types_int64"),
)
def test_a_switch_of_a_glsl_program_takes_its_value_as_words(
    tmp_path, target, extension
):
    source = SWITCH.replace("EXTENSION", extension)
    code = _translate(tmp_path, "in.frag", source, target)
    assert extension not in code and "int64" not in code
    assert "cgl_wide_eq(cgl_selector, uvec2(0u, 2u)) ? 1 : -1" in code
    _accepted(target, code, "fragment")


@pytest.mark.parametrize("target", ("gles", "wgsl"))
def test_a_label_past_the_range_of_an_int_has_the_type_of_the_selector(
    tmp_path, target
):
    """The value 4294967295 alone has 64 bits in CrossGL; the selector has 32."""
    source = """shader Labels {
    @binding(0) RWStructuredBuffer<uint> values;
    compute {
        void main() {
            uint u = values[0];
            switch (u) {
                case 7: { values[1] = 1u; break; }
                case 4294967295: { values[1] = 2u; break; }
                default: { values[1] = 3u; break; }
            }
        }
    }
}
"""
    code = _translate(tmp_path, "in.cgl", source, target)
    assert "case 4294967295u" in code
    _accepted(target, code, "compute")


def test_the_clock_of_desktop_glsl_is_refused(tmp_path):
    source = "__global__ void k(long long* out) { out[0] = clock(); }"
    with pytest.raises(ValueError, match="clock2x32ARB"):
        _translate(tmp_path, "in.cu", source, "gles")
