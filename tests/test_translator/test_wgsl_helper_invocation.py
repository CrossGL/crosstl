"""WGSL output refuses a read of ``gl_HelperInvocation``, which no WGSL built-in value delivers.

GLSL ``gl_HelperInvocation``, MSL ``quad_is_helper_thread()`` and HLSL or Slang ``IsHelperLane()`` all reach CrossGL
as ``gl_HelperInvocation``. WGSL has no built-in value for it (WGSL section 13.3.1, "Built-in Values"), and the
generator wrote the name verbatim, in the entry point and in helper functions, which naga rejects ("no definition
in scope"). A variable the shader declares under that name is still an ordinary variable.
"""

from __future__ import annotations

import pytest

import crosstl
from crosstl.translator.refusals import WGSLRefusal

HELPER_READS = """
shader Helper {
    struct FragmentInput {
        vec4 position @ gl_FragCoord;
    };
    fragment {
        float shade(float x) {
            return gl_HelperInvocation ? 0.0 : x;
        }
        vec4 main(FragmentInput i) @ gl_FragColor {
            float a = gl_HelperInvocation ? 1.0 : 0.0;
            return vec4(shade(i.position.x), a, 0.0, 1.0);
        }
    }
}
"""

METAL_HELPER_THREAD = """
#include <metal_stdlib>
using namespace metal;
fragment float4 frag(float4 p [[position]]) {
    return float4(quad_is_helper_thread() ? 1.0 : 0.0, p.x, 0.0, 1.0);
}
"""


def _translate(tmp_path, source, suffix="cgl"):
    path = tmp_path / f"shader.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="wgsl", format_output=False)


@pytest.mark.parametrize(
    "source",
    [
        HELPER_READS,
        HELPER_READS.replace("return gl_HelperInvocation ? 0.0 : x;", "return x;"),
        HELPER_READS.replace(
            "float a = gl_HelperInvocation ? 1.0 : 0.0;", "float a = 1.0;"
        ),
    ],
    ids=["entry-and-helper", "entry", "helper"],
)
def test_a_helper_invocation_read_is_refused(tmp_path, source):
    with pytest.raises(WGSLRefusal, match="gl_HelperInvocation"):
        _translate(tmp_path, source)


def test_metal_quad_is_helper_thread_is_refused(tmp_path):
    with pytest.raises(WGSLRefusal, match="helper invocation"):
        _translate(tmp_path, METAL_HELPER_THREAD, "metal")


def test_a_declared_variable_of_that_name_is_kept(tmp_path):
    source = """
shader Local {
    fragment {
        vec4 main(vec4 p @ gl_FragCoord) @ gl_FragColor {
            bool gl_HelperInvocation = p.x > 0.5;
            return vec4(gl_HelperInvocation ? 1.0 : 0.0, 0.0, 0.0, 1.0);
        }
    }
}
"""
    code = _translate(tmp_path, source)
    assert "var gl_HelperInvocation: bool = (p.x > 0.5);" in code
    assert "select(0.0, 1.0, gl_HelperInvocation)" in code
