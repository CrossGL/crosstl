"""The work for an expression grows with its size, not by a factor with every level of nesting.

A call is typed from its arguments and written from them. Asking twice at each level doubles the work with every level:
integer arithmetic that naga writes for Metal, ten bit casts deep, took OpenGL output 20 seconds.
"""

import sys

import pytest

import crosstl

_SOURCE = """#include <metal_stdlib>
using namespace metal;
struct P {{ float a; float b; float sum() const {{ return a + b; }} }};
template <typename T> T thrice(T a) {{ return a * 3; }}
kernel void run(device const float* in [[buffer(0)]], device float* out [[buffer(1)]]) {{
  float x = in[0]; float y = in[1]; float t[4] = {{ x, y, 1.0f, 2.0f }};
  out[0] = {expression};
}}
"""
# Each writes a float around another one.
FORMS = {
    "bit casts": "as_type<float>(as_type<uint>({}) ^ 1u)",
    "clamp": "clamp({}, y, 9.0f)",
    "select": "select({}, y, y > 3.0f)",
    "conditional": "(y > 3.0f ? {} : y)",
    "conversion": "float(half({}))",
    "matrix": "(float2x2({}, y, y, y) * float2(y)).x",
    "member": "float2({}, y).x",
    "method": "P{{{}, y}}.sum()",
    "subscript": "t[int({}) & 3]",
    "template": "thrice({})",
}


def _calls(tmp_path, form, target, depth):
    """How many Python functions the translation of ``form``, ``depth`` times in itself, calls."""
    expression = "x"
    for _ in range(depth):
        expression = form.replace("{{", "\0").replace("{}", expression)
        expression = expression.replace("\0", "{").replace("}}", "}")
    path = tmp_path / "nested.metal"
    path.write_text(_SOURCE.format(expression=expression))
    count = 0

    def profile(_frame, event, _argument):
        nonlocal count
        count += event == "call"

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        crosstl.translate(str(path), backend=target, format_output=False)
    finally:
        sys.setprofile(previous)
    return count


@pytest.mark.parametrize(
    "target", ["directx", "metal", "opengl", "slang", "vulkan", "wgsl"]
)
@pytest.mark.parametrize("form", FORMS)
def test_twice_the_depth_is_not_four_times_the_work(tmp_path, form, target):
    _calls(tmp_path, FORMS[form], target, 1)  # fills the caches
    shallow, deep = (_calls(tmp_path, FORMS[form], target, n) for n in (6, 12))
    assert deep < 4 * shallow
