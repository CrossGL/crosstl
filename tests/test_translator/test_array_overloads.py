"""Overloaded functions whose parameters differ only in the length or the elements of an array.

``bits(bool[2](x, x))`` beside ``bits(bool m[3])`` called the function for three elements in WGSL. SPIR-V, OpenGL and
HLSL output refused it, because the importers write such an argument as a list ``{x, x}`` without a type.
"""

from __future__ import annotations

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

FUNCTIONS = """
struct S { float a[2]; float b[3]; };
@float bits(bool m[3]) { return float(m[0]) + 3.0; }
@float bits(bool m[2]) { return float(m[1]) + 5.0; }
@float size(float m[3], int k) { return m[2] + float(k); }
@float size(float m[2], int k) { return m[1] * float(k); }
@float kind(float m[2]) { return m[1] + 10.0; }
@float kind(int m[2]) { return float(m[1]) + 20.0; }
@float kind(float2 m[2]) { return m[1].y + 30.0; }
@float kind(float m[2][2]) { return m[1][0] + 40.0; }
@void put(inout float m[3]) { m[1] = 7.0; }
@void put(inout float m[2]) { m[1] = 8.0; }
"""
BODY = """
  bool x = n[0] > 1;
  int i = n[0];
  float2 v = float2(1.0, 6.0);
  S s;
  s.a[0] = 1.0; s.a[1] = 4.0; s.b[0] = 2.0; s.b[1] = 3.0; s.b[2] = 9.0;
  bool two[2] = LIST(bool, 2)(x, x) END;
  bool three[3] = LIST(bool, 3)(x, x, x) END;
  int whole[2] = LIST(int, 2)(i, i + 1) END;
  float2 pairs[2] = LIST(float2, 2)(v, v) END;
  float nested[2][2];
  nested[0][0] = 1.0; nested[0][1] = 2.0; nested[1][0] = 3.0; nested[1][1] = 4.0;
  o[0] = bits(three); o[1] = bits(two);
  o[2] = size(s.b, i); o[3] = size(s.a, i);
  o[4] = kind(s.a); o[5] = kind(whole); o[6] = kind(pairs); o[7] = kind(nested);
  put(s.a); put(s.b);
  o[8] = s.a[1]; o[9] = s.b[1];
"""
LISTS = """
  o[10] = bits(bool[3](x, x, x)); o[11] = bits(bool[2](x, x));
  o[12] = size(float[](1.0, 2.0, 5.0), i); o[13] = size(float[2](1.0, v.y), i);
  o[14] = kind(int[2](i, i)); o[15] = kind(vec2[2](v, v));
"""
EXPECTED = [4.0, 6.0, 12.0, 12.0, 14.0, 24.0, 36.0, 43.0, 8.0, 7.0]
LISTED = [4.0, 6.0, 8.0, 18.0, 23.0, 36.0]


def _source(entry, function="", reference=None, lists=False, body=BODY):
    text = FUNCTIONS + entry + body + (LISTS if lists else "") + "}\n"
    if reference:
        for count in "23":
            text = text.replace(f"inout float m[{count}]", reference.format(count))
    text = text.replace("@", function)
    if lists:
        text = text.replace("float2", "vec2").replace("LIST(", "").replace(" END", "")
        for kind in ("bool", "int", "vec2"):
            for count in "23":
                text = text.replace(f"{kind}, {count})", f"{kind}[{count}]")
        return text
    for kind in ("bool", "int", "float2"):
        for count in "23":
            text = text.replace(f"LIST({kind}, {count})(", "{ ")
    return text.replace(") END", " }")


HLSL = (
    "RWStructuredBuffer<int> n : register(u0);\n"
    "RWStructuredBuffer<float> o : register(u1);\n"
)
SOURCES = {
    ".comp": _source(
        "layout(std430, binding = 0) buffer N { int n[]; };\n"
        "layout(std430, binding = 1) buffer O { float o[]; };\nvoid main() {",
        lists=True,
    ),
    ".hlsl": HLSL + _source("[numthreads(1, 1, 1)] void k() {"),
    ".slang": HLSL + _source('[shader("compute")] [numthreads(1, 1, 1)] void k() {'),
    ".metal": (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        + _source(
            "kernel void k(device int* n [[buffer(0)]], device float* o [[buffer(1)]]) {",
            reference="thread float (&m)[{}]",
        )
    ),
}
SOURCES[".comp"] = "#version 450\nlayout(local_size_x = 1) in;\n" + SOURCES[".comp"]


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
@pytest.mark.parametrize("suffix", sorted(SOURCES))
def test_the_array_chooses_the_overload(tmp_path, suffix, target):
    expected = EXPECTED + (LISTED if suffix == ".comp" else [])
    result = kernel_values(
        tmp_path,
        SOURCES[suffix],
        target,
        [("i", [3]), ("f", [0.0] * len(expected))],
        1,
        suffix=suffix,
        **(
            {"source_options": {"threadgroup_size": [1, 1, 1]}}
            if suffix == ".metal"
            else {}
        ),
    )
    assert result[1] == expected


@pytest.mark.parametrize("target", ["metal", "cuda", "hip", "mojo"])
def test_compilers_that_see_pointers_get_a_name_for_each_overload(tmp_path, target):
    path = tmp_path / "k.comp"
    path.write_text(SOURCES[".comp"])
    text = crosstl.translate(str(path), backend=target, format_output=False)
    defined = re.findall(r"(bits\w*)\((?:bool m|m:)", text)
    assert defined == ["bits", "bits_2"]
