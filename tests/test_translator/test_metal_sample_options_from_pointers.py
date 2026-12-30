"""Bias and level of a texture sample that are read through a pointer."""

import crosstl
from tests.metal_compiler import compile_where_available

SOURCE = """
#include <metal_stdlib>
using namespace metal;
fragment float4 shade(const device float* v [[buffer(0)]], texture2d<float> t [[texture(0)]],
                      sampler s [[sampler(0)]]) {
  return t.sample(s, float2(*(v + 0U), *(v + 1U)), bias(*(v + 2U)))
       + t.sample(s, float2(0.5), level(*v)) + t.sample(s, float2(0.5), level(v[3]));
}
"""


def test_a_value_behind_a_pointer_has_the_type_of_the_element(tmp_path):
    path = tmp_path / "shade.metal"
    path.write_text(SOURCE, encoding="utf-8")

    metal = crosstl.translate(str(path), "metal", format_output=False)

    compile_where_available(tmp_path, metal)
    text = metal.replace(" ", "").replace("(0U)", "0U")
    assert text.count("bias(*(v+2") == 1
    assert text.count("level(*v)") == 1
    assert text.count("level(v[3])") == 1
