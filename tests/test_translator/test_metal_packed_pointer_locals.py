"""Local pointers into buffers of packed vectors keep the packed type in Metal output."""

import pytest

import crosstl
from crosstl.translator.refusals import MetalRefusal

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"


def _translate(tmp_path, body, before="", target="metal"):
    source = tmp_path / "shader.metal"
    source.write_text(
        f"{HEADER}{before}kernel void run(device packed_float3* o [[buffer(0)]], "
        "const device packed_float3* s [[buffer(1)]], device float3* w [[buffer(2)]], "
        f"uint i [[thread_position_in_grid]]) {{\n{body}\n}}\n",
        encoding="utf-8",
    )
    return crosstl.translate(str(source), target, format_output=False)


@pytest.mark.parametrize(
    "statements, expected",
    [
        (
            "const device packed_float3* q = s + 2; o[i] = q[i];",
            "const device packed_float3* q = s + 2;",
        ),
        (
            "device packed_float3* q; q = o + i; *q = s[0];",
            "device packed_float3* q;",
        ),
        (
            "device packed_float3* p = o; device packed_float3* q = p + 1; q->x = 1.0f;",
            "device packed_float3* q = p + 1;",
        ),
        (
            "const device packed_float3* q = i > 3 ? s + 2 : &s[i]; o[i] = q[0];",
            "const device packed_float3* q = i > 3 ? s + 2 : &s[i];",
        ),
        ("device float3* q = w + 1; *q = s[i];", "device float3* q = w + 1;"),
        ("device float* q = (device float*)o; q[i] = 1.0f;", "device float* q ="),
    ],
)
def test_local_pointer_has_the_type_of_its_buffer(tmp_path, statements, expected):
    assert expected in _translate(tmp_path, statements)


def test_pointer_parameter_of_a_helper(tmp_path):
    output = _translate(
        tmp_path,
        "o[i] = second(s);",
        "float3 second(const device packed_float3* p) { const device packed_float3* q = p + 1; return *q; }\n",
    )
    assert "const device packed_float3* q = p + 1;" in output


@pytest.mark.parametrize("other", ["b", "b + 1", "first"])
def test_pointer_to_both_strides_is_refused(tmp_path, other):
    source = """
shader main {
    compute {
        void main(@buffer_layout(hlsl_structured) RWStructuredBuffer<vec3> a @buffer(0),
                  @buffer_layout(metal) RWStructuredBuffer<vec3> b @buffer(1),
                  uint3 id @gl_GlobalInvocationID) {
            device vec3* first = b + 1;
            device vec3* q = a + 1;
            q = OTHER;
            q[0] = vec3(1.0);
        }
    }
}
"""
    path = tmp_path / "shader.cgl"
    path.write_text(source.replace("OTHER", other), encoding="utf-8")
    with pytest.raises(MetalRefusal, match="another stride"):
        crosstl.translate(str(path), "metal", format_output=False)
