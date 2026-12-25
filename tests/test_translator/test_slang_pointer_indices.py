"""Slang pointers, which name no address space, as indices in GLSL, HLSL and Metal output."""

import pytest

import crosstl
from tools.coverage import validators

SOURCE = """
RWStructuredBuffer<float> values;
void bump(float* p) { *p += 1.0f; }
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    float local = 2.0f;
    float* l = &local;
    *l = 3.0f;
    float* p = &values[id.x];
    for (int k = 0; k < 4; k++) { *p = local; p++; }
    float* q = p - 2;
    q[1] = *(q + 1) * 4.0f;
    bump(q);
}
"""


@pytest.mark.parametrize("target", ["opengl", "gles", "directx", "metal"])
def test_pointers_into_buffers_and_locals(tmp_path, target):
    path = tmp_path / "pointers.slang"
    path.write_text(SOURCE, encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "values[uint(p)] = local_;" in code
    assert "values[uint(p)] += 1.0;" in code
    assert "int q = " in code
    language = {"opengl": "glsl", "directx": "hlsl"}.get(target, target)
    if validators.available(language):
        verdict = validators.validate(language, code, "compute")
        assert verdict.accepted, verdict.log
