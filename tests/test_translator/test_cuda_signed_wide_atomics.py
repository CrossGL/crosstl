"""64-bit signed atomics in CUDA and HIP, whose functions take ``unsigned long long`` for all but min and max."""

import pytest

from crosstl import translate

SOURCE = """
RWStructuredBuffer<int64_t> s;
[numthreads(4, 1, 1)] void main(uint3 i : SV_DispatchThreadID) {
    int64_t o;
    InterlockedExchange(s[i.x], (int64_t)-3, o);
    InterlockedCompareExchange(s[1], o, (int64_t)2, o);
    InterlockedMax(s[2], o);
}
"""


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_signed_wide_atomics_convert_their_values(tmp_path, target):
    path = tmp_path / "shader.hlsl"
    path.write_text(SOURCE, encoding="utf-8")
    code = " ".join(translate(str(path), backend=target, format_output=False).split())

    assert "atomicExch(reinterpret_cast<unsigned long long*>(object)" in code
    assert "o = cgl_atomicExch_int64(reinterpret_cast<long long*>(&s[" in code
    assert "o = cgl_atomicCAS_int64(reinterpret_cast<long long*>(&s[1])" in code
    assert "atomicMax(reinterpret_cast<long long*>(&s[2])" in code
