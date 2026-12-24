"""``(S[2])0``, the zero-filled array of a declared structure."""

import crosstl

SOURCE = """struct S { float x; int y; };
RWStructuredBuffer<float> outp;
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    S a[2] = (S[2])0;
    float values[2] = {1.0, 2.0};
    outp[tid.x] = a[1].x + (values[1]) + (values[0]) * 2.0;
}
"""


def _translate(tmp_path, target):
    source = tmp_path / "zero.slang"
    source.write_text(SOURCE, encoding="utf-8")
    return crosstl.translate(str(source), backend=target)


def test_cast_of_zero_to_a_structure_array(tmp_path):
    output = _translate(tmp_path, "cgl")
    assert "S[2](0)" in output
    # A parenthesized index expression stays one.
    assert "values[1]" in output and "values[0]" in output


def test_every_member_is_zero(tmp_path):
    output = _translate(tmp_path, "wgsl")
    assert output.count("S(f32(0), i32(0))") == 2
