"""Arrays in buffer blocks that specialization constants size."""

import re

import pytest

import crosstl
from tools.coverage import validators

SOURCE = """#version 450
layout(local_size_x = 1) in;
layout(constant_id = 0) const int N = 4;
const int M = N * 2;
layout(binding = 0) buffer B { uint n; float a[N]; };
layout(binding = 2) buffer C { mat2 c[M]; };
layout(binding = 3) readonly buffer D { vec3 d[N][3]; } dd;
void main() {
    for (int i = 0; i < N; i++) a[i] += c[i][1].x * dd.d[i][1].z + float(a.length() + dd.d.length());
}
"""

TWO = """#version 450
layout(local_size_x = 1) in;
layout(constant_id = 0) const int N = 4;
layout(binding = 0) buffer B { float a[N]; float b[N]; };
void main() { a[0] = b[N - 1]; }
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "sized.comp"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), target)
    if not validators.missing(target):
        result = validators.validate(target, code, "compute")
        assert result.accepted, result.log + code
    return code


@pytest.mark.parametrize("target", ["spirv", "wgsl"])
def test_a_block_may_end_in_an_array_the_host_sizes(tmp_path, target):
    code = _translate(tmp_path, SOURCE, target)
    if target == "wgsl":
        assert "a: array<f32>," in code
        assert "c: array<mat2x2<f32>>," in code
        assert "f32((i32(N) + i32(N)))" in code


def test_members_behind_such_an_array_keep_their_default_offsets(tmp_path):
    code = _translate(tmp_path, TWO, "spirv")
    assert re.search(r"OpMemberDecorate %\w+ 1 Offset 16", code)
    with pytest.raises(Exception, match="follows a specialization constant"):
        _translate(tmp_path, TWO, "wgsl")
