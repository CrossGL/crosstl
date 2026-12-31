"""Subgroup operations on bool values in the targets whose operations take integers."""

import pytest

import crosstl
from tools.coverage import validators

SOURCE = """#version 450
#extension GL_KHR_shader_subgroup_arithmetic : enable
layout(local_size_x = 1) in;
layout(binding = 0) buffer B { uint o[]; };
void main() {
    bool b = o[0] > 2u;
    bvec3 v = bvec3(b, !b, true);
    o[1] = uint(subgroupAnd(b));
    o[2] = uint(all(subgroupOr(v)));
    o[3] = uint(subgroupXor(b)) + subgroupXor(o[0]);
}
"""


@pytest.mark.parametrize("target", ["cuda", "hip", "metal", "slang", "wgsl"])
def test_logical_operations_are_valid(tmp_path, target):
    path = tmp_path / "waves.comp"
    path.write_text(SOURCE, encoding="utf-8")
    code = crosstl.translate(str(path), target)
    if target == "slang":
        assert "WaveActiveBitXor(uint(b)) != 0u" in code
        assert "WaveActiveBitXor(b_2" in code
    if not validators.missing(target):
        result = validators.validate(target, code, "compute")
        assert result.accepted, result.log + code
