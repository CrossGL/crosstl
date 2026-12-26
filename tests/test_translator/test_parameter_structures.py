"""Structures that a kernel reads through a pointer, ``params->count``, where the target lays them out differently."""

import pytest

import crosstl
from tools.coverage import validators

SOURCE = """
typedef struct { float h, mass; int3 grid; float dt; } params_t;
__kernel void step(__global float* o, __constant params_t* p) {
    float t = o[1] * p->dt;
    o[0] = t + p->mass + (p + 0)->grid.y + pown(p->h, 3);
    { float p = o[2]; o[3] = p * 2.0f; }
}
"""


@pytest.mark.parametrize("target", ["cuda", "hip", "opencl", "metal", "mojo", "wgsl"])
def test_members_are_read_through_the_pointer(tmp_path, target):
    path = tmp_path / "step.cl"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend=target)
    assert "p->" not in code or target == "metal"
    if target == "metal" or validators.missing(target):
        return
    result = validators.validate(target, code, "compute")
    assert result.accepted, result.log
