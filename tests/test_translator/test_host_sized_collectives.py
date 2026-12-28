"""Reductions and scans over a workgroup whose size the host chooses, as OpenCL C kernels leave it to do."""

import itertools
import re

import pytest

import crosstl
from crosstl.translator.semantics.workgroup_collectives import WorkgroupCollectiveError
from tests.kernel_value_helpers import VALUE_TARGETS, run_code
from tools.coverage import validators

SOURCE = """int highest(int x) { return work_group_scan_inclusive_max(x); }
kernel void k(global int* o) {
    int i = get_global_id(0), v = (i * 37) % 101 - 50, n = 256;
    o[i] = work_group_reduce_add(v);
    o[n + i] = work_group_scan_exclusive_add(v);
    o[2 * n + i] = highest(v);
    o[3 * n + i] = work_group_any(v == 50);
    o[4 * n + i] = work_group_broadcast(v, get_local_size(0) - 1);
    o[5 * n + i] = work_group_reduce_min(v);
}"""


def translate(tmp_path, target):
    path = tmp_path / "k.cl"
    path.write_text(SOURCE)
    return crosstl.translate(str(path), backend=target)


def expected(size, groups):
    rows = [[] for _ in range(6)]
    for group in range(groups):
        values = [(i * 37) % 101 - 50 for i in range(group * size, (group + 1) * size)]
        rows[0] += [sum(values)] * size
        rows[1] += [0, *itertools.accumulate(values[:-1])]
        rows[2] += itertools.accumulate(values, max)
        rows[3] += [int(50 in values)] * size
        rows[4] += [values[-1]] * size
        rows[5] += [min(values)] * size
    return rows


def sized(code, target, size):
    """``code`` with the size that a pipeline gives it."""
    if target == "vulkan":
        # Without SPIRV-Tools the identifiers are numbers.
        (name,) = re.findall(r"OpDecorate (%\w+) SpecId 0\b", code)
        code, count = re.subn(
            rf"({name} = OpSpecConstant %\w+) 1\b", rf"\1 {size}", code
        )
        assert count == 1
        return code
    if target == "wgsl":
        for name, value in (("x", size), ("y", 1), ("z", 1)):
            declared = f"override crossgl_workgroup_size_{name}: u32"
            assert declared in code
            code = code.replace(declared, f"{declared} = {value}")
        return code
    lines = zip("XYZ", (size, 1, 1))
    return "".join(f"#define CROSSGL_WORKGROUP_SIZE_{n} {v}\n" for n, v in lines) + code


@pytest.mark.parametrize("target", ["vulkan", "directx", "wgsl"])
@pytest.mark.parametrize("size", [1, 7, 64, 100])
def test_values(tmp_path, target, size):
    code = sized(translate(tmp_path, target), target, size)
    buffers = [("i", [0] * (6 * 256))]
    stored = run_code(tmp_path, VALUE_TARGETS[target], code, buffers, 2)
    rows = [stored[0][256 * row :][: 2 * size] for row in range(6)]
    assert rows == expected(size, 2)


@pytest.mark.parametrize("target", ["cuda", "hip", "opencl", "mojo", "slang", "wgsl"])
def test_every_other_target_compiles(tmp_path, target):
    code = translate(tmp_path, target)
    if validators.missing(target):
        pytest.skip(f"needs the {target} compiler")
    verdict = validators.validate(target, code, "compute")
    assert verdict.accepted, verdict.log[-800:]


def test_rust_needs_a_declared_size(tmp_path):
    with pytest.raises(WorkgroupCollectiveError, match="the shader declares"):
        translate(tmp_path, "rust")
