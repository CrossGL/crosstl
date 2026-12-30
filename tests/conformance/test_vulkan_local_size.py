"""Opt in to a fixed two-dimensional local size, keeping the grid one-dimensional."""

import os

import numpy as np
import pytest

from . import native, runner
from .cases import Case
from .interface import InterfaceChanged, interface

_SIZE = (4, 2, 1)
_MODULE = """OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 4 2 1
OpDecorate %size BuiltIn WorkgroupSize
OpDecorate %input Binding 0
OpDecorate %output Binding 1
%x = OpConstant %uint 4
%y = OpConstant %uint 2
%z = OpConstant %uint 1
%size = OpConstantComposite %v3 %x %y %z
"""


def test_fixed_size_needs_exact_axes_and_explicit_consent(tmp_path):
    path = tmp_path / "module.spvasm"
    path.write_text(_MODULE)
    with pytest.raises(InterfaceChanged, match="one-dimensional"):
        interface(path, "spirv", 8)
    assert interface(path, "spirv", 8, vulkan_local_size=_SIZE)["group"] == _SIZE
    for shape, width in (
        ((2, 4, 1), 8),
        ((4, 1, 2), 8),
        ((4, 2, True), 8),
        ((4, 0, 1), 0),
        ((4, 2), 8),
        ((4, 2, 1), 4),
        ((4, 2, 1), 8.0),
        ((128, 2, 1), 256),
    ):
        with pytest.raises(InterfaceChanged):
            interface(path, "spirv", width, vulkan_local_size=shape)
    with pytest.raises(InterfaceChanged, match="unspecialized"):
        interface(path, "glsl", 8, vulkan_local_size=_SIZE)
    with pytest.raises(InterfaceChanged, match="unspecialized"):
        interface(path, "spirv", 8, vulkan_local_size=_SIZE, spec_id_zero=1)
    for before, after in (
        ("LocalSize 4 2 1", "LocalSize 2 4 1"),
        ("%x %y %z", "%y %x %z"),
        ("%x = OpConstant", "%x = OpSpecConstant"),
        (
            "OpExecutionMode %main LocalSize 4 2 1",
            "OpExecutionModeId %main LocalSizeId %x %y %z",
        ),
        ("OpExecutionMode %main LocalSize 4 2 1", ""),
    ):
        path.write_text(_MODULE.replace(before, after))
        with pytest.raises(InterfaceChanged):
            interface(path, "spirv", 8, vulkan_local_size=_SIZE)


def _case(path, threads=64):
    # Encode local x and y, linear ID, group index and group count
    # in separate fields. A repeated row cannot look like the first.
    def check(data, out):
        lane = np.arange(64, dtype=np.uint32)
        x, y = lane % 32, lane // 32
        local = x % 4
        packed = (
            local + 4 * y + 8 * (local + 4 * y) + 64 * (x // 4) + 512 * 8 + 8192 + 16384
        )
        return np.array_equal(data + packed, out), {}

    return Case(
        id="grid",
        cls="coverage",
        title="fixed 2D dispatch",
        rule="two rows of four lanes",
        inputs=np.arange(64, dtype=np.uint32) * 11,
        out_dtype=np.uint32,
        out_count=64,
        check=check,
        threads=threads,
        group=8,
        vulkan_local_size=_SIZE,
        src=path,
        lang="spirv",
    )


@pytest.mark.parametrize(
    "route,threads", [("translated", 64), ("reference", 63), ("reference", 0)]
)
def test_group_must_be_whole_and_native(tmp_path, route, threads):
    path = tmp_path / "module.spvasm"
    path.write_text(_MODULE)
    cell = runner.prepare(
        _case(path, threads),
        "spirv",
        route,
        "strict",
        path,
        {"status": route},
        environment="vulkan1.1",
        profile="cs_6_0",
    )
    assert cell.outcome == (
        "harness-error" if route == "reference" else "interface-changed"
    )
    assert "2D" in cell.base["message"]


def test_worker_checks_group_count_and_shape():
    job = dict(group=_SIZE, threads=64)
    assert native._vulkan_grid(dict(job, dispatch_groups=(8, 1, 1))) == (8, 1, 1)
    for update in (
        {},
        {"dispatch_groups": (16, 1, 1)},
        {"dispatch_groups": (4, 2, 1)},
        {"dispatch_groups": (8, 1, 1), "specialization": 1},
    ):
        with pytest.raises(ValueError):
            native._vulkan_grid(dict(job, **update))
    assert native._vulkan_grid(dict(group=(8, 1, 1), threads=65)) == (9, 1, 1)


_GLSL = """#version 450
layout(local_size_x=4,local_size_y=2,local_size_z=1) in;
layout(std430, binding=0) buffer B0 { uint src[]; };
layout(std430, binding=1) buffer B1 { uint dst[]; };
void main() {
    uint i=gl_GlobalInvocationID.x + 32u*gl_GlobalInvocationID.y;
    if (i >= 64u) return;
    dst[i]=src[i]+gl_LocalInvocationID.x+4u*gl_LocalInvocationID.y
        +8u*gl_LocalInvocationIndex+64u*gl_WorkGroupID.x+512u*gl_NumWorkGroups.x
        +8192u*gl_NumWorkGroups.y+16384u*gl_NumWorkGroups.z;
}
"""


@pytest.mark.skipif(
    os.getenv("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="requires glslang, SPIR-V tools and lavapipe",
)
def test_each_axis_on_vulkan(tmp_path, monkeypatch):
    from tools.coverage import lowering

    monkeypatch.setenv("CROSSTL_CONFORMANCE_MESA", "host")
    selection = runner.select_runtimes("vulkan-lavapipe", ["spirv"])
    for label, source, expected in (
        ("exact", _GLSL, "preserved"),
        (
            "axis",
            _GLSL.replace("gl_LocalInvocationIndex", "gl_LocalInvocationID.x"),
            "diverged",
        ),
        (
            "count",
            _GLSL.replace("gl_NumWorkGroups.x", "gl_NumWorkGroups.y"),
            "diverged",
        ),
        ("guard", _GLSL.replace("dst[i]=", "dst[i+1u]="), "memory-corruption"),
        ("input", _GLSL.replace("dst[i]=", "src[i]++; dst[i]="), "memory-corruption"),
    ):
        asm, log = lowering.lower("glsl", source, raw_ids=False)
        assert asm, log
        path = tmp_path / f"{label}.spvasm"
        path.write_text(asm)
        (row,) = runner.run_suite(
            [_case(path)],
            ["spirv"],
            ["strict"],
            selection,
            tmp_path / label,
            reference=True,
        )
        assert row["outcome"] == expected, row
        assert row["localSize"] == [4, 2, 1]
        assert row["dispatchGroups"] == [8, 1, 1]
        assert row["execution"]["status"] == "executed"
        assert row["inputUnchanged"] is (label != "input")
        assert row["outputGuardIntact"] is (label != "guard")
