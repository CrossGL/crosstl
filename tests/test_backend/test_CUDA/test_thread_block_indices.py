"""``thread_block`` index queries in CUDA and HIP input.

``group_index()`` is the block's index in the grid (``blockIdx``) and ``group_dim()`` is the legacy name of
``dim_threads()`` (``blockDim``), as the CUDA C++ Programming Guide's cooperative-groups ``thread_block`` class and
HIP's ``hip_cooperative_groups.h`` declare them. Both import as the CrossGL invocation built-ins, so every target
reads them as it reads ``blockIdx`` and ``blockDim``.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl

HEADERS = {
    "cu": "#include <cooperative_groups.h>\nnamespace cg = cooperative_groups;\n",
    "hip": (
        "#include <hip/hip_runtime.h>\n#include <hip/hip_cooperative_groups.h>\n"
        "namespace cg = cooperative_groups;\n"
    ),
}

KERNEL = """
__global__ void indices(const float* in, float* out) {
    cg::thread_block block = cg::this_thread_block();
    unsigned int i = block.group_index().x * block.group_dim().x + block.thread_index().x;
    dim3 g = block.group_index();
    dim3 d = block.group_dim();
    out[i] = in[i] + (float)(g.y + d.y + block.dim_threads().z);
}
"""


def _write(tmp_path, extension):
    path = tmp_path / f"indices.{extension}"
    path.write_text(HEADERS[extension] + KERNEL, encoding="utf-8")
    return path


@pytest.mark.parametrize("extension", ["cu", "hip"])
def test_group_index_and_group_dim_import_as_invocation_builtins(tmp_path, extension):
    code = crosstl.translate(
        str(_write(tmp_path, extension)), backend="cgl", format_output=False
    )

    assert (
        "var i: u32 = ((gl_WorkGroupID.x * gl_WorkGroupSize.x) + gl_LocalInvocationID.x);"
        in code
    )
    assert "var g: vec3<u32> = gl_WorkGroupID;" in code
    assert "var d: vec3<u32> = gl_WorkGroupSize;" in code
    assert "gl_WorkGroupSize.z" in code
    assert "group_index" not in code
    assert "group_dim" not in code


def _validate(tmp_path, backend, text):
    """Run the target's reference compiler on ``text`` when it is installed."""
    if backend == "metal" and shutil.which("xcrun"):
        path = tmp_path / "out.metal"
        command = ["xcrun", "-sdk", "macosx", "metal", "-c", str(path), "-o"]
        command.append(str(tmp_path / "out.air"))
    elif backend == "opengl" and shutil.which("glslangValidator"):
        path = tmp_path / "out.comp"
        # The host chooses a CUDA kernel's block size: compile for Vulkan, where it is a specialization constant.
        command = ["glslangValidator", "-V", "-S", "comp", str(path), "-o"]
        command.append(str(tmp_path / "out.spv"))
    elif backend == "directx" and shutil.which("dxc"):
        path = tmp_path / "out.hlsl"
        command = ["dxc", "-T", "cs_6_0", "-E", "CSMain", str(path)]
        for axis, size in zip("XYZ", (64, 1, 1)):
            command += ["-D", f"CROSSGL_WORKGROUP_SIZE_{axis}={size}"]
    else:
        return
    path.write_text(text, encoding="utf-8")
    result = subprocess.run(command, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr + "\n" + text


@pytest.mark.parametrize("extension", ["cu", "hip"])
@pytest.mark.parametrize(
    ("backend", "group_id", "group_size"),
    [
        ("metal", "threadgroup_position_in_grid", "threads_per_threadgroup"),
        ("opengl", "gl_WorkGroupID", "gl_WorkGroupSize"),
        ("directx", "SV_GroupID", None),
    ],
)
def test_group_index_and_group_dim_reach_each_target(
    tmp_path, extension, backend, group_id, group_size
):
    text = crosstl.translate(
        str(_write(tmp_path, extension)), backend=backend, format_output=False
    )

    assert group_id in text
    if group_size is not None:
        assert group_size in text
    assert "group_index" not in text
    assert "group_dim" not in text
    _validate(tmp_path, backend, text)
