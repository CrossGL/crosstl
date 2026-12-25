"""GLSL output requires 32-lane subgroups of a Metal kernel that sizes threadgroup arrays by them (#4707)."""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.project import ProjectConfig, translate_project

REQUIREMENT = "#define CROSSTL_REQUIRED_SUBGROUP_WIDTH 32u"
GUARD = "if (gl_SubgroupSize != CROSSTL_REQUIRED_SUBGROUP_WIDTH) {"


def _kernel(body, helpers="", attributes=""):
    return f"""#include <metal_stdlib>
using namespace metal;
{helpers}
{attributes}
kernel void run(device float* out [[buffer(0)]],
                uint index [[thread_position_in_threadgroup]],
                uint group [[simdgroup_index_in_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]) {{
    {body}
}}
"""


def _translate(tmp_path, body, size=None, backend="opengl"):
    path = tmp_path / "shader.metal"
    path.write_text(_kernel(body))
    return crosstl.translate(
        str(path),
        backend=backend,
        format_output=False,
        source_options={"threadgroup_size": size} if size else None,
    )


def _array(extent, index):
    return (
        f"threadgroup float partial[{extent}]; partial[{index}] = 1.0; "
        "out[index] = partial[0];"
    )


@pytest.mark.parametrize("backend", ["opengl", "gles"])
@pytest.mark.parametrize(
    "body, size",
    [
        (_array(32, "group"), None),
        (_array(32, "group"), [1024, 1, 1]),
        (_array(32, "lane"), [64, 1, 1]),
        (_array(1024, "group * 2"), None),
        (_array(32, "group % 32"), None),
        ("uint slot = group * 2; uint next = slot + 1; " + _array(64, "next"), None),
        (
            "threadgroup float grid[4][32]; grid[index & 3][group] = 1.0; "
            "out[index] = grid[0][0];",
            None,
        ),
    ],
)
def test_arrays_sized_by_simd_groups_require_their_width(tmp_path, backend, body, size):
    glsl = _translate(tmp_path, body, size, backend)

    assert glsl.count(REQUIREMENT) == 1
    assert glsl.count(GUARD) == 1


@pytest.mark.parametrize(
    "body, size",
    [
        # Every subgroup or lane index of any width has an element.
        (_array(1024, "group"), None),
        (_array(32, "group"), [32, 1, 1]),
        (_array(128, "lane"), None),
        # The index does not come from the SIMD-group.
        (_array(32, "index & 31"), None),
        ("out[index] = simd_sum(float(lane)) + group;", None),
    ],
)
def test_other_kernels_run_at_any_width(tmp_path, body, size):
    glsl = _translate(tmp_path, body, size)

    assert "CROSSTL_REQUIRED_SUBGROUP_WIDTH" not in glsl


@pytest.mark.parametrize("backend", ["metal", "directx", "vulkan", "wgsl", "slang"])
def test_other_targets_keep_their_output(tmp_path, backend):
    code = _translate(tmp_path, _array(32, "group"), [64, 1, 1], backend)

    assert "WaveSize" not in code


def test_the_guarded_shader_compiles(tmp_path):
    glsl = _translate(
        tmp_path,
        "threadgroup float partial[32]; float value = simd_sum(1.0f); "
        "if (lane == 0) { partial[group] = value; } "
        "threadgroup_barrier(mem_flags::mem_threadgroup); "
        "if (index == 0) { float total = 0.0f; "
        "for (uint i = 0; i < 32; ++i) { total += partial[i]; } out[0] = total; }",
        [1024, 1, 1],
    )

    assert glsl.index(GUARD) < glsl.index("subgroupAdd(")
    if shutil.which("glslangValidator"):
        (tmp_path / "out.comp").write_text(glsl)
        result = subprocess.run(
            ["glslangValidator", "-G", "--target-env", "spirv1.3", "out.comp"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr


def test_software_subgroups_have_the_width_already(tmp_path):
    (tmp_path / "shader.metal").write_text(_kernel(_array(32, "group")))

    report = translate_project(
        ProjectConfig(
            root=tmp_path,
            include_patterns=("shader.metal",),
            targets=("opengl",),
            output_dir="out",
            workgroup_size=(256, 1, 1),
            source_options={
                "metal": {"target_options": {"opengl": {"software_subgroup_width": 32}}}
            },
        ),
        format_output=False,
    ).to_json()

    assert report["summary"]["failedCount"] == 0, report["diagnostics"]
    glsl = (tmp_path / report["artifacts"][0]["path"]).read_text()
    assert "CROSSTL_REQUIRED_SUBGROUP_WIDTH" not in glsl
    assert "gl_SubgroupSize" not in glsl
