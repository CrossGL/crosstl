"""Function constants a project gives no value stay constants that the host sets, in every target.

A Metal ``[[function_constant(N)]]`` has no default. A single file was translated with a form for the host's value
(a macro in HLSL, an ``override`` in WGSL, a parameter in OpenCL), but a project refused the kernel for every target
that has no specialization step.
"""

from __future__ import annotations

import shutil

import pytest

from crosstl.project import ProjectConfig, translate_project, validate_project_report
from crosstl.project.directx_toolchain import dxc_specialization_check_arguments

SOURCE = """#include <metal_stdlib>
using namespace metal;
constant bool keep [[function_constant(200)]];
constant int count [[function_constant(201)]];
kernel void k(device float* o [[buffer(0)]], const device float* q [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    o[i] = keep ? q[i] : float(count);
}
"""

FORMS = {
    "directx": "static const int count = (int)(CROSSGL_SPECIALIZE_count);",
    "opengl": "layout(constant_id = 201) const int count = 0;",
    "vulkan": "SpecId 201",
    "metal": "constant int count [[function_constant(201)]];",
    "wgsl": "override count: i32;",
    "slang": "[vk::constant_id(201)] const int count;",
    "cuda": "__constant__ int count;",
    "hip": "__constant__ int count;",
    "opencl": "int count,",
    "rust": "count as i32",
    "mojo": "count: Int32",
}


def _project(tmp_path, target, values):
    (tmp_path / "kernel.metal").write_text(SOURCE, encoding="utf-8")
    report = translate_project(
        ProjectConfig(
            root=tmp_path,
            include_patterns=("kernel.metal",),
            targets=(target,),
            output_dir="out",
            specialization_constants=values,
        ),
        format_output=False,
    )
    payload = report.to_json()
    assert payload["diagnostics"] == []
    (artifact,) = payload["artifacts"]
    assert artifact["status"] == "translated"
    return report, artifact, (tmp_path / artifact["path"]).read_text(encoding="utf-8")


@pytest.mark.parametrize("target", FORMS)
def test_the_host_sets_constants_without_a_value(tmp_path, target):
    _report, artifact, code = _project(tmp_path, target, {})
    assert FORMS[target] in code
    assert {
        record["name"]: (record["status"], record["deferred"])
        for record in artifact["specializationConstants"]
    } == {"keep": ("required", True), "count": ("required", True)}
    assert artifact["specializationMaterialization"]["status"] == "deferred"


@pytest.mark.parametrize("target", ["directx", "wgsl", "cuda"])
def test_configured_values_are_written_beside_the_hosts_constants(tmp_path, target):
    _report, artifact, code = _project(tmp_path, target, {"count": 7})
    assert FORMS[target] not in code
    assert {
        record["name"]: (record["status"], record.get("concreteValue"))
        for record in artifact["specializationConstants"]
    } == {"keep": ("required", None), "count": ("override", 7)}
    materialization = artifact["specializationMaterialization"]
    assert materialization["mode"] == "concrete-crossgl-variant"
    assert (materialization["requiredCount"], materialization["concreteCount"]) == (
        2,
        1,
    )


def test_a_compile_check_defines_the_hosts_constants(tmp_path):
    report, _artifact, code = _project(tmp_path, "directx", {})
    assert dxc_specialization_check_arguments(code) == (
        "-D",
        "CROSSGL_SPECIALIZE_count=1",
        "-D",
        "CROSSGL_SPECIALIZE_keep=0",
    )
    if shutil.which("dxc") is None:
        return
    path = tmp_path / "report.json"
    report.write_json(path)
    result = validate_project_report(path, run_toolchains=True)
    assert result["success"], result
