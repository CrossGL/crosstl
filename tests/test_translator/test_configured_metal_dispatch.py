"""Configured Metal launches survive translation, packaging and native dispatch."""

import json
import os
import sys

import pytest

import crosstl.project as project

_KERNEL = """\
#include <metal_stdlib>
using namespace metal;
template<typename T>
kernel void report_width(device T* output [[buffer(0)]],
                         uint3 index [[thread_position_in_grid]],
                         uint3 grid [[threads_per_grid]],
                         uint3 size [[threads_per_threadgroup]]) {
    uint offset = index.x + grid.x * (index.y + grid.y * index.z);
    output[offset + 1u] = T(size.x + 100u * size.y + 10000u * size.z);
}
template [[host_name("report_float")]] [[kernel]]
decltype(report_width<float>) report_width<float>;
"""

_VARIANTS = """
[project.variants.w32]
workgroup_size = [32, 1, 1]
[project.variants.w64]
workgroup_size = [64, 1, 1]
"""


def _translate(root, sizes="", *, source=_KERNEL, entry="report_float"):
    (root / "source.metal").write_text(source, encoding="utf-8")
    config_path = root / "crosstl.toml"
    config_path.write_text(
        '[project]\ninclude = ["source.metal"]\ntargets = ["metal"]\n'
        + sizes
        + (
            f'\n[project.entry_points]\n"source.metal" = ["{entry}"]\n' if entry else ""
        ),
        encoding="utf-8",
    )
    config = project.load_project_config(root, config_path)
    report = project.translate_project(
        config, output_dir=root / "out", format_output=False
    )
    assert report.to_json()["summary"]["failedCount"] == 0, report.to_json()[
        "diagnostics"
    ]
    report_path = root / "report.json"
    report.write_json(report_path)
    manifest = project.build_runtime_artifact_manifest(report_path)
    assert manifest["success"], manifest.get("diagnostics")
    return report.to_json()["artifacts"], manifest


def _load(root, manifest):
    package = root / "package"
    path = root / "artifacts.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    result = project.build_runtime_package(path, package)
    assert result["success"], result.get("diagnostics")
    loader = project.build_runtime_loader_manifest(package / "runtime-package.json")
    assert loader["success"], loader.get("diagnostics")
    for unit in loader["loadUnits"]:
        descriptor = project.build_native_loader_abi_descriptor(
            loader, load_unit_id=unit["id"]
        )
        yield unit["variant"], descriptor, package


def _request(descriptor, package, size, *, override=None):
    (binding,) = descriptor["bindings"]
    name = binding["name"]
    x, y, z = size
    count = 2 * x * y * z
    guard = -99.0
    initial = [guard] * (count + 5)
    expected = [guard] + [float(x + 100 * y + 10000 * z)] * count + [guard] * 4
    data = {"dtype": "float32", "shape": [len(initial)], "values": initial}
    geometry = {"workgroupCount": [2, 1, 1]}
    if override is not None:
        geometry["workgroupSize"] = override
    request = project.build_native_loader_dispatch_request(
        descriptor,
        package,
        {name: data},
        {name: {**data, "values": expected}},
        geometry,
        expected_target="metal",
    )
    assert request.execution_plan.dispatch.workgroup_size == tuple(size)
    return request, name, expected


def test_metal_selected_variants_preserve_launch_identity_and_dispatch(tmp_path):
    artifacts, manifest = _translate(
        tmp_path, "workgroup_size = [16, 1, 1]\n" + _VARIANTS
    )
    assert {a["variant"] for a in artifacts} == {"w32", "w64"}
    assert len({a["execution"]["identity"]["value"] for a in artifacts}) == 2
    assert (
        len({a["execution"]["entryPoints"][0]["identity"]["value"] for a in artifacts})
        == 2
    )
    outputs = set()
    for artifact in artifacts:
        variant = artifact["variant"]
        execution = artifact["execution"]
        assert execution["provenance"] == {
            "kind": "project-variant",
            "path": f"project.variants.{variant}.workgroup_size",
            "variant": variant,
        }
        (entry,) = execution["entryPoints"]
        assert entry["workgroupSize"] == [int(variant[1:]), 1, 1]
        assert entry["sourceEntryPoint"] == entry["targetEntryPoint"] == "report_float"
        assert entry["parameters"] == {"T": "float"}
        assert "rule" not in entry
        outputs.add((tmp_path / artifact["path"]).read_text(encoding="utf-8"))
    (output,) = outputs
    assert "uint3 index [[thread_position_in_grid]]" in output
    assert "uint3 grid [[threads_per_grid]]" in output
    assert "uint3 size [[threads_per_threadgroup]]" in output
    assert "numthreads" not in output and "local_size_" not in output

    units = list(_load(tmp_path, manifest))
    assert {variant for variant, _, _ in units} == {"w32", "w64"}
    for variant, descriptor, package in units:
        width = int(variant[1:])
        size = [width, 1, 1]
        assert descriptor["entryPoint"]["executionConfig"]["workgroupSize"] == size
        _request(descriptor, package, size)
        _request(descriptor, package, size, override=size)
        with pytest.raises(project.NativeLoaderDispatchError) as caught:
            _request(descriptor, package, size, override=[96 - width, 1, 1])
        assert (
            caught.value.code
            == "project.native-loader-dispatch.workgroup-size-mismatch"
        )


@pytest.mark.parametrize(
    "policy,kind,size",
    [
        ("workgroup_size = [8, 2, 3]", "project-config", [8, 2, 3]),
        (
            'workgroup_size = [1, 1, 1]\n[project.workgroup_size_rules]\n"source.metal" = [32, 1, 1]',
            "materialized-template-rule",
            [32, 1, 1],
        ),
    ],
)
def test_metal_project_and_rule_sizes_reach_runtime(tmp_path, policy, kind, size):
    artifacts, manifest = _translate(tmp_path, policy)
    (artifact,) = artifacts
    execution = artifact["execution"]
    assert execution["provenance"]["kind"] == kind
    assert execution["entryPoints"][0]["workgroupSize"] == size
    (record,) = manifest["artifacts"]
    assert record["dispatch"]["workgroups"][0]["workgroupSize"] == size
    ((_, descriptor, package),) = _load(tmp_path, manifest)
    _request(descriptor, package, size)


def test_unconfigured_metal_kernel_accepts_different_host_sizes(tmp_path):
    artifacts, manifest = _translate(tmp_path)
    assert "execution" not in artifacts[0]
    assert manifest["artifacts"][0]["dispatch"]["status"] == "unavailable"
    ((_, descriptor, package),) = _load(tmp_path, manifest)
    for size in ([32, 1, 1], [64, 1, 1]):
        _request(descriptor, package, size, override=size)


def test_plain_metal_kernel_uses_project_size(tmp_path):
    source = """kernel void probe(device float* output [[buffer(0)]],
         uint3 size [[threads_per_threadgroup]]) { output[0] = float(size.x); }"""
    artifacts, manifest = _translate(
        tmp_path, "workgroup_size = [32, 1, 1]", source=source, entry=None
    )
    execution = artifacts[0]["execution"]
    assert execution["workgroupSize"] == [32, 1, 1]
    assert execution["provenance"] == {
        "kind": "project-config",
        "path": "project.workgroup_size",
    }
    assert manifest["artifacts"][0]["entryPoints"][0]["executionConfig"][
        "workgroupSize"
    ] == [32, 1, 1]


def test_metal_configured_variants_execute(tmp_path):
    if (
        sys.platform != "darwin"
        or os.environ.get("CROSTL_REQUIRE_ENTRY_WORKGROUP_RULES") != "1"
    ):
        pytest.skip("requires the macOS Metal host runner")
    from tests.runtime_helpers import _validate
    from tests.test_translator.test_native_loader_dispatch_integration import _executor

    sizes = {"w32": [32, 1, 1], "w64": [64, 1, 1], "tile": [8, 2, 3]}
    variants = _VARIANTS + "\n[project.variants.tile]\nworkgroup_size = [8, 2, 3]\n"
    _, manifest = _translate(tmp_path, variants)
    units = list(_load(tmp_path, manifest))
    assert len(units) == len(sizes)
    assert {variant for variant, _, _ in units} == set(sizes)
    executor = _executor("metal")
    try:
        for variant, descriptor, package in units:
            work = tmp_path / variant
            work.mkdir()
            _validate(package / descriptor["artifact"]["packagePath"], work, "metal")
            request, name, expected = _request(descriptor, package, sizes[variant])
            assert executor.is_available(request).available
            result = executor.run(request)
            assert result.status == "ok", result.details
            assert result.outputs[name]["values"] == expected
    finally:
        close = getattr(executor.runtime_adapter.runtime, "close", None)
        if close:
            close()


def test_metal_rule_and_fallback_keep_their_own_sizes(tmp_path):
    source = _KERNEL + """
template [[host_name("report_int")]] [[kernel]]
decltype(report_width<int>) report_width<int>;
"""
    policy = """
[project.workgroup_size_rules]
"source.metal" = [4, 2, 1]
[project.entry_workgroup_size_rules."source.metal"]
"report_f*" = [8, 2, 1]
"""
    _, manifest = _translate(tmp_path, policy, source=source, entry=None)
    (artifact,) = manifest["artifacts"]
    assert {
        entry["name"]: entry["executionConfig"]["workgroupSize"]
        for entry in artifact["entryPoints"]
    } == {
        "report_float": [8, 2, 1],
        "report_int": [4, 2, 1],
    }


def test_metal_project_size_conflicts_with_concrete_source_size(tmp_path):
    (tmp_path / "source.cgl").write_text(
        """
shader Conflict {
    compute {
        @ stage_entry
        @ numthreads(8, 4, 1)
        void main(uint3 size @gl_WorkGroupSize) { uint width = size.x; }
    }
}
""",
        encoding="utf-8",
    )
    config = project.ProjectConfig(
        root=tmp_path, targets=["metal"], workgroup_size=[32, 1, 1]
    )
    report = project.translate_project(config, output_dir=tmp_path / "out").to_json()
    assert report["summary"]["failedCount"] == 1
    diagnostic = report["diagnostics"][0]
    assert diagnostic["code"] == "project.translate.workgroup-size-conflict"
    assert (
        diagnostic["details"]["executionSpecialization"]["reason"]
        == "project-source-conflict"
    )


def test_ci_checks_configured_metal_launches():
    from pathlib import Path

    from tests import workflow_text

    workflow = (
        Path(__file__).resolve().parents[2]
        / ".github/workflows/demo-project-testing.yml"
    ).read_text(encoding="utf-8")
    step = workflow_text.workflow_job_step_section(
        workflow, "portable-host", "Validate collective helper arguments"
    )
    assert 'CROSTL_REQUIRE_ENTRY_WORKGROUP_RULES: "1"' in step
    assert (
        "tests/test_translator/test_configured_metal_dispatch.py::test_metal_configured_variants_execute"
        in step
    )
