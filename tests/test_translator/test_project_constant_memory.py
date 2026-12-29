"""Host initialization and replacement of project constant memory (#3558)."""

import copy
import json
import math
import os

import pytest

import crosstl
from crosstl import project

KERNEL = """\
__constant__ float KC = 4.0f;
extern "C" __global__ void k(float* values) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    values[i] = values[i] * KC;
}
"""
TARGETS = ("metal", "directx", "wgsl", "opengl", "vulkan")
DEFAULT = {"name": "KC", "set": 0, "binding": 0, "dtype": "float32", "value": 4.0}


def manifests(root, extension, source, targets):
    path = root / f"kernel.{extension}"
    path.write_text(source)
    report = project.translate_project(root, targets=list(targets), output_dir="out")
    file = root / "report.json"
    file.write_text(json.dumps(report.to_json()))
    artifacts = project.build_runtime_artifact_manifest(file)
    bindings = project.build_runtime_binding_manifest(file)
    assert artifacts["success"] and bindings["success"]
    assert {a["target"] for a in artifacts["artifacts"]} == set(targets)
    return artifacts, bindings


def at_slot(artifact, slot):
    return next(r for r in artifact["resourceBindings"] if r["binding"] == slot)


def value(name, *values, dtype="float32"):
    return {
        "name": name,
        "dtype": dtype,
        "shape": [len(values)],
        "values": list(values),
    }


def plan(root, manifest, target, *inputs):
    """Inspect the actual adapter handoff without pretending to run a GPU."""
    artifact = next(a for a in manifest["artifacts"] if a["target"] == target)
    name = at_slot(artifact, 1)["name"]
    fixture = {
        "id": "multiply",
        "selector": {"source": artifact["source"], "target": target},
        "inputs": [value(name, 1.0), *inputs],
        "expectedOutputs": [value(name, 4.0)],
    }
    captured = []

    class Inspect(project.RuntimeExecutor):
        def is_available(self, request):
            captured.append(request.execution_plan)
            return project.RuntimeExecutorAvailability(False, "Binding inspection")

    report = project.verify_runtime_fixtures(
        manifest, [fixture], executors={target: Inspect()}, project_root=root
    )
    return captured, report["results"][0]


@pytest.mark.parametrize("extension", ["cu", "hip"])
def test_host_can_replace_initialized_constant_without_renumbering(tmp_path, extension):
    artifacts, bindings = manifests(tmp_path, extension, KERNEL, TARGETS)
    for entry in bindings["entries"]:
        assert at_slot(entry, 0)["metadata"]["constantMemoryDefault"] == DEFAULT
        assert at_slot(entry, 1)["access"] == "read_write"
    for artifact in artifacts["artifacts"]:
        assert artifact["provenance"]["constantMemoryDefaults"] == [DEFAULT]
        assert at_slot(artifact, 0)["metadata"]["constantMemoryDefault"] == DEFAULT
        assert len(artifact["resourceBindings"]) == 2
        for override in (None, -2.5, 0.0, None):
            args = [] if override is None else [value("KC", override)]
            plans, result = plan(tmp_path, artifacts, artifact["target"], *args)
            assert result["status"] == "unavailable"
            [execution] = plans
            gain = next(
                r for r in execution.resource_bindings if r.binding.binding == 0
            )
            assert gain.source == (
                "constant-memory-default" if override is None else "input"
            )
            assert gain.value.dtype == "float32"
            assert gain.value.values == [4.0 if override is None else override]

    # Standalone translation shares the source-import cache but has no host manifest.
    output = crosstl.translate(str(tmp_path / f"kernel.{extension}"), backend="wgsl")
    assert "const KC: f32 = 4.0;" in output


def test_only_initialized_literal_scalars_supply_host_defaults(tmp_path):
    source = """\
__constant__ int IV = -3;
__constant__ unsigned int UV = 4294967295u;
__constant__ float FV = -0.0f;
__constant__ float TABLE[2] = {2.0f, 3.0f};
__constant__ float OTHER;
const float BIAS = 1.5f;
extern "C" __global__ void k(float* values) {
    values[0] = TABLE[0] + FV + IV + UV + OTHER + BIAS;
}
"""
    artifacts, _ = manifests(tmp_path, "hip", source, ["wgsl"])
    [artifact] = artifacts["artifacts"]
    records = artifact["provenance"]["constantMemoryDefaults"]
    assert [(r["name"], r["binding"], r["dtype"], r["value"]) for r in records] == [
        ("IV", 0, "int32", -3),
        ("UV", 1, "uint32", 4294967295),
        ("FV", 2, "float32", 0.0),
    ]
    assert math.copysign(1, records[2]["value"]) == -1
    assert "constantMemoryDefault" not in at_slot(artifact, 4).get("metadata", {})
    output = (tmp_path / artifact["path"]).read_text()
    assert "const TABLE: array<f32, 2>" in output
    assert "const BIAS: f32 = 1.5;" in output
    assert "var<uniform> OTHER: f32;" in output


def test_unrelated_input_does_not_replace_constant_or_mask_stale_metadata(tmp_path):
    artifacts, _ = manifests(tmp_path, "cu", KERNEL, ["directx"])
    plans, _ = plan(tmp_path, artifacts, "directx", value("block", 77.0))
    [execution] = plans
    assert execution.resource_bindings[0].value.values == [4.0]
    for bad in (value("KC", 4, dtype="int32"), value("KC", 2.0, 0.0)):
        plans, result = plan(tmp_path, artifacts, "directx", bad)
        assert not plans
        assert any(
            d["code"].endswith("resource-value-incompatible")
            for d in result["diagnostics"]
        )
    for change in (
        {"name": "other_block"},
        {"type": "other_block"},
        {"binding": 3},
        {"set": 2},
        {"metadata": {}},
    ):
        moved = copy.deepcopy(artifacts)
        at_slot(moved["artifacts"][0], 0).update(change)
        plans, result = plan(tmp_path, moved, "directx")
        assert not plans
        assert any(
            d["code"].endswith("resource-unbound") for d in result["diagnostics"]
        )
    for records in ([], [DEFAULT, DEFAULT], [{**DEFAULT, "value": 3.0}]):
        stale = copy.deepcopy(artifacts)
        stale["artifacts"][0]["provenance"]["constantMemoryDefaults"] = records
        plans, result = plan(tmp_path, stale, "directx")
        assert not plans
        assert any(
            d["code"].endswith("resource-unbound") for d in result["diagnostics"]
        )


def test_new_source_default_wins_even_when_the_shader_is_unchanged(tmp_path):
    first, _ = manifests(tmp_path, "cu", KERNEL, ["wgsl"])
    second, _ = manifests(tmp_path, "cu", KERNEL.replace("4.0f", "8.0f"), ["wgsl"])
    assert first["artifacts"][0]["hash"] == second["artifacts"][0]["hash"]
    assert (
        at_slot(first["artifacts"][0], 0)["metadata"]["constantMemoryDefault"]
        == DEFAULT
    )
    [execution], _ = plan(tmp_path, second, "wgsl")
    gain = next(r for r in execution.resource_bindings if r.binding.binding == 0)
    assert gain.value.values == [8.0]


def test_host_binding_follows_the_generated_name_after_a_collision(tmp_path):
    source = KERNEL.replace(
        'extern "C"',
        '__device__ float KC_block(float x) { return x * KC; }\nextern "C"',
    ).replace("values[i] * KC", "KC_block(values[i])")
    artifacts, _ = manifests(tmp_path, "cu", source, TARGETS)
    for artifact in artifacts["artifacts"]:
        record = at_slot(artifact, 0)["metadata"]["constantMemoryDefault"]
        if artifact["target"] != "wgsl":
            assert record["blockName"] == "KC_block_1"
        [execution], _ = plan(tmp_path, artifacts, artifact["target"], value("KC", 7.0))
        gain = next(r for r in execution.resource_bindings if r.binding.binding == 0)
        assert gain.value.values == [7.0]


def test_invalid_default_never_reaches_a_runtime_manifest(tmp_path):
    manifests(tmp_path, "cu", KERNEL, ["wgsl"])
    path = tmp_path / "report.json"
    report = json.loads(path.read_text())
    provenance = report["artifacts"][0]["provenance"]
    for invalid in (
        [DEFAULT, DEFAULT],
        [{**DEFAULT, "binding": False}],
        [{**DEFAULT, "value": "4.0"}],
        [{**DEFAULT, "dtype": "uint32", "value": -1}],
    ):
        provenance["constantMemoryDefaults"] = invalid
        path.write_text(json.dumps(report))
        manifest = project.build_runtime_artifact_manifest(path)
        assert not manifest["success"]
        assert not manifest["artifacts"]
        assert "constantMemoryDefaults" in manifest["diagnostics"][0]["message"]


@pytest.mark.skipif(
    os.environ.get("CROSTL_RUN_OPENGL_DEVICE_TEST") != "1",
    reason="set CROSTL_RUN_OPENGL_DEVICE_TEST=1 for OpenGL execution",
)
@pytest.mark.parametrize("extension", ["cu", "hip"])
def test_opengl_reads_the_default_again_after_host_overrides(tmp_path, extension):
    artifacts, _ = manifests(tmp_path, extension, KERNEL, ["opengl"])
    [artifact] = artifacts["artifacts"]
    name = at_slot(artifact, 1)["name"]
    adapter = project.OpenGLRuntimeParityAdapter(runtime=project.OpenGLComputeRuntime())
    cases = []
    for index, gain in enumerate((None, -2.5, 0.0, None)):
        # Dispatch two invocations. The last lane guards adjacent storage.
        scale = 4.0 if gain is None else gain
        data = [value(name, -1.5, 0.5, 9.0)]
        if gain is not None:
            data.append(value("KC", gain))
        cases.append(
            {
                "id": f"gain-{index}",
                "adapter": "opengl-native",
                "selector": {"source": artifact["source"], "target": "opengl"},
                "runtimeAdapter": {"dispatch": {"workgroupCount": [2, 1, 1]}},
                "inputs": data,
                "expectedOutputs": [value(name, -1.5 * scale, 0.5 * scale, 9.0)],
            }
        )
    manifest = {
        "kind": "crosstl-project-runtime-test-manifest",
        "adapters": [
            {
                "id": "opengl-native",
                "executor": "opengl",
                "adapterKind": "opengl-native-runtime",
            }
        ],
        "tests": cases,
    }
    report = project.verify_runtime_test_manifest(
        artifacts, manifest, executors={"opengl": adapter}, project_root=tmp_path
    )
    assert report["summary"]["passedCount"] == len(cases), report["results"]
