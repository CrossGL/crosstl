"""WGSL output runs on a WebGPU device through the runtime parity adapter (issue #1424)."""

from __future__ import annotations

import os

import pytest

import crosstl
from crosstl.project import (
    WebGPUComputeRuntime,
    WebGPURuntimeParityAdapter,
    native_runtime_parity_adapter,
    verify_runtime_test_manifest,
)
from crosstl.project.runtime_verification import RUNTIME_TEST_MANIFEST_KIND

KERNEL = """#include <metal_stdlib>
using namespace metal;
constant uint tile [[function_constant(3)]];
struct Params { float scale; float offset; };
[[kernel]] void run(device const float* a [[buffer(0)]], device float* b [[buffer(1)]],
                    constant Params& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  b[i] = a[i] * p.scale + p.offset + float(tile);
}
"""
BINDINGS = [
    {"name": "a", "kind": "buffer", "binding": 0, "access": "read"},
    {"name": "b", "kind": "buffer", "binding": 1, "access": "read_write"},
    {"name": "p", "kind": "constant-buffer", "binding": 2, "access": "read"},
]


def _value(name, values, **fields):
    return {
        "name": name,
        "kind": "buffer",
        "dtype": "float32",
        "shape": [len(values)],
        "values": values,
        **fields,
    }


def _verify(tmp_path, adapter, *, code=None, bindings=BINDINGS, inputs=None, **fixture):
    source = tmp_path / "run.metal"
    source.write_text(KERNEL)
    artifact = tmp_path / "out" / "run.wgsl"
    artifact.parent.mkdir()
    artifact.write_text(code or crosstl.translate(str(source), backend="wgsl"))
    test = {
        "id": "run",
        "adapter": "webgpu",
        "selector": {"source": "run.metal", "target": "wgsl"},
        "inputs": inputs or [_value("a", [1.0, 2.0, 3.0]), _value("p", [2.0, 0.5])],
        "expectedOutputs": [_value("b", [9.5, 11.5, 13.5])],
        **fixture,
    }
    report = {
        "kind": "crosstl-project-portability-report",
        "project": {"root": str(tmp_path), "targets": ["wgsl"]},
        "artifacts": [
            {
                "source": "run.metal",
                "path": "out/run.wgsl",
                "target": "wgsl",
                "sourceBackend": "metal",
                "status": "translated",
                "entryPoints": [
                    {
                        "name": "compute_main",
                        "stage": "compute",
                        "workgroupSize": [1, 1, 1],
                    }
                ],
                "resourceBindings": bindings,
                "specializationConstants": [
                    {"name": "tile", "id": 3, "dtype": "uint32", "value": 7}
                ],
                "dispatch": {
                    "entryPoint": "compute_main",
                    "workgroupCount": [3, 1, 1],
                    "workgroupSize": [1, 1, 1],
                },
            }
        ],
    }
    manifest = {
        "kind": RUNTIME_TEST_MANIFEST_KIND,
        "adapters": [
            {
                "id": "webgpu",
                "executor": "wgsl",
                "adapterKind": "webgpu-runtime-parity",
                "platformRequirements": {"requiredTools": []},
            }
        ],
        "tests": [test],
    }
    verified = verify_runtime_test_manifest(
        report, manifest, executors={"wgsl": adapter}
    )
    return verified["results"][0]


@pytest.fixture(scope="module")
def runtime():
    runtime = WebGPUComputeRuntime()
    availability = runtime.is_available(None, None)
    if not availability.available:
        if os.environ.get("CROSSTL_REQUIRE_WEBGPU_EXECUTION") == "1":
            pytest.fail(availability.reason)
        pytest.skip(availability.reason)
    return runtime


def test_a_translated_kernel_runs_with_its_constants_and_uniforms(tmp_path, runtime):
    result = _verify(tmp_path, WebGPURuntimeParityAdapter(runtime))
    assert result["status"] == "passed", result
    details = result["executor"]["details"]["webgpuRuntime"]
    assert details["workgroupCount"] == [3, 1, 1]
    assert details["bufferCount"] == 3


def test_a_wrong_value_fails_the_comparison(tmp_path, runtime):
    result = _verify(
        tmp_path,
        WebGPURuntimeParityAdapter(runtime),
        expectedOutputs=[_value("b", [9.5, 11.5, 14.0])],
    )
    assert result["status"] == "comparison-failed"


def test_an_invalid_shader_is_a_runtime_failure(tmp_path, runtime):
    code = """@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read_write> b: array<f32>;
@group(0) @binding(2) var<uniform> p: vec2<f32>;
@compute @workgroup_size(1) fn compute_main() { b[0] = a[0] + 1u; }
"""
    result = _verify(tmp_path, WebGPURuntimeParityAdapter(runtime), code=code)
    assert result["status"] == "runtime-failed", result
    assert result["failurePhase"] == "runtime-dispatch"


def _shared(offset, size, total=1024):
    return {
        "id": "all",
        "byteOffset": offset,
        "byteLength": size,
        "allocationByteLength": total,
    }


@pytest.mark.parametrize("offset", (256, 4))
def test_views_of_one_allocation(tmp_path, runtime, offset):
    """``a`` and the uniform ``p`` lie in one buffer, at offsets that the device can bind."""
    values = [
        _value("a", [1.0, 2.0, 3.0], allocation=_shared(0, 12)),
        _value("p", [2.0, 0.5], allocation=_shared(offset, 8)),
    ]
    result = _verify(tmp_path, WebGPURuntimeParityAdapter(runtime), inputs=values)
    if offset == 256:
        assert result["status"] == "passed", result
    else:
        assert result["failurePhase"] == "runtime-setup", result
        assert "allocation-view-misaligned" in str(result)


@pytest.mark.parametrize(
    "bindings, reason",
    [
        (
            [*BINDINGS[:2], {**BINDINGS[2], "binding": 5}],
            "buffer-binding-undeclared",
        ),
        (
            [{**BINDINGS[1], "binding": 0}, {**BINDINGS[0], "binding": 1}, BINDINGS[2]],
            "resource-access-mismatch",
        ),
    ],
    ids=("undeclared", "read-only-output"),
)
def test_bindings_are_checked_against_the_shader(tmp_path, runtime, bindings, reason):
    result = _verify(tmp_path, WebGPURuntimeParityAdapter(runtime), bindings=bindings)
    assert result["status"] == "runtime-failed", result
    assert result["failurePhase"] == "runtime-setup"
    assert reason in str(result)


def test_a_missing_package_is_reported_as_unavailable(tmp_path):
    def load(name):
        raise ImportError(name)

    adapter = WebGPURuntimeParityAdapter(WebGPUComputeRuntime(module_loader=load))
    result = _verify(tmp_path, adapter)
    assert result["status"] == "unavailable"
    assert result["executor"]["details"]["reasonKind"] == "dependency-unavailable"


def test_the_factory_accepts_the_names_of_the_target():
    for name in ("wgsl", "webgpu"):
        adapter = native_runtime_parity_adapter(name)
        assert isinstance(adapter, WebGPURuntimeParityAdapter)
        assert adapter.runtime.name == "webgpu-compute-runtime"
