"""The entry points that use each reflected constant and resource of a file with several kernels."""

import shutil

import pytest

import crosstl
from crosstl.project.entry_ownership import source_users
from crosstl.project.host_reflection import (
    REFLECTION_AMBIGUOUS_BINDING,
    reflect_target_host_interface,
)
from crosstl.project.runtime_verification import (
    RUNTIME_TEST_MANIFEST_KIND,
    plan_runtime_test_manifest,
)

KERNELS = """#include <metal_stdlib>
using namespace metal;
constant int scale [[function_constant(0)]];
constant int offset [[function_constant(1)]];
constant int count [[function_constant(2)]];
constant int spare [[function_constant(3)]];
constant bool wide = scale > 2;
int moved(int value) { return value + offset; }
int scaled(int value) { return wide ? value * scale : value; }
kernel void first(device int* a [[buffer(0)]], uint id [[thread_position_in_grid]]) {
    a[id] = moved(scaled(int(id)));
}
kernel void second(device int* b [[buffer(0)]], constant int& n [[buffer(1)]],
                   uint id [[thread_position_in_grid]]) {
    int local[4];
    for (int i = 0; i < count; i++) local[i % 4] = moved(i);
    b[id] = local[id % 4] + n;
}
"""
SUFFIXES = {"metal": ".metal", "directx": ".hlsl", "vulkan": ".spvasm"}

HLSL = """
#define LIMIT 4
#define SCALED(x) ((x) * factor)
#if defined(HOST_SIZE)
static const int size = HOST_SIZE;
#else
static const int size = 2;
#endif
static const float factor = 2.0;
static const float table[size] = { 1.0, 2.0 };
struct Item { float4 value; float extent[LIMIT]; };
cbuffer Args : register(b0) { float bias; int counts[2]; };
ConstantBuffer<Item> item : register(b1);
StructuredBuffer<Item> items : register(t0, space1);
RWStructuredBuffer<float> results : register(u0);
float helper(float x);
float helper(float x) { return x + bias; }
float4 weighted(Item i) { return i.value * table[0]; }
[numthreads(size, 1, 1)]
void A(uint3 id : SV_DispatchThreadID) { results[id.x] = SCALED(helper(1.0)); }
[numthreads(1, 1, 1)]
void B(uint3 id : SV_DispatchThreadID) { results[id.x] = weighted(items[0]).x; }
[shader("pixel")]
float4 C(float4 p : SV_Position) : SV_Target { return item.value; }
"""


def _reflect(tmp_path, target):
    source = tmp_path / "kernels.metal"
    source.write_text(KERNELS)
    code = crosstl.translate(str(source), backend=target)
    artifact = tmp_path / f"artifact{SUFFIXES[target]}"
    artifact.write_text(code)
    if target == "vulkan" and shutil.which("spirv-as") is None:
        assert code.lstrip().startswith(";")
    return reflect_target_host_interface(artifact, target=target)


def _owners(records):
    return {
        record["name"]: (
            record["metadata"].get(
                "entryPoints", [record["metadata"].get("entryPoint")]
            )
        )
        for record in records
    }


@pytest.mark.parametrize("target", sorted(SUFFIXES))
def test_constants_and_resources_name_the_kernels_that_use_them(tmp_path, target):
    record = _reflect(tmp_path, target)
    first, second = (entry["name"] for entry in record["entryPoints"])

    assert _owners(record["specializationConstants"]) == {
        "scale": [first],
        "offset": [first, second],
        "count": [second],
        "spare": [],
    }
    scopes = {
        constant["name"]: constant["metadata"]["entryPointScope"]
        for constant in record["specializationConstants"]
    }
    assert scopes == {
        "scale": "entry-point",
        "offset": "shared",
        "count": "entry-point",
        "spare": "unused",
    }
    resources = _owners(record["resources"])
    assert resources.pop("a") == [first]
    assert resources.pop("b") == [second]
    assert list(resources.values()) == [[second]]


@pytest.mark.parametrize("target", sorted(SUFFIXES))
def test_a_kernel_asks_the_host_only_for_its_own_constants(tmp_path, target):
    record = _reflect(tmp_path, target)
    first, second = (entry["name"] for entry in record["entryPoints"])
    report = {
        "kind": "crosstl-project-portability-report",
        "project": {"root": str(tmp_path), "targets": [target]},
        "artifacts": [
            {
                "source": "kernels.metal",
                "path": f"artifact{SUFFIXES[target]}",
                "target": target,
                "sourceBackend": "metal",
                "status": "translated",
                "hostInterface": record,
            }
        ],
    }
    tests = [
        {
            "id": entry,
            "selector": {"source": "kernels.metal", "target": target},
            "entryPoint": entry,
            "inputs": [],
            "expectedOutputs": [],
        }
        for entry in (first, second)
    ]
    plan = plan_runtime_test_manifest(
        report,
        {"kind": RUNTIME_TEST_MANIFEST_KIND, "tests": tests},
        project_root=tmp_path,
    )

    asked = {}
    for case in plan["testCases"]:
        codes = {item["code"].rpartition(".")[2] for item in case["diagnostics"]}
        assert not {code for code in codes if code.endswith("scope-ambiguous")}
        constants = case["runtimeAdapter"]["specializationConstants"]
        asked[case["fixture"]] = [item["name"] for item in constants]
    assert asked == {first: ["scale", "offset"], second: ["offset", "count"]}


@pytest.mark.parametrize(("second", "clashes"), [("2.0", False), ("a[0]", True)])
def test_a_register_may_serve_two_kernels(tmp_path, second, clashes):
    artifact = tmp_path / "kernels.hlsl"
    artifact.write_text(f"""
RWStructuredBuffer<float> a : register(u0);
RWStructuredBuffer<float> b : register(u0);
[numthreads(1, 1, 1)] void First() {{ a[0] = 1.0; }}
[numthreads(1, 1, 1)] void Second() {{ b[0] = {second}; }}
""")
    record = reflect_target_host_interface(artifact, target="directx")
    assert (REFLECTION_AMBIGUOUS_BINDING in record["diagnostics"]) == clashes


def test_names_are_followed_through_macros_blocks_and_initializers():
    users = source_users(HLSL, ["A", "B", "C"])

    names = {"size", "factor", "table", "bias", "Args", "item", "items", "LIMIT"}
    assert {entry: found & names for entry, found in users.items()} == {
        "A": {"size", "factor", "bias", "Args"},
        "B": {"size", "table", "items", "LIMIT"},
        "C": {"item", "LIMIT"},
    }


@pytest.mark.parametrize(
    ("source", "entries"),
    [
        ("void A() { if (x) { }", ["A"]),
        ("void A() { }", ["A", "B"]),
        ("void main() { } void main() { }", ["main", "main"]),
    ],
)
def test_files_that_cannot_be_divided_have_no_owners(source, entries):
    assert source_users(source, entries) is None
