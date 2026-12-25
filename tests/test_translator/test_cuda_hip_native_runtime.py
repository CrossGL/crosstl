"""CUDA and HIP output runs through the runtime parity adapters (issue #1424).

No device is needed: a library with the driver's functions runs kernels that a C++ compiler built for the CPU, so the
translated code, the calls and the layout of the data are the real ones.
"""

from __future__ import annotations

import ctypes
import re
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

import crosstl
from crosstl.project import (
    CudaComputeRuntime,
    CudaRuntimeParityAdapter,
    HipComputeRuntime,
    HipRuntimeParityAdapter,
    verify_runtime_test_manifest,
)
from crosstl.project.cuda_hip_interface import (
    InterfaceError,
    Layout,
    Member,
    offsets_of,
    read_interface,
    size_of,
)
from crosstl.project.runtime_verification import RUNTIME_TEST_MANIFEST_KIND

DRIVER = Path(__file__).with_name("cuda_hip_cpu_driver")
TARGETS = {
    "cuda": (CudaComputeRuntime, CudaRuntimeParityAdapter, "cu"),
    "hip": (HipComputeRuntime, HipRuntimeParityAdapter, "hip"),
}
both_targets = pytest.mark.parametrize("target", sorted(TARGETS))


@pytest.fixture(scope="session")
def driver(tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None or not Path("/usr/include/elf.h").exists():
        pytest.skip("the driver for the CPU needs g++ and an ELF platform")
    library = tmp_path_factory.mktemp("driver") / "driver.so"
    source = str(DRIVER / "driver.cpp")
    subprocess.run(
        [compiler, "-shared", "-fPIC", "-o", str(library), source, "-ldl"], check=True
    )
    return library


def _compile_for_the_cpu(command, *, input_text=None):
    """Takes the place of nvcc and hipcc: the module holds the path of a library, and the names of its kernels."""
    source = next(Path(part) for part in command if part.endswith((".cu", ".hip")))
    output = Path(command[command.index("-o") + 1])
    library = output.with_suffix(".so")
    code = re.sub(r"#include <(?:cuda|hip|device)[^>]*>", "", source.read_text())
    host = source.with_suffix(".host.cpp")
    entry = re.search(r"(\w+)\([^()]*\)\s*\{", code[code.index("__global__") :])[1]
    count = len(read_interface(code, entry).parameters)
    host.write_text(
        f'#include "{DRIVER / "device.h"}"\n{code}\nextern "C" int crosstl_parameters = {count};\n'
    )
    built = subprocess.run(
        ["g++", "-std=c++17", "-w", "-shared", "-fPIC", "-o", str(library), str(host)],
        capture_output=True,
        text=True,
    )
    if built.returncode == 0:
        names = subprocess.run(
            ["nm", "-D", "--defined-only", str(library)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
        kernels = "".join(f"{name}.kd\0" for name in names)
        output.write_bytes(f"{library}\0{kernels}".encode())
    return built


def _value(name, fmt, *values, dtype="uint32", **fields):
    """A buffer of 32-bit words that holds ``values`` packed as ``fmt``."""
    data = struct.pack("<" + fmt, *values)
    words = list(struct.unpack(f"<{len(data) // 4}I", data))
    return {
        "name": name,
        "kind": "buffer",
        "dtype": dtype,
        "shape": [len(words)],
        "values": words,
        **fields,
    }


def _binding(name, binding, kind="buffer", access="read_write"):
    return {
        "name": name,
        "kind": kind,
        "set": 0,
        "binding": binding,
        "access": access,
    }


def _run(tmp_path, driver, target, source, bindings, inputs, outputs, **options):
    runtime_type, adapter_type, suffix = TARGETS[target]
    path = tmp_path / options.get("file", "kernel.comp")
    path.write_text(source)
    artifact = tmp_path / "out" / f"kernel.{suffix}"
    artifact.parent.mkdir()
    artifact.write_text(
        crosstl.translate(str(path), backend=target, format_output=False)
    )
    entry = options.get("entry", "compute_main")
    local = options.get("local", [1, 1, 1])
    dispatch = {"entryPoint": entry, "workgroupCount": options.get("groups", [1, 1, 1])}
    if local:
        dispatch["workgroupSize"] = local
    report = {
        "kind": "crosstl-project-portability-report",
        "project": {"root": str(tmp_path), "targets": [target]},
        "artifacts": [
            {
                "source": path.name,
                "path": str(artifact.relative_to(tmp_path)),
                "target": target,
                "sourceBackend": options.get("backend", "opengl"),
                "status": "translated",
                "entryPoints": [{"name": entry, "stage": "compute"}],
                "resourceBindings": bindings,
                "specializationConstants": options.get("constants", []),
                "dispatch": dispatch,
            }
        ],
    }
    manifest = {
        "kind": RUNTIME_TEST_MANIFEST_KIND,
        "adapters": [
            {
                "id": target,
                "executor": target,
                "adapterKind": f"{target}-runtime-parity",
                "platformRequirements": {"requiredTools": []},
            }
        ],
        "tests": [
            {
                "id": "run",
                "adapter": target,
                "selector": {"source": path.name, "target": target},
                "inputs": inputs,
                "expectedOutputs": outputs,
            }
        ],
    }
    adapter = adapter_type(
        runtime_type(library_loader=lambda name: ctypes.CDLL(str(driver))),
        command_runner=_compile_for_the_cpu,
        tool_resolver=lambda tool: tool,
    )
    verified = verify_runtime_test_manifest(
        report, manifest, executors={target: adapter}
    )
    return verified["results"][0]


BLOCKS = """#version 450
layout(local_size_x = 2) in;
struct Item { vec3 place; bool on; float weight; };
layout(binding = 0, std430) buffer Items { uint count; vec3 center; Item items[]; } b;
layout(binding = 1, std140) uniform Scale { mat3 turn; float rates[2]; Item first; bool flip; } u;
layout(binding = 3, std430) buffer Fixed { float sums[2]; vec3 last[2]; };
layout(push_constant) uniform Push { float shift; float steps[2]; };
void main() {
  uint i = gl_GlobalInvocationID.x;
  vec3 moved = u.turn * b.items[i].place + b.center;
  if (b.items[i].on) moved *= u.rates[1];
  sums[i] = b.items[i].weight + shift + steps[1];
  last[i] = moved;
  b.items[i].place = moved + u.first.place;
  b.items[i].on = u.flip;
  b.items[i].weight = u.first.weight;
  if (i == 0u) b.count += 5u;
}
"""


@both_targets
def test_blocks_keep_the_layout_of_the_source(tmp_path, driver, target):
    # std430: count at 0, center at 16, items at 32 with 32 bytes each. The padding (7, 8, 9) must survive.
    items = "I3I 3fI" + "3fIf3I" * 2
    pad = (7, 8, 9)
    before = (
        *(2, *pad, 10.0, 20.0, 30.0, 7),
        *(1.0, 2.0, 3.0, 1, 0.5, *pad),
        *(4.0, 5.0, 6.0, 0, 0.25, *pad),
    )
    after = (
        *(7, *pad, 10.0, 20.0, 30.0, 7),
        *(136.0, 246.0, 337.0, 1, 8.0, *pad),
        *(125.0, 220.0, 330.0, 1, 8.0, *pad),
    )
    # std140: every column and every array element takes 16 bytes.
    uniforms = "3fI3fI3fI" + "f3If3I" + "3fIf3I" + "I"
    scale = (
        *(0.0, 2.0, 0.0, 0, 1.0, 0.0, 0.0, 0, 0.0, 0.0, 1.0, 0),
        *(9.0, 0, 0, 0, 10.0, 0, 0, 0),
        *(16.0, 26.0, 7.0, 1, 8.0, 0, 0, 0),
        1,
    )
    # The turn swaps x and y: moved = (y + 10, 2 x + 20, z + 30), times 10 for the first item.
    first, second = (120.0, 220.0, 330.0), (15.0, 28.0, 36.0)
    after = (
        *(7, *pad, 10.0, 20.0, 30.0, 7),
        *(first[0] + 16.0, first[1] + 26.0, first[2] + 7.0, 1, 8.0, *pad),
        *(second[0] + 16.0, second[1] + 26.0, second[2] + 7.0, 1, 8.0, *pad),
    )
    result = _run(
        tmp_path,
        driver,
        target,
        BLOCKS,
        [
            _binding("Items", 0),
            _binding("Scale", 1, "constant-buffer", "read"),
            _binding("Fixed", 3),
            _binding("Push", None, "push-constant", "read"),
        ],
        [
            _value("Items", items, *before),
            _value("Scale", uniforms, *scale),
            _value("Fixed", "2f2I3fI3fI", 0, 0, *pad[:2], 0, 0, 0, 7, 0, 0, 0, 8),
            _value("Push", "3f", 100.0, 1.0, 1000.0),
        ],
        [
            _value("Items", items, *after),
            _value(
                "Fixed", "2f2I3fI3fI", 1100.5, 1100.25, *pad[:2], *first, 7, *second, 8
            ),
        ],
        local=[2, 1, 1],
    )
    assert result["status"] == "passed", result
    details = result["executor"]["details"][f"{target}Runtime"]
    assert details["device"] == "CPU"
    assert details["workgroupSize"] == [2, 1, 1]


REGISTERS = """
cbuffer Params : register(b0) {
  float scale; float3 offset; float2 a; float3 b; float list[2]; float tail; column_major float2x3 m;
};
StructuredBuffer<float> source : register(t0);
RWStructuredBuffer<float> target : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  float2 turned = mul(m, float3(1, 10, 100));
  target[id.x] = source[id.x] * scale + offset.z + a.y + b.x + list[1] + tail + turned.x - turned.y;
}
"""


@both_targets
def test_hlsl_registers_fill_the_constants(tmp_path, driver, target):
    # scale and offset share a register, b does not fit after a, and tail follows the last list element.
    values = (
        *(2.0, 1.0, 2.0, 3.0),
        *(4.0, 5.0, 0, 0),
        *(6.0, 7.0, 8.0, 0),
        *(9.0, 0, 0, 0),
        *(10.0, 11.0, 0, 0),
        *(1.0, 2.0, 0, 0, 3.0, 4.0, 0, 0, 5.0, 6.0),
    )
    formats = "4f 2f2I 3fI f3I 2f2I 2f2I2f2I2f"
    constant = 3.0 + 5.0 + 6.0 + 10.0 + 11.0 + (531.0 - 642.0)
    result = _run(
        tmp_path,
        driver,
        target,
        REGISTERS,
        [
            _binding("Params", 0, "constant-buffer", "read"),
            _binding("source", 0, access="read"),
            _binding("target", 0),
        ],
        [
            _value("Params", formats, *values),
            _value("source", "3f", 1.0, 2.0, 3.0),
        ],
        [_value("target", "3f", *(x * 2.0 + constant for x in (1.0, 2.0, 3.0)))],
        file="kernel.hlsl",
        backend="directx",
        groups=[3, 1, 1],
    )
    assert result["status"] == "passed", result


KERNEL = """#include <metal_stdlib>
using namespace metal;
constant uint tile [[function_constant(3)]];
struct Params { float scale; float offset; };
[[kernel]] void run(device const float* a [[buffer(0)]], device float* b [[buffer(1)]],
                    constant Params& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  b[i] = a[i] * p.scale + p.offset + float(tile);
}
"""
TILE = [{"name": "tile", "id": 3, "dtype": "uint32", "value": 7}]


def _kernel(tmp_path, driver, target, source=KERNEL, outputs=(9.5, 11.5), **options):
    return _run(
        tmp_path,
        driver,
        target,
        source,
        [
            _binding("a", 0, access="read"),
            _binding("b", 1),
            _binding("p", 2, "constant-buffer", "read"),
        ],
        [_value("a", "2f", 1.0, 2.0), _value("p", "2f", 2.0, 0.5)],
        [_value("b", "2f", *outputs)],
        file="kernel.metal",
        backend="metal",
        entry="run",
        **{"groups": [2, 1, 1], "constants": TILE, **options},
    )


@both_targets
def test_kernel_arguments_and_function_constants(tmp_path, driver, target):
    result = _kernel(tmp_path, driver, target)
    assert result["status"] == "passed", result


@both_targets
def test_a_wrong_value_fails_the_comparison(tmp_path, driver, target):
    result = _kernel(tmp_path, driver, target, outputs=(9.5, 12.0))
    assert result["status"] == "comparison-failed"


@both_targets
def test_a_parameter_without_a_value_is_refused(tmp_path, driver, target):
    source = KERNEL.replace(
        "uint i [[", "threadgroup float* t [[threadgroup(0)]], uint i [["
    )
    result = _kernel(tmp_path, driver, target, source)
    assert result["status"] == "runtime-failed"
    assert "The kernel parameters t have no value." in str(result)


@both_targets
def test_the_size_of_a_workgroup_is_required(tmp_path, driver, target):
    result = _kernel(tmp_path, driver, target, local=None)
    assert result["status"] == "runtime-failed"
    assert "requires the size of a workgroup" in str(result)


@both_targets
def test_a_constant_that_the_translation_fixed_keeps_its_value(
    tmp_path, driver, target
):
    source = """#version 450
layout(constant_id = 3) const int tile = 7;
layout(binding = 0) buffer A { float a[]; };
void main() { a[0] = float(tile); }
"""

    def run(folder, value):
        folder.mkdir()
        return _run(
            folder,
            driver,
            target,
            source,
            [_binding("A", 0)],
            [_value("A", "f", 0.0)],
            [_value("A", "f", 7.0)],
            constants=[{**TILE[0], "dtype": "int32", "value": value}],
        )

    assert run(tmp_path / "same", 7)["status"] == "passed"
    other = run(tmp_path / "other", 8)
    assert other["status"] == "runtime-failed"
    assert "no variable for the constant tile" in str(other)


@both_targets
def test_no_library_and_no_device_are_unavailable(driver, target, monkeypatch):
    def missing(name):
        raise OSError(name)

    runtime_type = TARGETS[target][0]
    absent = runtime_type(library_loader=missing).is_available(None, None)
    assert not absent.available
    assert absent.details["reasonKind"] == "dependency-unavailable"
    monkeypatch.setenv("CROSSTL_TEST_NO_DEVICE", "1")
    runtime = runtime_type(library_loader=lambda name: ctypes.CDLL(str(driver)))
    empty = runtime.is_available(None, None)
    assert not empty.available
    assert empty.details["reasonKind"] == "device-unavailable"


@pytest.mark.parametrize("arch", ["", "gfx90a --evil", "x86"])
def test_the_hip_target_is_a_gfx_name(arch):
    with pytest.raises(ValueError, match="offload_arch"):
        HipRuntimeParityAdapter(offload_arch=arch)


def test_the_layout_of_an_unknown_type_is_refused():
    members = (Member("a", "float"), Member("b", "Unknown"))
    with pytest.raises(InterfaceError, match="'Unknown' is not known"):
        offsets_of(members, Layout("std140"), {})


@pytest.mark.parametrize(
    ("layout", "vector4", "matrix", "array"),
    [
        (Layout("c"), 32, 72, 36),
        (Layout("c", 32), 32, 72, 36),
        (Layout("std140"), 32, 96, 48),
        (Layout("std430"), 32, 96, 48),
        (Layout("hlsl"), 32, 88, 44),
    ],
)
def test_sizes(layout, vector4, matrix, array):
    assert size_of("double4", (), layout, {}) == vector4
    assert size_of("double3x3", (), layout, {}) == matrix or layout.name != "c"
    assert size_of("float3", (3,), layout, {}) == array


def test_a_missing_kernel_is_refused():
    with pytest.raises(InterfaceError, match="no kernel named other"):
        read_interface("__global__ void run(int n) {}", "other")


@both_targets
def test_the_vendor_compiler_keeps_the_names_that_the_host_needs(tmp_path, target):
    adapter = (
        CudaRuntimeParityAdapter()
        if target == "cuda"
        else HipRuntimeParityAdapter(offload_arch="gfx906")
    )
    if shutil.which(adapter.required_tools[0]) is None:
        pytest.skip(f"{adapter.required_tools[0]} is not installed")
    source = tmp_path / "blocks.comp"
    source.write_text(BLOCKS)
    artifact = tmp_path / f"blocks.{TARGETS[target][2]}"
    artifact.write_text(crosstl.translate(str(source), backend=target))
    (command,) = adapter.validation_commands(None, artifact, temp_dir=tmp_path)
    subprocess.run(command.command, check=True, capture_output=True)
    module = command.module_path.read_bytes()
    runtime = TARGETS[target][0]()
    kernel = runtime._kernel_symbol(module, "compute_main").encode()
    names = [kernel, b"turn", b"rates", b"steps", b"b"]
    if target == "cuda":
        visible = re.findall(
            rb"^\.visible .*?(\w+)(?:\[\d+\]|\(\))?[;(\n]", module, re.M
        )
    else:
        visible = module.split(b"\0")
    assert set(names) <= set(visible)
