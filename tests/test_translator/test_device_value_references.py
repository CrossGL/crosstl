"""A Metal ``device T& p [[buffer(n)]]`` argument of any plain type is one element of a storage buffer.

Only structures were bound as buffers on every target. A scalar, a vector or an atomic became an ``Input`` variable in
SPIR-V and a plain ``main`` parameter in WGSL, so the shader read nothing the host had bound and its writes were
lost; Rust, Slang, CUDA and HIP refused the kernel. A structure with a ``float3`` was read at std430 offsets, not at
Metal's.
"""

from __future__ import annotations

import pytest

import crosstl
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool
from tools.coverage import execution, validators

KERNEL = """
#include <metal_stdlib>
using namespace metal;
void add(device int& total, int amount) { total += amount; }
kernel void k(device int& total [[buffer(0)]], const device float4& factors [[buffer(1)]],
              device atomic_uint& count [[buffer(2)]], device float* out [[buffer(3)]],
              device packed_float3& last [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    atomic_fetch_add_explicit(&count, 1u, memory_order_relaxed);
    if (i == 1) {
        total += 3;
        add(total, 4);
        last = packed_float3(factors.xyz);
        last.y = 9.0f;
    }
    out[i] = factors[i] * float(i + 1);
}
"""

PLACED = """
#include <metal_stdlib>
using namespace metal;
struct Body { float3 position; float mass; packed_float3 velocity; float charge; };
kernel void k(device Body& body [[buffer(0)]], const device Body* bodies [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    if (i == 1) {
        body.mass = bodies[i].mass + body.velocity.y;
        body.charge = bodies[i].charge;
    }
}
"""


def translate(tmp_path, source, backend):
    path = tmp_path / "kernel.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def run(tmp_path, target, code, buffers):
    if not (
        validators.available(target)
        and validators.command("spirv-as")
        and validators.command("spirv-dis")
    ):
        pytest.skip(f"no {target} compiler is installed")
    assembly = execution.as_spirv(target, code)
    assert assembly, code
    text, binary = tmp_path / "out.spvasm", tmp_path / "out.spv"
    text.write_text(assembly, encoding="utf-8")
    run_tool(["spirv-as", "--target-env", "spv1.3", str(text), "-o", str(binary)])
    return run_compute(tmp_path, binary, buffers)


@pytest.mark.parametrize("target", ["glsl", "hlsl", "slang", "wgsl", "spirv", "rust"])
def test_references_read_and_write_the_buffers(tmp_path, target):
    code = translate(tmp_path, KERNEL, target)
    total, factors, count, out, last = run(
        tmp_path,
        target,
        code,
        [
            ("i", [10, 0]),
            ("f", [0.5, 1.5, 2.5, 3.5]),
            ("I", [5]),
            ("f", [0.0, 0.0]),
            ("f", [0.0] * 4),
        ],
    )
    assert total == [17, 0]
    assert factors == [0.5, 1.5, 2.5, 3.5]
    assert count == [7]
    assert out == [0.5, 3.0]
    assert last[:3] == [0.5, 9.0, 2.5]


@pytest.mark.parametrize("target", ["glsl", "hlsl", "slang", "wgsl", "spirv"])
def test_a_structure_reference_keeps_metal_offsets(tmp_path, target):
    code = translate(tmp_path, PLACED, target)
    # position at 0, mass at 16, velocity at 20, charge at 32, and 48 bytes per element.
    body, bodies = run(
        tmp_path,
        target,
        code,
        [("f", [float(n) for n in range(12)]), ("f", [100.0 + n for n in range(24)])],
    )
    assert body == [0, 1, 2, 3, 116 + 6, 5, 6, 7, 120, 9, 10, 11]
    assert bodies == [100.0 + n for n in range(24)]


@pytest.mark.parametrize("target", ["cuda", "hip", "mojo"])
def test_pointer_languages_take_a_pointer(tmp_path, target):
    code = translate(tmp_path, KERNEL, target)
    assert "total[0" in code


def test_metal_keeps_the_references(tmp_path):
    code = translate(tmp_path, KERNEL, "metal")
    assert "device int &total [[buffer(0)]]" in code.replace("int& ", "int &")
    assert "buffer_layout" not in translate(tmp_path, PLACED, "metal")
