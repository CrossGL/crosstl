"""Metal kernels of one file whose constant arguments share a name, but not a buffer number or a type."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values, run_code

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
STRUCTURES = HEADER + """
struct Scale { packed_float3 unused; float by; };
kernel void one(device float* out [[buffer(0)]], constant Scale& scale [[buffer(1)]]) { out[0] = scale.by; }
kernel void two(device float* out [[buffer(0)]], constant float& shift [[buffer(1)]],
                constant Scale& scale [[buffer(2)]]) { out[0] = scale.by * 10.0f + shift; }
"""
HALVES = HEADER + """
kernel void one(device float* out [[buffer(0)]], constant half& scale [[buffer(1)]]) { out[0] = scale; }
kernel void two(device float* out [[buffer(0)]], constant half& shift [[buffer(1)]],
                constant half& scale [[buffer(2)]]) { out[0] = scale * 10.0f + shift; }
"""
HALF_AND_FLOAT = HEADER + """
kernel void one(device float* out [[buffer(0)]], constant half& scale [[buffer(1)]]) { out[0] = scale; }
kernel void two(device float* out [[buffer(0)]], constant float& shift [[buffer(1)]],
                constant float& scale [[buffer(2)]]) { out[0] = scale * 10.0f + shift; }
"""
# In buffers that three kernels share, the last one has another structure at the same number.
SHARED = HEADER + """
struct Scale { packed_float3 unused; float by; };
struct Other { packed_float3 unused; float shift; float by; };
kernel void one(device float* out [[buffer(0)]], constant Scale& args [[buffer(1)]]) { out[0] = args.by; }
kernel void three(device float* out [[buffer(0)]], constant Scale& args [[buffer(1)]]) { out[0] = -args.by; }
kernel void two(device float* out [[buffer(0)]], constant Other& args [[buffer(1)]]) {
    out[0] = args.by * 10.0f + args.shift;
}
"""
HALF_3, HALF_4 = 0x4200, 0x4400


def translated(tmp_path, source, target):
    path = tmp_path / "kernels.metal"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ["vulkan", "wgsl"])
@pytest.mark.parametrize(
    "source, constants",
    [
        (STRUCTURES, [("f", [4.0]), ("f", [0.0, 0.0, 0.0, 3.0])]),
        (HALVES, [("H", [HALF_4, 0]), ("H", [HALF_3, 0])]),
        (HALF_AND_FLOAT, [("f", [4.0]), ("f", [3.0])]),
        (SHARED, [("f", [0.0, 0.0, 0.0, 4.0, 3.0])]),
    ],
    ids=["structures", "halves", "half-and-float", "shared"],
)
def test_the_second_kernel_reads_its_own_buffers(tmp_path, source, constants, target):
    code = translated(tmp_path, source, target)
    name = "two"
    if target == "wgsl":
        from tools.coverage import execution, validators

        if not (validators.available("wgsl") and validators.command("spirv-as")):
            pytest.skip("needs the WGSL compiler and SPIR-V tools")
        # WGSL assigns stage names in source order. The last kernel is
        # always two, including the file with three kernels.
        name = re.findall(r"@compute\s+@workgroup_size\([^)]+\)\s+fn (\w+)", code)[-1]
        code = execution.as_spirv("wgsl", code)
    entries = re.findall(r"^\s*OpEntryPoint .*\n", code, re.M)
    (second,) = (entry for entry in entries if f'"{name}"' in entry)
    rest = "".join(entry for entry in entries if entry != second)
    code = code.replace("".join(entries), second + rest)
    # A uniform block takes 16 bytes at least.
    constants = [
        (kind, values + [0] * (16 // (2 if kind == "H" else 4) - len(values)))
        for kind, values in constants
    ]
    buffers = [("f", [0.0]), *constants]
    assert run_code(tmp_path, None, code, buffers, 1)[0] == [34.0]


@pytest.mark.parametrize("source", [STRUCTURES, HALVES, HALF_AND_FLOAT, SHARED])
@pytest.mark.parametrize("target", ["wgsl", "slang", "rust", "directx"])
def test_other_targets_take_the_kernels(tmp_path, source, target):
    code = translated(tmp_path, source, target)
    if target == "wgsl":
        assert code.count("@compute") == source.count("kernel void")
    else:
        assert "two" in code


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "slang", "directx", "rust"])
def test_a_variable_hides_a_constant_in_its_own_braces(tmp_path, target):
    source = HEADER + """
struct Narrow { half a; short b; };
kernel void k(device float* o [[buffer(0)]], constant Narrow& s [[buffer(1)]], constant half& t [[buffer(2)]]) {
    float r = s.a + s.b + float(t);
    { Narrow s = {4.0h, 5}; half t = 7.0h; r += s.a * 10 + s.b * 100 + float(t) * 1000; }
    o[0] = r;
}
"""
    buffers = [("f", [0.0]), ("H", [HALF_3, 2] + [0] * 6), ("H", [HALF_4] + [0] * 7)]
    stored = kernel_values(tmp_path, source, target, buffers, 1)
    assert stored[0] == [7549.0]
