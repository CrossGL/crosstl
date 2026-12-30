"""A pointer passed by reference comes back from its function as the function left it.

``void advance(device const uint*& p, uint n) { p += n; }`` moves its caller's pointer. Outputs without pointers pass
the index of ``p`` as an ``inout`` parameter. Two such parameters that a call gives the same pointer share one index,
because ``inout`` copies. Each kernel runs on Vulkan and the stored words are compared with what C++ gives.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.directx_pointer_alias_errors import (
    DirectXResourcePointerAliasError,
)
from crosstl.translator.codegen.opengl_values import OpenGLStoragePointerError
from crosstl.translator.codegen.pointer_reinterpret import PointerReinterpretationError
from crosstl.translator.codegen.slang_refusals import SlangLoweringRefused
from crosstl.translator.codegen.spirv_refusals import SpirvLoweringRefused
from crosstl.translator.refusals import WGSLRefusal
from tests.test_translator.test_memory_views import TARGETS, _results, _translate

HELPERS = """#include <metal_stdlib>
using namespace metal;
void advance(device const uint*& p, uint n) { p += n; }
void advance_local(thread uint*& p, uint n) { p += n; }
void advance_shared(threadgroup uint*& p, uint n) { p += n; }
void twice(device const uint*& p) { advance(p, 1); advance(p, 2); }
uint next(device const uint*& p) { return *p++; }
void place(device const uint*& p, device const uint* start) { p = start + 1; }
void pair(device const uint*& a, device const uint*& b, device uint* out) {
  b += 1;
  out[0] = a[0];
  a += 2;
  out[1] = b[0];
}
void peek(device const uint*& a, device const uint*& b, device uint* out) { b += 1; out[0] = a[0]; }
uint first(thread uint values[4]) { thread uint* p = values; return p[1]; }
"""
KERNEL = """kernel void run(device const uint* data [[buffer(0)]], device const uint* other [[buffer(1)]],
                device uint* outp [[buffer(2)]]) {
  %s
}
"""
DATA = [10, 20, 30, 40, 50, 60]
CASES = {
    "step": (
        "device const uint* q = data + 1; advance(q, 2); outp[0] = q[0]; advance(q, 1); outp[1] = *q;",
        [40, 50, 0, 0],
    ),
    "read": (
        "device const uint* q = data; uint a = next(q); uint b = next(q); outp[0] = a; outp[1] = b; outp[2] = q[0];",
        [10, 20, 30, 0],
    ),
    "passed-on": (
        "device const uint* q = data; twice(q); outp[0] = q[0];",
        [40, 0, 0, 0],
    ),
    "assigned": (
        "device const uint* q = data; place(q, data + 3); outp[0] = q[0];",
        [50, 0, 0, 0],
    ),
    "buffer": ("advance(data, 2); outp[0] = data[0];", [30, 0, 0, 0]),
    "two": (
        "device const uint* q = data; device const uint* r = data + 1; pair(q, r, outp); outp[2] = q[0]; "
        "outp[3] = r[0];",
        [10, 30, 30, 30],
    ),
    "one-twice": (
        "device const uint* q = data; pair(q, q, outp); outp[2] = q[0];",
        [20, 40, 40, 0],
    ),
    "read-beside-moved": (
        "device const uint* q = data + 2; peek(q, q, outp); outp[2] = q[0];",
        [40, 0, 40, 0],
    ),
    "local": (
        "uint mem[4] = {7, 8, 9, 10}; mem[1] = data[0]; thread uint* q = mem; advance_local(q, 1); outp[0] = q[0]; "
        "q[1] = 5; advance_local(q, 1); outp[1] = q[0]; outp[2] = first(mem);",
        [10, 5, 10, 0],
    ),
    "workgroup": (
        "threadgroup uint mem[4]; for (uint i = 0; i < 4; i++) mem[i] = data[i] + 1; threadgroup uint* q = mem; "
        "advance_shared(q, 3); outp[0] = q[0];",
        [41, 0, 0, 0],
    ),
}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("case", CASES)
def test_a_pointer_keeps_the_changes_of_a_function(tmp_path, target, case):
    body, expected = CASES[case]
    source = HELPERS + KERNEL % body
    buffers = [DATA, [1, 2, 3, 4], [0] * 4]
    assert _results(tmp_path, target, source, ".metal", buffers)[2] == expected


@pytest.mark.parametrize("target", TARGETS)
def test_a_function_places_a_pointer_in_another_buffer(tmp_path, target):
    place = (
        "void place(device const uint*& p, device const uint* start) { p = start + 1; }"
    )
    body = (
        "device const uint* q = data; outp[1] = q[0]; place(q, other); outp[0] = q[0];"
    )
    source = HELPERS[: HELPERS.index("void advance")] + place + KERNEL % body
    buffers = [DATA, [1, 2, 3, 4], [0] * 4]
    results = _results(tmp_path, target, source, ".metal", buffers)
    assert results[2] == [2, DATA[0], 0, 0]


@pytest.mark.parametrize("target", TARGETS)
def test_a_pointer_placed_by_a_condition_of_a_loop_is_refused(tmp_path, target):
    place = (
        "uint place(device const uint*& p, device const uint* start, uint n) "
        "{ p = start + n; return p[0]; }"
    )
    body = (
        "device const uint* q = data; uint n = 0; "
        "while (n < 3 && place(q, other, n) < 3) n++; outp[0] = q[0];"
    )
    source = HELPERS[: HELPERS.index("void advance")] + place + KERNEL % body
    refusals = (
        DirectXResourcePointerAliasError,
        OpenGLStoragePointerError,
        PointerReinterpretationError,
        SlangLoweringRefused,
        SpirvLoweringRefused,
        WGSLRefusal,
    )
    with pytest.raises(refusals):
        _translate(tmp_path, source, target)


def test_a_pointer_that_never_changes_stays_a_value(tmp_path):
    path = tmp_path / "kernel.metal"
    source = "uint read(device const uint*& p, uint i) { return p[i]; }\n"
    body = "device const uint* q = data + 1; outp[0] = read(q, 2);"
    path.write_text(HELPERS + source + KERNEL % body)
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    assert "ptr<function" not in code.split("fn compute_main")[1], code


def test_an_index_never_takes_the_name_of_another_kernels_buffer(tmp_path):
    """HLSL binds the buffers of two kernels to one register only where neither uses the other's name.

    A buffer that its own kernel leaves alone belongs to that kernel too.
    """
    path = tmp_path / "kernels.metal"
    path.write_text("""#include <metal_stdlib>
using namespace metal;
void add(device float* at, device const uint* offsets, float value) {
  device const uint* items = offsets + 1;
  atomic_fetch_add_explicit((device atomic_uint*)at + items[0], as_type<uint>(value), memory_order_relaxed);
}
float first_of(device const float* values, device const uint* offsets) { return values[offsets[1]]; }
kernel void read(device const float* items [[buffer(1)]], device const uint* offsets [[buffer(3)]],
                 device float* outputs [[buffer(2)]]) { outputs[0] = first_of(items + 1, offsets); }
kernel void write(device const float* unused [[buffer(3)]], device float* items [[buffer(2)]],
                  device const uint* offsets [[buffer(1)]]) {
  add(items + 2, offsets + 3, 1.0);
}
""")
    code = crosstl.translate(str(path), backend="directx", format_output=False)
    assert not re.search(r"\bint (?:items|offsets)\b", code), code
    if shutil.which("dxc") is None:
        return
    (tmp_path / "kernels.hlsl").write_text(code)
    for entry in re.findall(r"\[numthreads\(.*?\)\]\s*void (\w+)\(", code):
        command = ["dxc", "-T", "cs_6_2", "-E", entry, "kernels.hlsl", "-Fo", "out"]
        run = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
        assert run.returncode == 0, run.stderr + code
