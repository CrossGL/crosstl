"""Buffer references in Metal, CUDA, HIP and OpenCL C output, which read device memory through pointers.

The OpenCL C kernel runs on the host: clang compiles it for this machine, where an address is a pointer.
"""

import ctypes
import platform
import re
import shutil
import struct
import subprocess
import sys

import pytest

import crosstl
from crosstl.translator.semantics.device_addresses import DeviceAddressError
from tests.test_translator.test_device_addresses import (
    BODIES,
    HEADER,
    HLSL_ADDRESSES,
    SLANG_POINTERS,
)
from tools.coverage import validators

POINTER_TARGETS = ["metal", "cuda", "hip", "opencl"]
PROGRAMS = {
    **{
        name: (f"{HEADER}void main() {{ {body} }}\n", "comp")
        for name, body in BODIES.items()
    },
    "slang": (SLANG_POINTERS, "slang"),
    "hlsl": (HLSL_ADDRESSES, "hlsl"),
}
# What an OpenCL C 1.2 device provides and the host does not.
HOST = """
#define ATOMIC(name, type, expression) \\
    type __attribute__((overloadable)) name(volatile __global type* p, type v) \\
    { type old = *p; *p = (expression); return old; }
ATOMIC(atomic_add, uint, old + v)
ATOMIC(atomic_min, int, old < v ? old : v)
uint __attribute__((overloadable)) atomic_cmpxchg(volatile __global uint* p, uint c, uint v)
{ uint old = *p; if (old == c) *p = v; return old; }
int __attribute__((overloadable)) __attribute__((const)) all(int2 v) { return (v.x & v.y) < 0; }
size_t __attribute__((overloadable)) __attribute__((const)) get_global_id(uint d) { return 0; }
"""


def _translate(tmp_path, source, extension, target):
    path = tmp_path / f"source.{extension}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", POINTER_TARGETS)
@pytest.mark.parametrize("name", PROGRAMS)
def test_a_reference_becomes_a_pointer(tmp_path, name, target):
    code = _translate(tmp_path, *PROGRAMS[name], target)
    pointer = r"\*\(__global const " if target == "opencl" else r"\*reinterpret_cast<"
    assert re.search(pointer, code)
    assert not re.search(r"\bdevice_(?:load|store|atomic)", code)
    if "cgl_result = bump(" in code:
        assert code.index("float bump(") < code.index("cgl_result = bump(")
    if validators.available(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log


def _memory():
    """The bytes behind the three addresses: a ``Node``, twelve floats and eight words."""
    floats = [float(value) for value in range(1, 13)]
    memory = struct.pack("<2f2I", 1.5, 2.5, 0, 0)
    for base in (0.0, 100.0):
        item = [base + value for value in range(1, 11)]
        memory += struct.pack("<3fI4f3fI", *item[:3], 40, *item[3:7], *item[7:10], 0)
    memory += struct.pack("<6f", *floats[:6])
    memory += struct.pack("<2Ii8I", 1, 3, 1, *range(60, 68))
    return [memory, struct.pack("<12f", *floats), bytes(4 * 12)]


def _run_on_host(tmp_path, code):
    """The output of the OpenCL C kernel ``code`` and the memory it leaves."""
    if (sys.platform, platform.machine()) != ("linux", "x86_64"):
        pytest.skip("clang compiles OpenCL C for the host on x86-64 Linux")
    source, library = tmp_path / "kernel.cl", tmp_path / "kernel.so"
    source.write_text(HOST + code)
    built = subprocess.run(
        ["clang", "-x", "cl", "-cl-std=CL1.2", "-O1", "-shared", "-fPIC"]
        + ["-Xclang", "-finclude-default-header", "-Wno-everything"]
        + [str(source), "-o", str(library)],
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr
    name, parameters = re.search(
        r"\bvoid\s+(\w+)\s*\(([^)]*)\)\s*\{", code[code.index("__kernel") :]
    ).groups()
    memory = [ctypes.create_string_buffer(data, len(data)) for data in _memory()]
    addresses = (ctypes.c_uint64 * 3)(*map(ctypes.addressof, memory))
    output = (ctypes.c_float * 12)()
    arguments = [
        output if re.search(r"\bfloat\s*\*", parameter) else addresses
        for parameter in parameters.split(",")
        if "*" in parameter
    ]
    assert len(arguments) == 2, parameters
    getattr(ctypes.CDLL(str(library)), name)(*map(ctypes.byref, arguments))
    return list(output), [buffer.raw for buffer in memory]


def _node(memory):
    """The members of the ``Node`` that ``memory`` holds, by their byte offsets."""
    items = [struct.unpack_from("<3fI", memory, 16 + 48 * index) for index in (0, 1)]
    count, least, flag, *tail = struct.unpack_from("<Ii9I", memory, 136)
    return items, count, least, flag, tail


def _host_result(tmp_path, name):
    if not shutil.which("clang"):
        pytest.skip("clang is not installed")
    return _run_on_host(tmp_path, _translate(tmp_path, *PROGRAMS[name], "opencl"))


def test_updates_reach_their_bytes(tmp_path):
    output, memory = _host_result(tmp_path, "updates")
    items, count, least, flag, tail = _node(memory[0])
    assert struct.unpack_from("<2f", memory[0]) == (8.5, 2.5)
    assert items[0] == (1.0, 2.0, 3.0, 41)
    assert items[1] == (8.0, 102.0, 9.0, 40)
    assert (count, least, flag) == (3, -5, 0)
    assert tail == [9, 61, 66, 63, 64, 65, 66, 67]
    assert output[:4] == [1.0, 3.0, 60.0, 0.0]


def test_steps_move_by_the_size_of_the_block(tmp_path):
    output, memory = _host_result(tmp_path, "steps")
    assert output[:5] == [14.0, 11.0, 4.0, 8.0, 2.0]
    assert struct.unpack("<12I", memory[2])[8:11] == (0, 3, 6)


def test_a_structure_is_copied_member_by_member(tmp_path):
    output, memory = _host_result(tmp_path, "structures")
    items, *_ = _node(memory[0])
    assert output[0] == 102.0 + 110.0 + 40.0
    assert items[0] == (103.0, 101.0, 102.0, 47)


@pytest.mark.parametrize("target", POINTER_TARGETS)
def test_a_vector_the_block_does_not_align_is_read_by_lanes(tmp_path, target):
    source = """#version 460
    #extension GL_EXT_buffer_reference : require
    #extension GL_EXT_scalar_block_layout : require
    layout(local_size_x = 1) in;
    layout(buffer_reference, scalar, buffer_reference_align = 4) buffer P { float a; vec4 b; };
    layout(buffer_reference, std430, buffer_reference_align = 16) buffer Q { vec4 b; };
    layout(binding = 0, std430) buffer B { P p; Q q; vec4 r; };
    void main() { r = p.b + q.b; }
    """
    code = _translate(tmp_path, source, "comp", target)
    whole = r"float4\s*\*"
    helper = code[code.index("cgl_device_load_P_vec4_4") :]
    assert not re.search(whole, helper[: helper.index("}")])
    assert re.search(r"(?:reinterpret_cast<|\(__global )[^>;=]*" + whole, code)


def test_metal_has_no_64_bit_exchange_behind_a_reference(tmp_path):
    source = """#version 460
    #extension GL_EXT_buffer_reference : require
    #extension GL_EXT_shader_atomic_int64 : require
    #extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
    layout(local_size_x = 1) in;
    layout(buffer_reference) buffer P { uint64_t a; };
    layout(binding = 0) buffer B { P p; };
    void main() { atomicExchange(p.a, 1ul); }
    """
    with pytest.raises(DeviceAddressError, match="64-bit memory"):
        _translate(tmp_path, source, "comp", "metal")
