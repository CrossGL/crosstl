"""Writable buffers passed to functions that take read-only ones, which HLSL and Slang have no conversion for."""

import re
import shutil
import subprocess

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """shader main {
    StructuredBuffer<float> source @binding(0);
    RWStructuredBuffer<float> result @binding(1);
    float get(StructuredBuffer<float> b, uint i) { return b[i]; }
    float next(StructuredBuffer<float> b, uint i) { return get(b, i) + 1.0; }
    float both(StructuredBuffer<float> a, StructuredBuffer<float> b, uint i) { return next(a, i) + get(b, i); }
    void put(RWStructuredBuffer<float> b, uint i, float v) { b[i] = v; }
    compute {
        @ stage_entry
        void k(uint id @gl_GlobalInvocationID) {
            put(result, id, both(source, result, id) + next(result, id));
        }
    }
}
"""


def _translate(tmp_path, source, target="directx"):
    path = tmp_path / "kernel.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def _dxc(tmp_path, code):
    """Compile ``code`` for Direct3D: DXC's SPIR-V path accepts the conversion that HLSL does not have."""
    dxc = shutil.which("dxc")
    if dxc is None:
        pytest.skip("dxc is not on PATH")
    path = tmp_path / "kernel.hlsl"
    path.write_text(code)
    command = [dxc, "-T", "cs_6_2", "-E", "CSMain", str(path)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr[-2000:]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_reader_takes_a_writable_buffer(tmp_path, target):
    buffers = [("f", [1.0, 2.0, 3.0]), ("f", [10.0, 20.0, 30.0])]
    _read, written = kernel_values(tmp_path, SOURCE, target, buffers, 3, ".cgl")
    assert written == [23.0, 44.0, 65.0]


def test_hlsl_compiles_for_direct3d(tmp_path):
    code = _translate(tmp_path, SOURCE)
    headers = re.findall(r"^float (\w+)\((.*)\) \{", code, re.MULTILINE)
    read, write = "StructuredBuffer<float>", "RWStructuredBuffer<float>"
    assert dict(headers) == {
        "get": f"{read} b, uint i",
        "get_writable": f"{write} b, uint i",
        "next": f"{read} b, uint i",
        "next_writable": f"{write} b, uint i",
        "both_writable": f"{read} a, {write} b, uint i",
    }
    _dxc(tmp_path, code)


def test_a_reader_of_writable_buffers_only_is_replaced(tmp_path):
    source = re.sub(r"float both.*\n", "", SOURCE)
    source = source.replace("both(source, result, id)", "get(result, id)")
    code = _translate(tmp_path, source)
    assert re.findall(r"^float (\w+)\(.*\{", code, re.MULTILINE) == [
        "get_writable",
        "next_writable",
    ]
    _dxc(tmp_path, code)


def test_byte_address_buffers(tmp_path):
    source = """shader main {
    ByteAddressBuffer source @binding(0);
    RWByteAddressBuffer result @binding(1);
    uint get(ByteAddressBuffer b, uint i) { return b.Load(i * 4u); }
    compute {
        @ stage_entry
        void k(uint id @gl_GlobalInvocationID) { result.Store(id * 4u, get(source, id) + get(result, id)); }
    }
}
"""
    code = _translate(tmp_path, source)
    assert "uint get_writable(RWByteAddressBuffer b, uint i) {" in code
    _dxc(tmp_path, code)


def test_buffers_with_metals_layout(tmp_path):
    source = """shader main {
    struct T { vec3 a; float b; }
    @buffer_layout(metal) StructuredBuffer<T> s;
    @buffer_layout(metal) RWStructuredBuffer<T> t;
    float get(@buffer_layout(metal) StructuredBuffer<T> b, uint i) { return b[i].b; }
    compute {
        @ stage_entry
        void k(uint id @gl_GlobalInvocationID) { t[id].b = get(s, id) + get(t, id); }
    }
}
"""
    code = _translate(tmp_path, source)
    assert "get_writable(RWStructuredBuffer<T_layout> b, uint i) {" in code
    _dxc(tmp_path, code)
