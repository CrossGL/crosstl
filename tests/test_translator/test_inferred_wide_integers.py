"""Locals whose 64-bit type is inferred, in Slang output, and buffers of 8- and 16-bit vectors, in SPIR-V output."""

from __future__ import annotations

import shutil
import subprocess

import crosstl

INFERRED = """shader M {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer uint* o;
        void main() {
            uint n = gl_GlobalInvocationID.x;
            let a = uint64_t(1) << 40u;
            let b = uint64_t(n) * 5000000000;
            let c = n + a;
            let d = -int64_t(n);
            let e = d + n;
            let f = n << 3u;
            let g = a > 3u;
            o[0] = uint(a >> 32u) + uint(b >> 32u) + uint(c >> 32u) + uint(d >> 32) + uint(e >> 32) + f + uint(g);
        }
    }
}
"""
VECTORS = """__kernel void k(__global uchar4* o, __global char4* p, __global const ushort2* s) {
    size_t i = get_global_id(0);
    o[i] = o[i + 1] + (uchar4)(1);
    p[i].x = (char)(s[i].y);
}
"""


def _translate(tmp_path, source, suffix, target):
    path = tmp_path / f"in{suffix}"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), target, format_output=False)
    (tmp_path / f"out.{target}").write_text(code, encoding="utf-8")
    return code


def _run(command, cwd):
    if shutil.which(command.split()[0]):
        result = subprocess.run(
            command.split(), cwd=cwd, capture_output=True, text=True
        )
        assert result.returncode == 0, result.stdout + result.stderr


def test_slang_infers_64_bit_types(tmp_path):
    code = _translate(tmp_path, INFERRED, ".cgl", "slang")
    for declared in (
        "uint64_t a",
        "uint64_t b",
        "uint64_t c",
        "int64_t d",
        "int64_t e",
        "uint f",
        "bool g",
    ):
        assert f"{declared} = " in code
    _run("slangc out.slang -target spirv -o out.spv", tmp_path)


def test_spirv_declares_buffers_of_narrow_vectors(tmp_path):
    code = _translate(tmp_path, VECTORS, ".cl", "vulkan")
    # Each element takes 32 bits, as a single uchar does, and a vector of four starts at 16 bytes.
    assert "ArrayStride 16" in code and "ArrayStride 8" in code
    _run("spirv-as out.vulkan -o out.spv", tmp_path)
    _run("spirv-val out.spv", tmp_path)
