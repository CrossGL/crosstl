"""GLSL ``atan(y, x)`` imported as CrossGL's two-argument ``atan``, so HLSL output writes HLSL's ``atan2``.

GLSL's two-argument ``atan`` (GLSL 4.60 section 8.1) is the function CrossGL spells ``atan(y, x)``, and glslang
compiles it to GLSL.std.450 ``Atan2``, which the SPIR-V importer reads as ``atan(y, x)``. The GLSL importer wrote
``atan2(y, x)``, the CrossGL name Metal's ``atan2`` imports to, so the HLSL generator emitted the helper that
reproduces Metal's ``atan2`` instead of HLSL's ``atan2``, and GLSL output wrapped the source's ``atan`` in the same
Metal rules.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl

# The GLSL source of the SPIR-V in test_hlsl_spirv_atan2.py.
ATAN = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer B { vec3 values[3]; } buf;
void main() {
    buf.values[2] = atan(buf.values[0], buf.values[1]);
}
"""


def _translate(tmp_path, backend):
    path = tmp_path / "atan.comp"
    path.write_text(ATAN, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _calls(code, name):
    return re.search(rf"(?<![\w.]){name}\s*\(", code) is not None


def test_glsl_atan_imports_as_two_argument_atan(tmp_path):
    crossgl = _translate(tmp_path, "cgl")
    assert _calls(crossgl, "atan")
    assert not _calls(crossgl, "atan2")


def test_glsl_atan_writes_the_hlsl_intrinsic(tmp_path):
    code = _translate(tmp_path, "directx")
    assert _calls(code, "atan2")
    assert "__crossgl_atan2" not in code


@pytest.mark.skipif(shutil.which("dxc") is None, reason="dxc is not available")
def test_glsl_atan_hlsl_compiles_with_dxc(tmp_path):
    (tmp_path / "out.hlsl").write_text(_translate(tmp_path, "directx"), "utf-8")
    result = subprocess.run(
        [shutil.which("dxc"), "-T", "cs_6_6", "-E", "CSMain", "out.hlsl"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
