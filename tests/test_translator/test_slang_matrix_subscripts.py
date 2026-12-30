"""Slang output reorders matrix element subscripts that are operators of names.

A CrossGL ``m[c][r]`` is ``m[r][c]`` in HLSL and Slang, so the generator evaluates the two subscripts in the other
order. It refuses that when neither subscript can be evaluated again safely. The Slang generator counted only names,
literals, members and elements as repeatable, so ``m[i % 2u][(i / 4u) % 2u][i % 3u]`` was refused although its
subscripts write nothing. Operators, conditionals and scalar conversions of repeatable operands now count too, as
they do in the HLSL generator. The indices in front of an increment are evaluated into locals.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

SOURCE = """#version 450
layout(local_size_x = 64) in;
layout(std430, binding = 1) buffer Outp { float o[]; };
layout(std140, binding = 2) uniform Params { mat2x3 m[2]; } params;
void main() {
    uint i = gl_GlobalInvocationID.x;
    o[i] = params.m[i % 2u][(i / 4u) % 2u][i < 3u ? i : uint(float(i) * 0.0)];
}
"""


def _slang(tmp_path, source):
    path = tmp_path / "subscripts.comp"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="slang")


def test_operator_subscripts_are_reordered(tmp_path):
    code = re.sub(r"\s+", " ", _slang(tmp_path, SOURCE))
    assert "m[(i % 2u)][(i < 3u ? i : uint(float(i) * 0.0))][i / 4u % 2u]" in code, code


def test_increment_subscripts_keep_their_order(tmp_path):
    source = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Outp { float o[]; };
void main() {
    mat3 q = mat3(1.0); int k = 1;
    q[k++][k] += 2.0; q[k][k--] = 5.0; q[k--] = vec3(7.0, 8.0, float(k)); q[++k][k++]++;
    for (int i = 0; i < 9; i++) o[i] = q[i / 3][i % 3];
    o[9] = float(k);
}
"""
    buffers = [("f", [0.0] * 10)]
    (found,) = kernel_values(tmp_path, source, "slang", buffers, 1, suffix=".comp")
    assert found == [1.0, 0.0, 0.0, 7.0, 9.0, 0.0, 0.0, 0.0, 5.0, 2.0]


def test_slangc_compiles_the_reordered_subscripts(tmp_path):
    slangc = shutil.which("slangc")
    if slangc is None:
        pytest.skip("slangc is not installed")
    shader = tmp_path / "subscripts.slang"
    shader.write_text(_slang(tmp_path, SOURCE), encoding="utf-8")
    result = subprocess.run(
        [slangc, str(shader), "-entry", "main", "-stage", "compute", "-target", "spirv"]
        + ["-o", str(tmp_path / "subscripts.spv")],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
