"""Conversions of computed ``float`` matrices to half matrices, on targets that compute half values in ``float``."""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl

SOURCE = """shader M { compute { buffer float* o; void main() {
    mat2x4 a = mat2x4(vec4(o[0]), vec4(o[1]));
    float s = o[2];
    f16mat2x4 h = f16mat2x4(a * s);
    f16mat2x4 g = f16mat2x4(a + a - 2.0 * a);
    f16mat2 p = f16mat2(mat2(s) * mat2(o[3]));
    o[4] = float(h[1][2]) + float(g[0][1]) + float(p[1][1]);
} } }
"""
CHECKS = {
    "vulkan": ("spirv-as in.vulkan -o out.spv", "spirv-val out.spv"),
    "wgsl": ("naga in.wgsl",),
}


@pytest.mark.parametrize("target", sorted(CHECKS))
def test_products_and_sums_of_float_matrices_convert(tmp_path, target):
    path = tmp_path / "in.cgl"
    path.write_text(SOURCE, encoding="utf-8")
    code = crosstl.translate(str(path), target, format_output=False)
    assert target == "vulkan" or "cgl_half_round" in code
    (tmp_path / f"in.{target}").write_text(code, encoding="utf-8")
    for command in CHECKS[target]:
        if shutil.which(command.split()[0]) is None:
            pytest.skip(f"{command.split()[0]} is not installed")
        result = subprocess.run(
            command.split(), cwd=tmp_path, capture_output=True, text=True
        )
        assert result.returncode == 0, result.stdout + result.stderr
