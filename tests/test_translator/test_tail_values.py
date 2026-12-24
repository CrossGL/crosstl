"""The final expression of a CrossGL function body is its value, in every target."""

import re
import shutil
import subprocess

import pytest

import crosstl

SHADER = """
shader main {
    buffer float* results;
    fn half_of(a: f32) -> f32 { a * 0.5 }
    fn pick(a: f32) -> f32 { if (a > 1.0) { a } else { 2.0 } }
    fn early(a: f32) -> f32 { if (a > 3.0) { return 1.0; } half_of(a) }
    compute {
        @numthreads(1, 1, 1)
        void main() { results[0] = half_of(1.0) + pick(2.0) + early(2.0); }
    }
}
"""
MATCH = """
shader main {
    buffer float* results;
    fn pick(a: int, b: f32) -> f32 { match a { 1 => b, _ => { let q = b * 2.0; q } } }
    compute {
        @numthreads(1, 1, 1)
        void main() { results[0] = pick(1, 2.0); }
    }
}
"""


def _translate(tmp_path, source, backend):
    path = tmp_path / "tail.cgl"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    return code, re.sub(r"\s+", " ", code)


@pytest.mark.parametrize("backend", ["cuda", "hip", "mojo", "opencl", "wgsl"])
def test_final_expression_is_returned(tmp_path, backend):
    code, flat = _translate(tmp_path, SHADER, backend)
    assert re.search(r"return \(?a \* 0\.5f?\)?", flat), code
    assert "return a" in flat and re.search(r"return 2\.0", flat), code
    assert re.search(r"return (cgl_)?half_of\(a\)", flat), code
    assert "return 0.0" not in flat
    if backend == "wgsl" and shutil.which("naga"):
        (tmp_path / "out.wgsl").write_text(code)
        result = subprocess.run(
            ["naga", "out.wgsl"], cwd=tmp_path, capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("backend", ["cuda", "hip", "mojo"])
def test_value_of_the_chosen_match_arm_is_returned(tmp_path, backend):
    code, flat = _translate(tmp_path, MATCH, backend)
    assert "return b" in flat and "return q" in flat, code
