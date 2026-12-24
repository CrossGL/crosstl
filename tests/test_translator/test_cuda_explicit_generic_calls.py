"""CUDA and HIP output of a generic call that names its type arguments ahead of its values (issue #3549).

CrossGL accepts ``bump(vec2, w, w)`` for ``void bump<T>(inout T value, T step)``: the leading ``vec2`` binds ``T``.
The CUDA and HIP generators renamed ``bump`` as if a built-in took the call's three arguments, which left the call
without a specialization, and then passed ``vec2`` as a value. The call now reaches ``bump_vec2(w, w)``.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.lowering_refusals import LoweringRefused

BACKENDS = ["cuda", "hip"]

PROGRAM = """
shader main {
    buffer float* results;
    void bump<T>(inout T value, T step) { value = value + step; }
    T twice<T>(T value) { return value + value; }
    compute {
    @ numthreads(1, 1, 1)
    void main() {
        vec2 w = vec2(1.0);
        bump(vec2, w, w);
        float s = 2.0;
        bump(float, s, twice(float, s));
        results[0] = w.x + s;
    }
    }
}
"""


def _translate(tmp_path, backend, source=PROGRAM):
    path = tmp_path / "generic.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _compile(tmp_path, code, backend):
    """Compile ``code`` with the target's own compiler when it is installed."""
    if backend == "cuda" and shutil.which("nvcc"):
        (tmp_path / "out.cu").write_text(code)
        command = [shutil.which("nvcc"), "-std=c++17", "-arch=sm_80", "-c", "out.cu"]
    elif backend == "hip" and shutil.which("hipcc"):
        (tmp_path / "out.hip").write_text(code)
        command = [
            shutil.which("hipcc"),
            "-std=c++17",
            "--offload-arch=gfx1100",
            "-c",
            "out.hip",
        ]
    else:
        return
    result = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr[-2000:]


@pytest.mark.parametrize("backend", BACKENDS)
def test_leading_type_arguments_select_the_specialization(tmp_path, backend):
    code = _translate(tmp_path, backend)
    assert "void bump_vec2(float2& value, float2 step)" in code
    assert "void bump_float(float& value, float step)" in code
    assert "bump_vec2(w, w);" in code
    assert "bump_float(s, twice_float(s));" in code
    assert "vec2," not in code
    assert "bump_fn" not in code
    _compile(tmp_path, code, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_reference_checks_count_the_value_arguments(tmp_path, backend):
    """The inout operand is the first value argument, not the type argument before it."""
    source = PROGRAM.replace("bump(vec2, w, w);", "bump(vec2, w.yx, w);")
    with pytest.raises(
        LoweringRefused, match=r"bump_vec2 receives '\.yx' as argument 1"
    ):
        _translate(tmp_path, backend, source)
