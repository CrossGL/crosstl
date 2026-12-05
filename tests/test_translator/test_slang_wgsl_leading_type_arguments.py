"""Slang and WGSL drop the leading type arguments of a generic call.

A CrossGL call may name every type parameter of a generic function with its first arguments: ``bump(vec2, w, w)``
calls ``bump<vec2>(w, w)``. The Metal, GLSL, CUDA and HIP generators select the specialization and pass only the
value arguments. Slang kept the type as a value argument (``bump_vec2(vec2, w, w)``), and WGSL refused the call
because it read ``vec2`` as an argument of unknown type (#3549).
"""

import shutil
import subprocess
import textwrap

import pytest

import crosstl

BUMP = """
shader main {
    buffer float* results;
    void bump<T>(inout T value, T step) { value = value + step; }
    compute {
        @ numthreads(1, 1, 1)
        void main() {
            vec2 w = vec2(1.0);
            bump(vec2, w, w);
            results[0] = w.x;
        }
    }
}
"""

SEVERAL = """
shader main {
    struct Pair { float a; float b; };
    buffer float* results;
    T twice<T>(T v) { return v + v; }
    U pick<T, U>(T a, U b) { return b + U(a); }
    float sum_pair<T>(T p) { return p.a + p.b; }
    compute {
        @ numthreads(1, 1, 1)
        void main() {
            Pair p;
            p.a = 1.0;
            p.b = 2.0;
            int i = 3;
            results[0] = twice(float, 2.0);
            results[1] = pick(int, float, i, 0.5);
            results[2] = sum_pair(Pair, p);
            results[3] = twice(results[0]);
        }
    }
}
"""


def translate(tmp_path, source, backend):
    path = tmp_path / "probe.cgl"
    path.write_text(textwrap.dedent(source))
    return crosstl.translate(str(path), backend=backend, format_output=False)


def check_wgsl(tmp_path, output):
    if shutil.which("naga"):
        (tmp_path / "out.wgsl").write_text(output)
        checked = subprocess.run(
            ["naga", "out.wgsl"], cwd=tmp_path, capture_output=True, text=True
        )
        assert checked.returncode == 0, checked.stdout + checked.stderr


def check_slang(tmp_path, output):
    if shutil.which("slangc"):
        (tmp_path / "out.slang").write_text(output)
        checked = subprocess.run(
            [
                "slangc",
                "out.slang",
                "-target",
                "spirv",
                "-stage",
                "compute",
                "-entry",
                "main",
                "-o",
                "out.spv",
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert checked.returncode == 0, checked.stdout + checked.stderr


def test_slang_passes_only_the_value_arguments(tmp_path):
    output = translate(tmp_path, BUMP, "slang")
    assert "bump_vec2(w, w);" in output
    assert "bump_vec2(vec2" not in output
    check_slang(tmp_path, output)


def test_wgsl_reads_leading_type_arguments_as_the_type_parameters(tmp_path):
    output = translate(tmp_path, BUMP, "wgsl")
    assert (
        "fn bump_vec2_f32(value: ptr<function, vec2<f32>>, step: vec2<f32>)" in output
    )
    assert "bump_vec2_f32(&w, w);" in output
    check_wgsl(tmp_path, output)


@pytest.mark.parametrize(
    ("backend", "expected"),
    [
        (
            "slang",
            (
                "results[0] = twice_float(2.0);",
                "results[1] = pick_int_float(i, 0.5);",
                "results[2] = sum_pair_Pair(p);",
                "results[3] = twice_float(results[0]);",
            ),
        ),
        (
            "wgsl",
            (
                "results[0] = twice_f32(2.0);",
                "results[1] = pick_i32_f32(i, 0.5);",
                "results[2] = sum_pair_Pair(p);",
                "results[3] = twice_f32(results[0]);",
            ),
        ),
    ],
)
def test_several_type_parameters_and_structures(tmp_path, backend, expected):
    output = translate(tmp_path, SEVERAL, backend)
    for line in expected:
        assert line in output
    if backend == "wgsl":
        check_wgsl(tmp_path, output)
    else:
        check_slang(tmp_path, output)


def test_wgsl_keeps_a_value_argument_that_shares_no_type_name(tmp_path):
    # ``w`` is a value in scope, so ``twice(w)`` deduces ``T`` from it rather than reading ``w`` as a type.
    source = """
    shader main {
        buffer float* results;
        T twice<T>(T v) { return v + v; }
        compute {
            @ numthreads(1, 1, 1)
            void main() {
                vec2 w = vec2(1.0);
                results[0] = twice(w).y;
            }
        }
    }
    """
    output = translate(tmp_path, source, "wgsl")
    assert "results[0] = twice_vec2_f32(w).y;" in output
    check_wgsl(tmp_path, output)
