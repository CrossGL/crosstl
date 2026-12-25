"""Enumerations with data, generic results and their matches in CUDA, HIP, OpenCL C, Mojo and Rust output (#4202)."""

import re
import shutil
import subprocess

import pytest

import crosstl
from tools.coverage import validators

SOURCE = """
shader main {
    enum Shape { Circle(float), Rect { w: float, h: float }, Empty }
    generic<T, E> struct Result {
        enum ResultType { Ok(T), Err(E) }
        ResultType variant;
    }
    buffer float* results;
    float area(Shape s) {
        return match s {
            Shape::Circle(r) => 3.0 * r * r,
            Shape::Rect { w: a, h: b } => a * b,
            Shape::Empty => 0.5
        };
    }
    generic<T> fn checked(a: T, limit: T) -> Result<T, int> {
        if (a > limit) { return Result::Err(7); }
        Result::Ok(a)
    }
    float read(float a) {
        let r = checked<float>(a, 2.0);
        match r {
            Result::Ok(v) if v < 0.0 => { return -100.0; },
            Result::Ok(v) => { return v; },
            Result::Err(e) => { return float(e) * 10.0; }
        }
        return 0.0;
    }
    compute {
        @ numthreads(1, 1, 1)
        void main() {
            Shape s = Shape::Circle(2.0);
            results[0] = area(s);
            s = Shape::Rect { w: 3.0, h: 5.0 };
            results[1] = area(s);
            results[2] = area(Shape::Empty);
            results[3] = read(1.5);
            results[4] = read(-1.0);
            results[5] = read(4.0);
        }
    }
}
"""
EXPECTED = [12.0, 15.0, 0.5, 1.5, -100.0, 70.0]
TARGETS = ("cuda", "hip", "mojo", "opencl", "rust")


def _translate(tmp_path, target):
    path = tmp_path / "enums.cgl"
    path.write_text(SOURCE, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", TARGETS)
def test_an_instance_that_only_a_generic_function_returns_is_declared(tmp_path, target):
    code = _translate(tmp_path, target)
    declared = re.search(r"struct Result_float_int\b", code)
    assert declared is not None
    assert not re.search(r"\b(?:Result|Shape)::(?!new\b)", code)
    if target in ("cuda", "hip", "opencl"):
        assert declared.start() < code.index("checked_float(")


@pytest.mark.parametrize("target", TARGETS)
def test_the_target_compiler_accepts_it(tmp_path, target):
    if not validators.available(target):
        pytest.skip(f"the {target} compiler is not installed")
    verdict = validators.validate(target, _translate(tmp_path, target), "compute")
    assert verdict.accepted, verdict.log


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_the_matches_choose_the_right_values(tmp_path, target):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("a C++ compiler is not installed")
    code = re.sub(
        r"#include <(?:cuda|hip|device)[^>]*>", "", _translate(tmp_path, target)
    )
    program = tmp_path / "kernel.cpp"
    program.write_text(
        "#include <cstdio>\n#define __device__\n#define __global__\n#define __launch_bounds__(...)\n"
        + code
        + "\nint main() {\n  float values[6];\n  results = values;\n  compute_main();\n"
        '  for (float value : values) printf("%g ", value);\n}\n',
        encoding="utf-8",
    )
    binary = tmp_path / "kernel"
    subprocess.run(
        [compiler, "-std=c++17", "-w", "-o", str(binary), str(program)], check=True
    )
    ran = subprocess.run([str(binary)], capture_output=True, text=True, check=True)
    assert [float(value) for value in ran.stdout.split()] == EXPECTED
