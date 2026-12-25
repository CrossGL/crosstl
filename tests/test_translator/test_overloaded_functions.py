"""Rust and OpenCL C have no function overloading, so each overload gets a name and each call the name it means."""

import re

import pytest

import crosstl
from crosstl.translator.semantics.overloaded_functions import (
    OverloadedCallAmbiguousError,
)
from tools.coverage import validators

OVERLOADS = """
shader Probe {
    struct Pair { float a; vec2 b; };
    float f(float a) { return a * 2.0; }
    vec2 f(vec2 a) { return a * 3.0; }
    float f(int a) { return 1.0; }
    float f(Pair s) { return s.a; }
    float f(float a, float b) { return a + b; }
    vec2 g(vec2 a) { return a; }
    float g(float a) { return a; }
    compute {
        layout(local_size_x = 1) in;
        buffer float* o;
        void main() {
            Pair s; s.a = 1.0; s.b = vec2(1.0);
            o[0] = f(o[1]);
            o[1] = g(f(vec2(1.0)) + f(s.b)).x;
            o[2] = f(3);
            o[3] = f(s);
            o[4] = f(1.0, 2.0);
            o[5] = f(f(f(2.0)) * 2.0);
        }
    }
}
"""

MATRICES = """
shader Probe {
    float f(mat2 m) { return m[0].x; }
    float f(mat3 m) { return m[0].x; }
    float f(dmat3 m) { return 2.0; }
    compute {
        layout(local_size_x = 1) in;
        buffer float* o;
        void main() { mat3 m = mat3(1.0); o[0] = f(mat2(1.0)); o[1] = f(m); }
    }
}
"""

AMBIGUOUS = """
shader Probe {
    float f(float a) { return a; }
    float f(uint a) { return 1.0; }
    compute {
        layout(local_size_x = 1) in;
        buffer float* o;
        void main() { o[0] = f(3); }
    }
}
"""


def translate(tmp_path, source, target):
    path = tmp_path / "probe.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ["rust", "opencl"])
def test_each_call_names_the_overload_it_resolves_to(tmp_path, target):
    code = translate(tmp_path, OVERLOADS, target)
    stores = dict(re.findall(r"o\[(\d)\] = (.*);", code))
    assert stores["0"] == "f(o[1])"
    assert stores["1"].startswith("g(") and stores["1"].count("f_2(") == 2
    assert stores["2"] == "f_3(3)"
    assert stores["3"] == "f_4(s)"
    assert stores["4"].startswith("f_5(1.0")
    assert re.fullmatch(r"f\(\(?f\(f\(2\.0f?\)\) \* 2\.0f?\)?\)", stores["5"])
    if validators.available(target):
        verdict = validators.validate(target, code)
        assert verdict.accepted, verdict.log


def test_matrix_types_tell_overloads_apart(tmp_path):
    code = translate(tmp_path, MATRICES, "rust")
    assert re.search(r"o\[0\] = f\(Mat2", code)
    assert "o[1] = f_2(m)" in code


@pytest.mark.parametrize("target", ["glsl", "hlsl", "metal", "cuda"])
def test_languages_with_overloading_keep_the_names(tmp_path, target):
    assert "f_2" not in translate(tmp_path, OVERLOADS, target)


@pytest.mark.parametrize("target", ["rust", "opencl"])
def test_a_call_that_fits_two_overloads_is_refused(tmp_path, target):
    with pytest.raises(OverloadedCallAmbiguousError, match="several overloads"):
        translate(tmp_path, AMBIGUOUS, target)
