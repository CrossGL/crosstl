"""Fraction and whole parts retain their signs on translated GLSL, including exact integers."""

import json
import math
import struct
import subprocess
import sys

import pytest

from crosstl import translate
from tests.test_translator.test_metal_builtin_ownership import _compile
from tests.test_translator.test_views_of_pointer_members import GUARD, RUN

SOURCE = """#version 450
layout(local_size_x = 8) in;
layout(std430, binding=0) readonly buffer Input {uint words[];};
layout(std430, binding=1) buffer Output {uint results[];};
void main() {
    uint i = gl_GlobalInvocationID.x;
    uint k = i;
    float x = uintBitsToFloat(words[i]);
    float whole;
    float part = modf(x, whole);
    vec2 integers;
    vec2 fractions = modf(vec2(uintBitsToFloat(words[k++]), -x), integers);
    results[8*i] = floatBitsToUint(part);
    results[8*i+1] = floatBitsToUint(whole);
    results[8*i+2] = floatBitsToUint(part + 1.0);
    results[8*i+3] = floatBitsToUint(fractions.x);
    results[8*i+4] = floatBitsToUint(fractions.y);
    results[8*i+5] = floatBitsToUint(integers.x);
    results[8*i+6] = floatBitsToUint(integers.y);
    results[8*i+7] = k;
}
"""


def _glsl(tmp_path, source):
    path = tmp_path / "parts.comp"
    path.write_text(source)
    return translate(str(path), backend="opengl", format_output=False)


def test_scalar_and_vector_reuse_the_signed_definition(tmp_path):
    code = _glsl(tmp_path, SOURCE)
    assert "float cgl_rule_builtin_out_modf_f32(" in code
    assert "vec2 cgl_rule_builtin_out_modf_f32_v2(" in code
    assert code.count("k++") == 1
    _compile(code, "opengl", tmp_path)


def test_modf_keeps_double_precision(tmp_path):
    code = _glsl(
        tmp_path,
        """#version 450
    layout(local_size_x=1) in;
    layout(std430,binding=0) buffer Values {double x[];};
    void main() {double i; x[0] = modf(x[1], i); x[2] = i;}
    """,
    )
    assert "modf(" in code and "cgl_rule_builtin_out_modf" not in code
    _compile(code, "opengl", tmp_path)


def _bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def test_glsl_modf_native_bits_and_evaluation_count(tmp_path):
    code = _glsl(tmp_path, SOURCE)
    # At the end of a binade, x + 1 - trunc(x) differs from modf(x) + 1.
    values = [0.0, -0.0, -1.0, -261120.0, -0.25, 0.25, -3.75, 262143.984375]
    expected = []
    for i, x in enumerate(values):
        part, whole = math.modf(x)
        expected.extend(map(_bits, [part, whole, part + 1, part, -part, whole, -whole]))
        expected.append(i + 1)
    expected.extend([GUARD] * 4)
    result = subprocess.run(
        [sys.executable, "-c", RUN],
        input=json.dumps([code, list(map(_bits, values)), len(expected)]),
        capture_output=True,
        text=True,
        timeout=60,
    )
    if "ModuleNotFoundError" in result.stderr or "create_standalone" in result.stderr:
        pytest.skip("no OpenGL 4.3 context")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == expected
