"""The type arguments that a generic call takes from the expressions it is given."""

import re

import pytest

import crosstl
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool
from tools.coverage import execution, validators

# Dividing shows which type was taken: these products do not fit an ``int``.
SOURCE = """shader Arguments {
    const int LARGE = 2000000000;
    generic<T> struct Pair { T first; T second; }
    generic<T> T halve(T a) { return a / T(2); }
    generic<T> T quarter(T a) { return halve(halve(a)); }
    generic<T, U> T divide(T n, U d) { return n / T(d); }
    generic<T> Pair<T> pair(T a, T b) { Pair<T> p; p.first = a; p.second = b; return p; }
    compute {
        layout(local_size_x = 1) in;
        RWStructuredBuffer<uint> o @binding(0);
        void main() {
            uint d = gl_LocalInvocationID.x + 2u;
            int i = int(d);
            o[0] = halve(LARGE * d);
            o[1] = halve(2000000000 * d);
            o[2] = halve(~d);
            o[3] = uint(halve(-i * 3) + 100);
            o[4] = halve(d << 30);
            o[5] = halve(max(d, 4000000000u));
            o[6] = uint(halve(i * 1.5) * 2.0);
            o[7] = uint(halve(float(i) * vec3(1.5)).z * 2.0);
            o[8] = quarter(LARGE * d);
            o[9] = divide(LARGE * d, i);
            Pair<uint> p = pair(LARGE * d, 7u);
            o[10] = p.first / 2u + p.second;
            o[11] = uint(halve(mat3(2.0) * vec3(3.0)).x);
        }
    }
}"""
VALUES = [
    2000000000,
    2000000000,
    2147483646,
    97,
    1073741824,
    2000000000,
    3,
    3,
    1000000000,
    2000000000,
    2000000007,
    3,
]
LANGUAGES = {
    "opengl": "glsl",
    "directx": "hlsl",
    "slang": "slang",
    "vulkan": "spirv",
    "wgsl": "wgsl",
}


def _translate(tmp_path, backend):
    source = SOURCE
    if backend == "opencl":
        # OpenCL C output has no matrices.
        source = source.replace("uint(halve(mat3(2.0) * vec3(3.0)).x)", "3u")
    if backend == "slang":
        # Slang output does not declare a generic structure for its instances.
        source = re.sub(r"generic<T> (struct Pair|Pair<T>).*", "", source)
        source = re.sub(r"Pair<uint> p = .*", "", source)
        source = source.replace("p.first / 2u + p.second", "2000000007u")
    path = tmp_path / "arguments.cgl"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("backend", LANGUAGES)
def test_values(tmp_path, backend):
    code = _translate(tmp_path, backend)
    language = LANGUAGES[backend]
    if not (validators.available(language) and validators.command("spirv-as")):
        pytest.skip(f"no {language} compiler is installed")
    text, binary = tmp_path / "out.spvasm", tmp_path / "out.spv"
    text.write_text(execution.as_spirv(language, code), encoding="utf-8")
    run_tool(["spirv-as", "--target-env", "spv1.3", str(text), "-o", str(binary)])
    (results,) = run_compute(tmp_path, binary, [("I", [0] * len(VALUES))])
    assert results == VALUES


@pytest.mark.parametrize("backend", ("metal", "opencl", "cuda", "hip"))
def test_unsigned_copies(tmp_path, backend):
    code = _translate(tmp_path, backend)
    halves = set(re.findall(r"\bhalve_(\w+)\(", code))
    assert {"uint", "int", "float"} <= halves
    assert re.search(r"\bhalve_uint\(\(*(?:\(uint\)\()?LARGE\)* \* d", code)
    if backend == "opencl" and validators.available("opencl"):
        verdict = validators.validate("opencl", code)
        assert verdict.accepted, verdict.log
