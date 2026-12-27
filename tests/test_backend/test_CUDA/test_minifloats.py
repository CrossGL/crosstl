"""CUDA's and HIP's 8-bit floating-point types import as bytes that functions encode and decode."""

import shutil
import struct
import subprocess

import pytest

import crosstl
from crosstl.backend.CUDA import minifloats
from tools.coverage import validators

CONVERT = """#include <cuda_fp8.h>
template <typename S, typename D>
__device__ __forceinline__ D cast_to(S v) { return static_cast<D>(v); }
template <>
__device__ __forceinline__ __nv_fp8_e4m3 cast_to<float, __nv_fp8_e4m3>(float v) { return __nv_fp8_e4m3(v); }
template <typename S, typename D>
__global__ void conv(const S* in, D* out, unsigned int n) {
  unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = cast_to<S, D>(in[i]);
}
template __global__ void conv<NAME>(PARAMETERS);
"""
TARGETS = ("opengl", "directx", "metal", "vulkan", "wgsl", "slang", "cuda", "hip", "opencl", "mojo", "rust")  # fmt: skip
VALIDATORS = {"opengl": "glsl", "directx": "hlsl", "vulkan": "spirv"}


def _translate(tmp_path, source, target, extension="cu"):
    path = tmp_path / f"fp8.{extension}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "name, parameters",
    [
        ("float, __nv_fp8_e4m3", "const float*, __nv_fp8_e4m3*, unsigned int"),
        ("__nv_fp8_e5m2, float", "const __nv_fp8_e5m2*, float*, unsigned int"),
    ],
)
def test_kernel_templates_convert_in_every_target(tmp_path, target, name, parameters):
    source = CONVERT.replace("NAME", name).replace("PARAMETERS", parameters)
    code = _translate(tmp_path, source, target)
    assert target == "vulkan" or "to_fp8" in code or "_to_float" in code
    validator = VALIDATORS.get(target, target)
    if validators.available(validator):
        verdict = validators.validate(validator, code, "compute")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("prefix, extension", [("nv", "cu"), ("hip", "hip")])
def test_conversions_call_the_functions(tmp_path, prefix, extension):
    code = _translate(
        tmp_path,
        f"""struct Pair {{ __{prefix}_fp8_e4m3 a; float b; }};
__device__ float widen(__{prefix}_fp8_e4m3 v) {{ return static_cast<float>(v); }}
__device__ float widen(__{prefix}_fp8_e5m2 v) {{ return (float)v; }}
__global__ void k(const double* d, const __{prefix}_fp8_e5m2* e, unsigned int* o) {{
  Pair p;
  p.a = __{prefix}_fp8_e4m3(d[0]);
  __{prefix}_fp8_e4m3 other = __{prefix}_fp8_e4m3((float)e[0]);
  __{prefix}_fp8_e4m3 same = __{prefix}_fp8_e4m3(other);
  o[0] = p.a.__x;
  o[1] = (unsigned int)(widen(e[1]) + widen(p.a) + widen(same));
}}
""",
        "cgl",
        extension,
    )
    assert "p.a = cgl_double_to_fp8_e4m3(d[0]);" in code
    assert "cgl_float_to_fp8_e4m3(f32(cgl_fp8_e5m2_to_float(e[0])))" in code
    assert "var same: u8 = other;" in code
    assert "o[0] = p.a;" in code
    assert "widen_fp8_e5m2(e[1]) + widen_fp8_e4m3(p.a)) + widen_fp8_e4m3(same)" in code
    assert "fp8_e4m3 a" not in code


def test_programs_without_the_types_stay_as_they_are(tmp_path):
    code = _translate(
        tmp_path, "__global__ void k(unsigned char* o) { o[0] = 1; }", "cgl"
    )
    assert "fp8" not in code


def _values(name):
    """Each finite value of a format that is not negative, in order, by the definition of the format."""
    exponent, mantissa = {"e4m3": (4, 3), "e5m2": (5, 2)}[name]
    offset = 2 ** (exponent - 1) - 1
    values = []
    for byte in range({"e4m3": 0x7F, "e5m2": 0x7C}[name]):
        size, fraction = byte >> mantissa, (byte & (2**mantissa - 1)) / 2**mantissa
        values.append(
            2.0 ** (size - offset) * (1 + fraction)
            if size
            else 2.0 ** (1 - offset) * fraction
        )
    return values


def _nearest(values, value):
    """The byte of the finite value nearest to ``value``, the even one of two that are as near."""
    value = min(value, values[-1])
    distances = [abs(item - value) for item in values]
    least = min(distances)
    near = [byte for byte, distance in enumerate(distances) if distance == least]
    return near[0] if len(near) == 1 or near[0] % 2 == 0 else near[1]


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
@pytest.mark.parametrize("name", ["e4m3", "e5m2"])
def test_functions_round_to_the_nearest_value(tmp_path, name):
    constants = minifloats._CONSTANTS[name]
    values = _values(name)
    probes = [0.0, 1e-30, 1e30, *values, 2 * values[-1]]
    for low, high in zip(values, values[1:]):
        middle = (low + high) / 2
        probes += [middle, middle * (1 - 2.0**-23), middle * (1 + 2.0**-22)]
        # These round to the midpoint in binary32, so they show a second rounding.
        probes += [middle * (1 - 2.0**-40), middle * (1 + 2.0**-40)]
    functions = "".join(
        text.format(name=name, **constants)
        for text in (minifloats._ENCODE, minifloats._ENCODE_DOUBLE, minifloats._DECODE)
    ).replace("__device__ ", "")
    source = tmp_path / "check.cpp"
    source.write_text(
        "#include <cmath>\n#include <cstdio>\n#include <cstring>\n"
        "static unsigned __float_as_uint(float v) { unsigned u; memcpy(&u, &v, 4); return u; }\n"
        "static float __uint_as_float(unsigned u) { float v; memcpy(&v, &u, 4); return v; }\n"
        f"{functions}\n"
        "int main() {\n  double v;\n"
        f'  for (unsigned b = 0; b < 256; ++b) printf("%08x\\n", __float_as_uint(cgl_fp8_{name}_to_float(b)));\n'
        '  while (scanf("%la", &v) == 1)\n'
        f'    printf("%u %u %u\\n", cgl_double_to_fp8_{name}(v), cgl_double_to_fp8_{name}(-v), cgl_float_to_fp8_{name}((float)v));\n'
        "}\n"
    )
    program = tmp_path / "check"
    subprocess.run(["g++", "-O1", "-o", str(program), str(source)], check=True)
    lines = subprocess.run(
        [str(program)],
        input="\n".join(item.hex() for item in [*probes, float("inf")]) + "\nnan\n",
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    decoded = [struct.unpack(">f", bytes.fromhex(line))[0] for line in lines[:256]]
    assert decoded[: len(values)] == values
    assert decoded[128 : 128 + len(values)] == [-item for item in values]
    assert decoded[127] != decoded[127]
    if name == "e5m2":
        assert decoded[0x7C] == float("inf") and decoded[0xFC] == float("-inf")

    encoded = [tuple(map(int, line.split())) for line in lines[256:]]
    largest = len(values) - 1
    for probe, (positive, negative, single) in zip(probes, encoded):
        assert positive == _nearest(values, probe), probe
        assert negative == positive + 128, probe
        narrowed = struct.unpack("f", struct.pack("f", probe))[0]
        assert single == _nearest(values, narrowed), probe
    assert encoded[len(probes)] == (largest, largest + 128, largest)
    assert encoded[-1][2] == 0x7F
