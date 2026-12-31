"""A generic CUDA or HIP caller can select a non-double overload on Metal."""

import shutil
import struct

import pytest

from crosstl import _crosstl as ct
from crosstl.translator.codegen import get_codegen
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.semantics.typed_template_calls import instantiate_typed_calls

from .double_values import assert_same_values, has_no_double
from .test_byte_address_buffers import _run_metal
from .test_memory_views import _run, _vulkan_runtime
from .test_metal_double_copies import _translate

SOURCE = """
__device__ float activation(float x) { return x * 2.0f; }
__device__ double activation(double x) { return x * 3.0; }
template<typename T> __device__ T inner(T x, T scale) {
    if (x > T(0)) return x;
    return scale * activation(x);
}
template<typename T> __device__ T outer(T x, T scale) {
    return inner(x, scale);
}
extern "C" __global__ void run(const float* src, const float* scale, float* out) {
    unsigned i = threadIdx.x;
    out[i + 1] = outer(src[i], scale[i]);
}
"""


def _source(suffix, kind):
    if kind == "float":
        return SOURCE
    scalar = (
        "__half"
        if kind == "half"
        else {"cu": "__nv_bfloat16", "hip": "hip_bfloat16"}[suffix]
    )
    helper = f"__device__ {scalar} activation({scalar} x) {{ return x + x; }}"
    return helper + SOURCE.replace("float*", scalar + "*")


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("kind", ["float", "half", "bfloat"])
def test_specialize_the_caller_and_its_caller(tmp_path, suffix, kind):
    code = _translate(tmp_path, suffix, _source(suffix, kind))
    assert f"{kind} activation({kind} x)" in code
    assert code.count(" activation(") == 2
    assert "double" not in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_an_explicit_template_argument(tmp_path, suffix):
    selected = SOURCE.replace("outer(src", "outer<float>(src")
    code = _translate(tmp_path, suffix, selected)
    assert "float activation(float x)" in code and "double" not in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "replacement",
    [
        "return scale * activation((double)x);",
        "{ double x = scale; return activation(x); }",
        "return scale * activation(x + 1.0);",
    ],
)
def test_an_actual_double_is_computed(tmp_path, suffix, replacement):
    source = SOURCE.replace("return scale * activation(x);", replacement)
    code = _translate(tmp_path, suffix, source)
    assert has_no_double(code) and "cgl_double_mul(" in code
    src = [1.0, -0.1, -3.7, 0.0, -1e-30, 2.5]
    buffers = [("f", src), ("f", [0.3, 0.7, 1.0, 2.0, -5.5, 1.0]), ("f", [9.0] * 7)]
    assert_same_values(tmp_path, source, buffers, 6, "." + suffix)


def _example(kind):
    def pack(values):
        if kind == "bfloat":
            # Small integer results have no low fraction bits.
            return b"".join(struct.pack("<f", value)[2:] for value in values)
        fmt = "e" if kind == "half" else "f"
        return struct.pack(f"<{len(values)}{fmt}", *values)

    src = [float(i % 17 - 8) for i in range(64)]
    scale = [float(i % 3 + 1) for i in range(64)]
    result = [x if x > 0 else 2 * x * a for x, a in zip(src, scale)]
    guard = b"\xab" * len(pack([0]))
    buffers = {
        "src": pack(src) + guard,
        "scale": pack(scale) + guard,
        "out": guard + b"\x55" * len(pack(result)) + guard,
    }
    return buffers, dict(buffers, out=guard + pack(result) + guard)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("kind", ["float", "half", "bfloat"])
def test_transitive_overload_on_metal(tmp_path, suffix, kind):
    code = _translate(tmp_path, suffix, _source(suffix, kind))
    buffers, expected = _example(kind)
    assert _run_metal(code, buffers, threads=64) == expected


@pytest.mark.parametrize("suffix,language", [("cu", "cuda"), ("hip", "hip")])
def test_execute_transitive_overload_on_vulkan(tmp_path, suffix, language):
    path = tmp_path / ("choice." + suffix)
    path.write_text(SOURCE)
    target = ct._target_program(
        str(path),
        "metal",
        language,
        include_paths=None,
        defines=None,
        source_options={"threadgroup_size": [64, 1, 1]},
        entry_point=None,
    )
    assembly = get_codegen("vulkan").generate(target.program)
    assert "OpTypeFloat 64" not in assembly
    if not shutil.which("spirv-as"):
        pytest.skip("spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    buffers, expected = _example("float")
    assert _run(tmp_path, env, assembly, buffers.values()) == list(expected.values())


@pytest.mark.parametrize(
    "source,target,uses_types,expected",
    [
        ("cuda", "metal", True, 3),
        ("hip", "metal", True, 3),
        ("cuda", "metal", False, 0),
        ("cgl", "metal", True, 3),
        ("cuda", "opengl", True, 0),
    ],
)
def test_templates_beside_doubles_need_instances_in_metal(
    source, target, uses_types, expected
):
    shader = """
    shader S {
        float activation(float x) { return x; }
        double activation(double x) { return x * 3.0; }
        generic<T> T inner(T x) { return activation(x); }
        generic<T> T outer(T x) { return inner(x); }
        generic<T> T untouched(T x) { return x; }
        compute {
            layout(local_size_x=1) in;
            void main() {
                float v = 2.0f;
                float y = outer(v);
                float z = untouched(v);
            }
        }
    }
    """
    program = Parser(Lexer(shader).get_tokens()).parse()
    assert instantiate_typed_calls(program, source, target, uses_types) == expected
    remaining = {f.name for f in program.functions if f.generic_params}
    # Metal computes doubles in integers, so the type of every value beside one must be known.
    assert remaining == (set() if expected else {"inner", "outer", "untouched"})
