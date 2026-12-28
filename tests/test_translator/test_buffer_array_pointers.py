"""Pointers into the buffers of an array, such as PyTorch's ``args.params[t] + offset``.

HLSL, GLSL, Slang and SPIR-V have no pointer into an array of buffers. Such a pointer is written as the number of its
buffer and the index of its element, also where a function takes it.
"""

import re
import struct

import pytest

import crosstl
from crosstl.translator.codegen.directx_values import (
    DirectXResourcePointerParameterError,
)
from crosstl.translator.codegen.opengl_values import OpenGLStoragePointerError
from crosstl.translator.diagnostics import TranslationDiagnostic
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

REFUSALS = (
    TranslationDiagnostic,
    DirectXResourcePointerParameterError,
    OpenGLStoragePointerError,
)
LANGUAGES = {"directx": "hlsl", "opengl": "glsl", "slang": "slang", "vulkan": "spirv"}

HEADER = """#include <metal_stdlib>
using namespace metal;
struct Args {
  metal::array<device float*, 4> params [[id(0)]];
  metal::array<device float*, 4> grads [[id(4)]];
};
inline float total(device float* v, uint n) {
  float s = 0;
  for (uint i = 0; i < n; i++) { s += v[i]; }
  return s;
}
inline float twice(device float* v) { return 2.0f * total(v, 2u); }
inline void step(device float& p, device float& g, float rate) { p -= g * rate; g = rate; }
kernel void run(device Args& args [[buffer(0)]], constant uint& t [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
"""

# One entry per form of the pointer: a local that is kept, one that moves, an argument and a reference argument.
STATEMENTS = {
    "local": "device float* p = args.params[t] + 1; p[i] = args.grads[t][i] + p[2];",
    "moved": (
        "device float* p = args.params[t]; p += 1; *p++ = 5.0f; p[0] = 6.0f; p--; p[-1] = 7.0f;"
    ),
    "argument": (
        "args.params[t][0] = total(args.grads[t] + 1, 2u) + twice(args.grads[t]);"
    ),
    "named": (
        "device float* g = args.grads[t] + 1; args.params[t][0] = total(g, 2u) + twice(g + 1);"
    ),
    "constant": (
        "args.params[1][0] = total(args.grads[2] + 1, 2u) + twice(args.grads[2]);"
    ),
    "reference": (
        "auto p = args.params[t] + 1; auto g = args.grads[t]; step(*(p + i), *(g + i), 0.5f);"
    ),
    "taken": (
        "auto p = args.params[t] + 2u * t - i; auto g = args.grads[t] - t + 8; p[i] -= g[i + 1] + twice(g - i);"
    ),
}


def translate(tmp_path, source, target, suffix=".metal"):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), target, format_output=False)


def validate(code, target):
    language = LANGUAGES[target]
    if not validators.missing(language):
        entry = {
            "hlsl": lambda: validators.hlsl_entry(code, "compute"),
            "slang": lambda: validators.slang_entry(code, "compute"),
        }.get(language, lambda: "main")()
        verdict = validators.validate(language, code, "compute", entry)
        assert verdict.accepted, verdict.log[-1500:] + code


@pytest.mark.parametrize("target", LANGUAGES)
@pytest.mark.parametrize("form", STATEMENTS)
def test_a_pointer_into_an_array_of_buffers(tmp_path, target, form):
    code = translate(tmp_path, HEADER + STATEMENTS[form] + "\n}\n", target)
    validate(code, target)


def run_opengl(code, buffers):
    """The floats of each buffer after one invocation of ``code``; skips where the machine has no OpenGL."""
    moderngl = pytest.importorskip("moderngl")
    try:
        context = moderngl.create_standalone_context(require=430, backend="egl")
    except Exception as error:  # moderngl raises plain exceptions
        pytest.skip(f"no OpenGL 4.3 context: {error}")
    try:
        shader = context.compute_shader(code)
        storage = {}
        for binding, (kind, values) in buffers.items():
            data = struct.pack(f"<{len(values)}{kind}", *values)
            storage[binding] = context.buffer(data)
            storage[binding].bind_to_storage_buffer(binding)
        shader.run(group_x=1)
        context.finish()
        return {
            binding: list(
                struct.unpack(f"<{len(values)}{kind}", storage[binding].read())
            )
            for binding, (kind, values) in buffers.items()
        }
    finally:
        context.release()


ELEMENTS = """shader Probe {
    RWStructuredBuffer<float> rws[2];
    RWStructuredBuffer<uint> pick;
    RWStructuredBuffer<float> outp;
    float sum(buffer float* v, uint n) {
        float s = 0.0;
        for (uint i = 0u; i < n; i++) { s += v[i]; }
        return s;
    }
    float pair(buffer float* v) { return sum(v, 2u); }
    float first(RWStructuredBuffer<float> v) { return v[0]; }
    void put(buffer float* v, float x) { v[0] = x; v += 1; v[0] = x + 1.0; }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            uint k = pick[0];
            outp[0] = pair(SUBSCRIPT + 1);
            buffer float* p = SUBSCRIPT;
            k = 1u - k;
            outp[1] = p[1] + sum(p, 1u);
            p += 2;
            outp[2] = *p + first(SUBSCRIPT);
            put(p, 9.0);
        }
    }
}
"""


@pytest.mark.parametrize("subscript", ["rws[k]", "rws[NonUniformResourceIndex(k)]"])
@pytest.mark.parametrize("chosen", [0, 1])
def test_the_values_of_the_chosen_buffer(tmp_path, chosen, subscript):
    """A pointer keeps the buffer it was given when the subscript changes afterwards."""
    source = ELEMENTS.replace("SUBSCRIPT", subscript)
    code = translate(tmp_path, source, "opengl", ".cgl")
    validate(code, "opengl")
    data = [[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]]
    buffers = {0: ("f", data[0]), 1: ("f", data[1]), 2: ("I", [chosen])}
    buffers[3] = ("f", [0.0] * 3)
    after = run_opengl(code, buffers)
    here, other = data[chosen], data[1 - chosen]
    expected = [here[1] + here[2], here[1] + here[0], here[2] + other[0]]
    assert after[3] == expected
    assert after[chosen] == [here[0], here[1], 9.0, 10.0]
    assert after[1 - chosen] == other


def test_the_values_in_front_of_a_place(tmp_path):
    """``p + 3 - back`` with an unsigned ``back`` counts down from ``p + 3``, also where the sum has 64 bits."""
    source = """shader Probe {
        RWStructuredBuffer<float> rws[2];
        RWStructuredBuffer<uint> pick;
        RWStructuredBuffer<float> outp;
        float next(buffer float* v) { return v[1]; }
        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            void main() {
                uint back = pick[0];
                int64_t far = int64_t(back);
                buffer float* p = rws[back - 1u] + 3 - back;
                buffer float* q = rws[back - 1u] - back + far + 1;
                outp[0] = p[0];
                outp[1] = p[-1] + q[2];
                outp[2] = next(rws[0] + 2 - back);
                outp[3] = next(p - back);
                outp[4] = next(rws[0] - back + 3);
            }
        }
    }
    """
    code = translate(tmp_path, source, "opengl", ".cgl")
    validate(code, "opengl")
    first, second = [1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]
    buffers = {0: ("f", first), 1: ("f", second), 2: ("I", [2]), 3: ("f", [0.0] * 5)}
    after = run_opengl(code, buffers)
    assert after[3] == [20.0, 10.0 + 40.0, 2.0, 10.0, 3.0]


@pytest.mark.parametrize("target", ["directx", "vulkan"])
def test_a_buffer_number_that_differs_between_lanes_stays_marked(tmp_path, target):
    source = ELEMENTS.replace("SUBSCRIPT", "rws[NonUniformResourceIndex(k)]")
    code = translate(tmp_path, source, target, ".cgl")
    validate(code, target)
    if target == "directx":
        assert not re.findall(r"rws\[(?!NonUniformResourceIndex\()[a-z]\w*", code), code
    else:
        assert re.search(r"OpDecorate %\w+ NonUniform", code), code


@pytest.mark.parametrize("target", LANGUAGES)
def test_a_pointer_that_changes_its_buffer_is_refused(tmp_path, target):
    statement = "device float* p = args.params[t]; if (i > 2) { p = args.grads[t]; } p[i] = 1.0f;"
    with pytest.raises(REFUSALS):
        translate(tmp_path, HEADER + statement + "\n}\n", target)


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_an_array_of_local_pointers_may_move(tmp_path, target):
    """``xc`` keeps the row it was given, though the array points to another one afterwards."""
    source = """#include <metal_stdlib>
using namespace metal;
kernel void run(device const float* x [[buffer(0)]], device float* o [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
  device const float* rows[2];
  for (int v = 0; v < 2; v++) { rows[v] = x + v * 2; }
  device const float* xc = rows[1] + i;
  rows[1] = x;
  o[i] = xc[0] + 100.0f * rows[1][i];
}
"""
    buffers = [("f", [1.0, 2.0, 3.0, 4.0]), ("f", [0.0, 0.0])]
    values = kernel_values(tmp_path, source, target, buffers, 2)
    assert values[1] == [103.0, 204.0]
