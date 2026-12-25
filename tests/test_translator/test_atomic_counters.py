"""GLSL atomic counters in the languages that have none, as elements of storage buffers.

Metal, HLSL, SPIR-V, CUDA, HIP, Rust and Mojo output refused ``atomic_uint`` and its functions, and WGSL and Slang
output refused a counter whose binding point has the number of a buffer.
"""

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from tests.test_translator.test_memory_views import _results

COUNTERS = """#version 460
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Words { uint outp[]; };
layout(binding = 0) uniform atomic_uint first;
layout(binding = 0, offset = 8) uniform atomic_uint third;
layout(binding = 0) uniform atomic_uint more[2];
layout(binding = 2) uniform atomic_uint other;
void main() {
    uint k = outp[0];
    outp[0] = atomicCounterIncrement(first);
    outp[1] = atomicCounterDecrement(first) + atomicCounter(third) * 10u;
    outp[2] = atomicCounterAdd(third, 5u);
    outp[3] = atomicCounterSubtract(more[0], 3u);
    outp[4] = atomicCounterMax(more[k], 90u) + atomicCounterMin(more[k], 60u);
    outp[5] = atomicCounterExchange(other, 0xf0u);
    atomicCounterOr(other, 0x0fu);
    atomicCounterAnd(other, 0x3cu);
    atomicCounterXor(other, 1u);
    outp[6] = atomicCounterCompSwap(other, 0x3du, 7u);
}
"""


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "slang"])
def test_counters_share_the_buffer_of_their_binding_point(tmp_path, target):
    # The words have binding 0, so the counters of binding point 0 take the next free number.
    words = [1, 0, 0, 0, 0, 0, 0]
    buffers = [words, [4, 0, 20, 30, 40], [9]]
    outp, zero, two = _results(tmp_path, target, COUNTERS, ".comp", buffers)
    assert outp == [4, 204, 20, 30, 40 + 90, 9, 0x3D]
    assert zero == [4, 0, 25, 27, 60]
    assert two == [7]


@pytest.mark.parametrize(
    "target", ["metal", "directx", "cuda", "hip", "rust", "mojo", "opengl", "cgl"]
)
def test_only_opengl_keeps_the_counters(tmp_path, target):
    path = tmp_path / "shader.comp"
    path.write_text(COUNTERS)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert ("atomic_uint third" in code) == (target in {"opengl", "cgl"})


COUNTER_ARGUMENTS = """#version 460
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Words { uint outp[]; };
layout(binding = 0) uniform atomic_uint c;
layout(binding = 0, offset = 8) uniform atomic_uint d[2];
%s
uint next(atomic_uint counter) { return atomicCounterIncrement(counter); }
void main() { uint k = outp[0]; outp[0] = next(c); outp[1] = next(d[k]); outp[2] = next(d[0]);%s }
"""


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "slang"])
def test_functions_take_counters_of_one_binding_point(tmp_path, target):
    buffers = [[1, 0, 0], [5, 0, 7, 9]]
    source = COUNTER_ARGUMENTS % ("", "")
    outp, zero = _results(tmp_path, target, source, ".comp", buffers)
    assert (outp, zero) == ([5, 9, 7], [6, 0, 8, 10])


def test_a_counter_argument_of_several_buffers_is_refused(tmp_path):
    path = tmp_path / "shader.comp"
    other = "layout(binding = 2) uniform atomic_uint e;"
    path.write_text(COUNTER_ARGUMENTS % (other, " outp[3] = next(e);"))
    with pytest.raises(TranslationDiagnostic, match="several atomic counter buffers"):
        crosstl.translate(str(path), backend="metal")
