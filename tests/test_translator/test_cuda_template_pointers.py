"""CUDA and HIP templates called with pointers, whose element type every target has to know.

A compound assignment or a step of an 8-bit element wraps at 8 bits, also where only the template's argument says so.
"""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

KERNEL = """#include <cstdint>
template <typename T> __device__ T steps(const T* in, T* out, int i) {
    out[i] += in[i];
    out[i] *= 3;
    out[i]++;
    --out[i];
    T old = out[i]++;
    out[i] -= in[i + 1];
    return old;
}
extern "C" __global__ void k(const TYPE* c, TYPE* a, int* r) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    r[i] = steps(c, a, i);
}
"""
TYPES = {
    "uint8_t": ("B", 8, False),
    "int8_t": ("b", 8, True),
    "uint16_t": ("H", 16, False),
    "int16_t": ("h", 16, True),
    "int": ("i", 32, True),
    "uint32_t": ("I", 32, False),
}
ADDED = [100, 7, 250, 3, 90]
HELD = [120, 100, 9, 127]


def _wrapped(value, bits, signed):
    value %= 1 << bits
    return value - (1 << bits) if signed and value >> (bits - 1) else value


def _expected(name):
    _form, bits, signed = TYPES[name]
    added = [_wrapped(value, bits, signed) for value in ADDED]
    held, old = [], []
    for index, value in enumerate(HELD):
        value = _wrapped((value + added[index]), bits, signed)
        value = _wrapped(value * 3, bits, signed)
        old.append(value)
        held.append(_wrapped(value + 1 - added[index + 1], bits, signed))
    return added, held, old


@pytest.mark.parametrize("name", TYPES)
@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl", "metal"])
def test_every_target_knows_the_element_type(tmp_path, target, name):
    path = tmp_path / "k.cu"
    path.write_text(KERNEL.replace("TYPE", name), encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "generic<" not in code and "template" not in code


@pytest.mark.parametrize("name", TYPES)
@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl"])
def test_the_updates_wrap_at_the_width_of_the_element(tmp_path, target, name):
    added, held, old = _expected(name)
    form, bits, signed = TYPES[name]
    if bits == 8 or target != "directx":
        form = "i" if signed else "I"  # Each narrow element is held in 32 bits.
    buffers = [(form, added), (form, HELD), ("i", [0] * 4)]
    written = kernel_values(
        tmp_path, KERNEL.replace("TYPE", name), target, buffers, 4, suffix=".cu"
    )
    assert list(written[1])[:4] == held
    assert list(written[2])[:4] == old
