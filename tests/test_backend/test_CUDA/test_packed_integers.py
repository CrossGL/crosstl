"""CUDA's SIMD intrinsics on bytes and halfwords packed into a word."""

from __future__ import annotations

import random

import pytest

import crosstl
from crosstl.backend.CUDA import packed_integers
from tests.test_translator.test_atomic_load_forms import _binary
from tests.test_translator.test_slang_value_resizes import run_compute
from tools.coverage import validators

OPERATIONS = [
    operation + parts
    for operation in (*packed_integers._BINARY, *packed_integers._SUMS)
    for parts in "24"
]
UNARY = [operation + parts for operation in packed_integers._UNARY for parts in "24"]
TARGETS = ("cuda", "hip", "mojo", "opencl", "rust", "metal", "directx", "slang", "wgsl", "opengl", "vulkan")  # fmt: skip
NAMES = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv"}


def _kernel(count):
    lines = [f"o[n + {i}] = __v{name}(x, y);" for i, name in enumerate(OPERATIONS)]
    lines += [
        f"o[n + {len(OPERATIONS) + i}] = __v{name}(x);" for i, name in enumerate(UNARY)
    ]
    body = "\n    ".join(lines)
    return f"""extern "C" __global__ void k(unsigned int* o, const unsigned int* a) {{
  for (int i = 0; i < {count}; ++i) {{
    unsigned int x = a[2 * i], y = a[2 * i + 1];
    int n = i * {len(lines)};
    {body}
  }}
}}
"""


def _translate(tmp_path, source, target, suffix="cu"):
    path = tmp_path / f"kernel.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def _expected(name, a, b):
    """The result the CUDA Math API documents, part by part."""
    operation, width = name[:-1], 32 // int(name[-1])
    size, half = 1 << width, 1 << (width - 1)
    signed = operation.endswith("s") and operation not in ("addus", "subus")
    signed = signed or operation in ("abs", "neg")

    def parts(word):
        for at in range(0, 32, width):
            part = (word >> at) % size
            yield part - size if signed and part >= half else part

    def clamp(value):
        return max(-half, min(half - 1, value)) if signed else max(0, min(size - 1, value))  # fmt: skip

    def average(total):
        return -((-total + 1) // 2) if signed and total < 0 else (total + 1) // 2

    compare = {
        "eq": lambda x, y: x == y,
        "ne": lambda x, y: x != y,
        "ge": lambda x, y: x >= y,
        "gt": lambda x, y: x > y,
        "le": lambda x, y: x <= y,
        "lt": lambda x, y: x < y,
    }
    rules = {
        "add": lambda x, y: x + y,
        "addss": lambda x, y: clamp(x + y),
        "addus": lambda x, y: clamp(x + y),
        "sub": lambda x, y: x - y,
        "subss": lambda x, y: clamp(x - y),
        "subus": lambda x, y: clamp(x - y),
        "avgs": lambda x, y: average(x + y),
        "avgu": lambda x, y: average(x + y),
        "haddu": lambda x, y: (x + y) // 2,
        "abs": lambda x, y: abs(x),
        "absss": lambda x, y: clamp(abs(x)),
        "neg": lambda x, y: -x,
        "negss": lambda x, y: clamp(-x),
    }
    if operation in rules:
        rule = rules[operation]
    elif operation[:3] in ("cmp", "set"):
        true = size - 1 if operation[:3] == "cmp" else 1
        rule = lambda x, y: true * compare[operation[3:5]](x, y)  # noqa: E731
    elif operation[:3] in ("max", "min"):
        rule = max if operation[:3] == "max" else min
    else:
        rule = lambda x, y: abs(x - y)  # noqa: E731
    results = [rule(x, y) for x, y in zip(parts(a), parts(b))]
    if operation.startswith("sad"):
        return sum(results)
    return sum((item % size) << (index * width) for index, item in enumerate(results))


@pytest.mark.parametrize("target", TARGETS)
def test_every_operation_translates(tmp_path, target):
    code = _translate(tmp_path, _kernel(1), target)
    assert "__v" not in code
    assert target == "vulkan" or "cgl_vsubss4" in code
    name = NAMES.get(target, target)
    if validators.available(name):
        verdict = validators.validate(name, code, "compute")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("target", ["opengl", "directx", "slang", "vulkan", "wgsl"])
def test_values(tmp_path, target):
    random.seed(4)
    pairs = [
        (0x80FF7F00, 0x7F80FF01),
        (0x80808080, 0x80808080),
        (0x1234ABA5, 0x1234ABA6),
        (0x00000000, 0xFFFFFFFF),
        *((random.getrandbits(32), random.getrandbits(32)) for _ in range(28)),
    ]
    binary = _binary(tmp_path, target, _translate(tmp_path, _kernel(len(pairs)), target))  # fmt: skip
    names = [*OPERATIONS, *UNARY]
    results = run_compute(
        tmp_path,
        binary,
        [
            ("I", [0] * (len(pairs) * len(names))),
            ("I", [word for pair in pairs for word in pair]),
        ],
    )[0]
    for index, (a, b) in enumerate(pairs):
        for position, name in enumerate(names):
            got = results[index * len(names) + position]
            assert got == _expected(name, a, b), (name, hex(a), hex(b), hex(got))


def test_hip_source_and_only_the_used_ones(tmp_path):
    source = """#include <hip/hip_runtime.h>
extern "C" __global__ void k(int* o, int a, int b) { o[0] = __vsubss4(a | b, 0x20202020); }
"""
    code = _translate(tmp_path, source, "cuda", "hip")
    assert "cgl_vsubss4(" in code
    assert "cgl_vadd" not in code


def test_a_function_of_the_program_keeps_its_name(tmp_path):
    source = """__device__ unsigned int __vsub4(unsigned int a, unsigned int b) { return a ^ b; }
extern "C" __global__ void k(unsigned int* o) { o[0] = __vsub4(o[1], o[2]); }
"""
    code = _translate(tmp_path, source, "hip")
    assert "cgl_vsub4" not in code
    assert "a ^ b" in code
