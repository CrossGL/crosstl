"""HLSL's ``[unroll]`` is an order, so output for it keeps the hints of small loops only."""

import re

import pytest

import crosstl
from tools.coverage import validators

# A tile is loaded row by row, and each loop asks to be unrolled, as MLX's matrix kernels do.
TILES = """#include <metal_stdlib>
using namespace metal;
#define UNROLL _Pragma("clang loop unroll(full)")
constant int ROWS = 32;
float scaled(float x) { return x * 3.0f + 1.0f; }
void load(threadgroup float* tile, const device float* src, int stride) {
  UNROLL for (int row = 0; row < ROWS; row++) {
    UNROLL for (int column = 0; column < 4; column++) {
      tile[row * 4 + column] = scaled(src[row * stride + column]);
    }
  }
}
kernel void tiles(const device float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                  threadgroup float* tile [[threadgroup(0)]], uint i [[thread_index_in_threadgroup]]) {
  load(tile, src, 8);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sum = 0;
  UNROLL for (int c = 0; c < 3; c++) { sum += tile[i * 4 + c]; }
  dst[i] = sum;
}
"""
HLSL = """RWStructuredBuffer<float> values : register(u0);
[numthreads(1, 1, 1)]
void CSMain() {
  float sum = 0;
  [unroll] for (int row = 0; row < 32; row++) {
    [unroll] for (int column = 0; column < 4; column++) {
      sum += values[row * 8 + column] * 3.0 + values[row + 1] * values[column + 2];
    }
  }
  values[0] = sum;
}
"""


def _loops(code):
    """The bound of each loop, and whether it is unrolled."""
    return {
        bound: bool(hint)
        for hint, bound in re.findall(
            r"^[ \t]*(\[unroll\]\s*|#pragma[^\n]*\n\s*)?for \([^;]*;[^;]*< (\w+)",
            code,
            re.MULTILINE,
        )
    }


def _translate(tmp_path, name, source, target):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ("directx", "slang"))
def test_only_small_loops_are_unrolled(tmp_path, target):
    code = _translate(tmp_path, "tiles.metal", TILES, target)
    assert _loops(code) == {"ROWS": False, "4": True, "3": True}


def test_the_driver_gets_every_hint_in_metal(tmp_path):
    code = _translate(tmp_path, "tiles.metal", TILES, "metal")
    assert code.count("unroll(full)") == 3


@pytest.mark.parametrize("target", ("directx", "slang"))
def test_orders_of_hlsl_are_kept(tmp_path, target):
    code = _translate(tmp_path, "sum.hlsl", HLSL, target)
    assert _loops(code) == {"32": True, "4": True}


def test_a_copied_function_counts_in_the_size_of_its_loop(tmp_path):
    steps = " ".join(f"x = x * {n}.0f + x;" for n in range(2, 30))
    source = TILES.replace("return x * 3.0f + 1.0f;", f"{steps} return x;")
    code = _translate(tmp_path, "tiles.metal", source, "directx")
    assert _loops(code) == {"ROWS": False, "4": False, "3": True}


def test_directx_compiles_the_remaining_loops(tmp_path):
    if not validators.available("hlsl"):
        pytest.skip("dxc is not installed")
    verdict = validators.validate(
        "hlsl", _translate(tmp_path, "tiles.metal", TILES, "directx")
    )
    assert verdict.accepted, verdict.log
