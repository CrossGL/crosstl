"""``while (T x = f())`` and ``for (...; T x = f(); ...)`` declare a variable in each iteration ([stmt.while]/2)."""

import re

import pytest

import crosstl

SOURCE = """#include <metal_stdlib>
using namespace metal;
int next(int v) { return v / 2; }
kernel void run(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    int n = 9;
    float s = 0;
    LOOP
    o[i] = s;
}
"""
WHILE = "while (int k = next(n)) { n = k; if (k == 3) continue; s += float(k); }"
FOR = "for (int j = 0; int k = 4 - j; j++) { if (k == 2) continue; s += float(k); }"


@pytest.mark.parametrize("target", ["metal", "directx", "opengl", "vulkan"])
@pytest.mark.parametrize("loop", [WHILE, FOR, "while (int k = next(n)) n = k;"])
def test_every_target_translates_the_loop(tmp_path, loop, target):
    path = tmp_path / "kernel.metal"
    path.write_text(SOURCE.replace("LOOP", loop), encoding="utf-8")
    assert crosstl.translate(str(path), target, format_output=False)


def test_the_condition_runs_in_each_iteration(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text(SOURCE.replace("LOOP", WHILE), encoding="utf-8")
    text = " ".join(crosstl.translate(str(path), "metal", format_output=False).split())
    assert re.search(
        r"while \(true\) \{ int k = next\(n\); if \(!k\) \{ break; \}", text
    )


def test_a_for_loop_keeps_its_update(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text(SOURCE.replace("LOOP", FOR), encoding="utf-8")
    text = " ".join(crosstl.translate(str(path), "metal", format_output=False).split())
    assert re.search(
        r"for \(int j = 0; ?; ?j\+\+\) \{ int k = 4 - j; if \(!k\) \{ break; \}", text
    )
