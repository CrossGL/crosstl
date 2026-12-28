"""The Metal fast fmod drops a negative zero under the default math mode."""

import re
import sys
from pathlib import Path

import pytest

from crosstl import translate
from tests.test_translator.test_metal_safe_math import _translate

CASES = Path(__file__).parents[1] / "conformance/cases"
METAL = CASES / "m_fmod_sign/src.metal"
HLSL = CASES / "h_fmod_remainder/src.hlsl"


@pytest.mark.parametrize("source", (METAL, HLSL))
def test_binary32_fmod_uses_the_precise_overload_without_changing_other_math(source):
    code = translate(str(source), backend="metal", format_output=False)
    assert code.count("metal::precise::fmod(") == 1
    assert "math_mode" not in code
    if source == HLSL:
        assert "fmod(abs(x), abs(y))" in code


@pytest.mark.parametrize("mode", ("fast", "precise"))
def test_explicit_fmod_namespace_survives_saved_crossgl(tmp_path, mode):
    source = METAL.read_text().replace("= fmod(", f"= metal::{mode}::fmod(")
    saved = _translate(tmp_path, "qualified.metal", source, "cgl")
    assert f"{mode}::fmod(" in saved
    metal = _translate(tmp_path, "saved.cgl", saved, "metal")
    assert metal.count(f"metal::{mode}::fmod(") == 1


def test_fmod_keeps_vectors_half_and_source_overloads_distinct(tmp_path):
    source = """
#include <metal_stdlib>
using namespace metal;
float fmod(float x, float y) { return x + y; }
kernel void run(device float *o [[buffer(0)]]) {
    float x = o[0], y = o[1];
    o[2] = ::fmod(x, y);
    o[3] = float(metal::fmod(half(x), half(y)));
    o[4] = metal::fmod(float2(x), float2(y)).x;
}
"""
    metal = _translate(tmp_path, "overloads.metal", source, "metal")
    assert "fmod__metal_overload_1(x, y)" in metal
    assert "fmod(half(x), half(y))" in metal
    assert "metal::precise::fmod(float2(x), float2(y))" in metal


@pytest.mark.skipif(sys.platform != "darwin", reason="requires an Apple Metal device")
@pytest.mark.parametrize("source", (METAL, HLSL))
@pytest.mark.parametrize("config", ("strict", "relaxed"))
def test_signed_zero_on_metal(tmp_path, source, config):
    metal = pytest.importorskip("Metal")
    if metal.MTLCreateSystemDefaultDevice() is None:
        pytest.skip("no Metal device")
    from tests.conformance.cases import _fmod_pairs, o_fmod, o_hlsl_remainder
    from tests.conformance.native import execute_metal

    code = translate(str(source), backend="metal", format_output=False)
    artifact = tmp_path / "translated.metal"
    artifact.write_text(code)
    inputs = _fmod_pairs()
    expected = (o_fmod if source == METAL else o_hlsl_remainder)(inputs).tobytes()
    guard = b"\x7f" * 128
    input_path = tmp_path / "input.bin"
    output_path = tmp_path / "output.bin"
    input_path.write_bytes(inputs.tobytes())
    output_path.write_bytes(b"\xa5" * len(expected) + guard)
    execute_metal(
        {
            "runtime": "metal-apple",
            "directory": tmp_path,
            "artifact": artifact,
            "config": config,
            "entry": re.search(r"kernel void (\w+)\(", code)[1],
            "threads": len(inputs) // 2,
            "group": (64, 1, 1),
            "bindings": [0, 1],
        }
    )
    assert input_path.read_bytes() == inputs.tobytes()
    assert output_path.read_bytes() == expected + guard
