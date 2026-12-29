"""DirectX precision must survive the JIT even if it combines adjacent DXIL operations."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from crosstl import translate

CASES = Path(__file__).parents[1] / "conformance" / "cases"
PRODUCT = "__crossgl_precise_product_float"


@pytest.mark.parametrize(
    "case",
    [
        "c_fp_contract_off",
        "g_precise",
        "m_contract_off",
        "s_nocontraction",
        "u_fmul_rn",
        "h_precise",
    ],
)
def test_product_rounds_before_addition(tmp_path, case):
    source = next((CASES / case).glob("src.*"))
    options = (
        {"threadgroup_size": [64, 1, 1]}
        if case in {"u_fmul_rn", "m_contract_off", "c_fp_contract_off"}
        else {}
    )
    code = translate(
        str(source), backend="directx", source_options=options, format_output=False
    )
    assert code.count(PRODUCT) == 2, code
    assert "asuint(" in code and "((odd * odd) & 4u)" in code
    dxc = shutil.which("dxc")
    if not dxc:
        return
    shader = tmp_path / "result.hlsl"
    shader.write_text(code)
    assembly = tmp_path / "result.ll"
    for mode in ([], ["-Gis"]):
        subprocess.run(
            [
                dxc,
                str(shader),
                "-T",
                "cs_6_0",
                "-E",
                "CSMain",
                "-HV",
                "2021",
                "-O3",
                "-Fo",
                str(tmp_path / "result.dxil"),
                "-Fc",
                str(assembly),
                *mode,
            ],
            check=True,
        )
        body = assembly.read_text()
        assert re.search(
            r"fmul float .*?xor i32 .*?f(?:sub|add) float ", body, re.S
        ), body


def _product_shader(tmp_path, kind, qualifier="precise ", earlier=""):
    path = tmp_path / "source.hlsl"
    path.write_text(f"""
        StructuredBuffer<{kind}> src : register(t0);
        RWStructuredBuffer<{kind}> dst : register(u1);
        {earlier}
        [numthreads(64, 1, 1)]
        void main(uint3 tid : SV_DispatchThreadID) {{
            uint i = tid.x;
            {kind} a = src[2*i];
            {kind} b = src[2*i + 1];
            {kind} {PRODUCT} = a;
            {qualifier}{kind} rounded = a * b;
            dst[i] = rounded - {PRODUCT};
        }}
        """)
    return translate(str(path), backend="directx", format_output=False)


@pytest.mark.parametrize("kind", ["float2", "float3", "float4"])
def test_products_are_rounded_in_each_vector_lane(tmp_path, kind):
    code = _product_shader(tmp_path, kind)
    assert f"precise {kind} __crossgl_precise_product_{kind}(" in code
    assert f"uint{kind[-1]} bits = asuint(product);" in code


@pytest.mark.parametrize(
    "kind, qualifier",
    [("float", ""), ("int", "precise "), ("uint", "precise "), ("double", "precise ")],
)
def test_no_product_helper_for_ordinary_functions_or_other_widths(
    tmp_path, kind, qualifier
):
    code = _product_shader(tmp_path, kind, qualifier)
    assert "odd * odd" not in code


def test_product_helper_avoids_local_in_a_function_emitted_later(tmp_path):
    code = _product_shader(
        tmp_path,
        "float",
        earlier="precise float before(float x, float y) { return x * y; }",
    )
    assert f"precise float {PRODUCT}_(float product)" in code
    assert code.count(f"{PRODUCT}_(") == 3
    assert f"float {PRODUCT} = a;" in code


def test_a_product_of_a_double_and_a_float_stays_a_double(tmp_path):
    source = """shader Mixed {
      RWStructuredBuffer<double> values @register(u0);
      precise double half_less(double x, double y) { return 0.5 * y - x; }
      precise double2 both(double2 x, float y) { return x * y - x; }
      compute { layout(local_size_x = 1) in; void main() {
        values[0] = half_less(values[1], values[2]) + both(double2(values[1], values[2]), 0.5).y;
      } }
    }"""
    path = tmp_path / "mixed.cgl"
    path.write_text(source)
    code = translate(str(path), backend="directx", format_output=False)
    assert PRODUCT not in code
