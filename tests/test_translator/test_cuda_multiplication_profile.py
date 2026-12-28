"""Opt-in CUDA and HIP binary32 product rounding, including tiny inputs and outputs."""

import json
import shutil
import struct
from pathlib import Path

import pytest

from crosstl import translate
from crosstl.backend.CUDA.product_profile import ProductProfileError
from crosstl.project import (
    load_project_config,
    translate_project,
    validate_project_report,
)
from tests.conformance.cases import (
    _contraction_inputs,
    _denorm_inputs,
    o_half_exact,
    o_half_ftz,
    o_unfused,
)
from tests.test_translator.test_memory_views import _assembly, _run, _vulkan_runtime
from tests.test_translator.test_metal_multiplication_profile import _oracle

CASES = Path(__file__).parents[1] / "conformance/cases"
SOURCE = (CASES / "u_denorm/src.cu").read_text()
STORE = "outp[i] = inp[i] * 0.5f;"
PROFILES = ("rne-gradual", "rne-flush")
pytestmark = pytest.mark.parametrize("suffix", ["cu", "hip"])


def _translate(tmp_path, suffix, source=SOURCE, target="cgl", profile="rne-gradual"):
    path = tmp_path / f"product.{suffix}"
    path.write_text(source)
    return translate(
        str(path),
        backend=target,
        format_output=False,
        source_options={
            "threadgroup_size": [64, 1, 1],
            "binary32_multiplication_profile": profile,
        },
    )


def test_policy_is_explicit(tmp_path, suffix):
    default = _translate(tmp_path, suffix, profile=None)
    assert "inp[i] * 0.5f" in default and "crosstl_product_bits" not in default
    with pytest.raises(ProductProfileError, match="binary32_multiplication_profile"):
        _translate(tmp_path, suffix, profile="fast")


def test_promotions_and_nested_products(tmp_path, suffix):
    source = "typedef float Scalar;\n" + SOURCE.replace(
        STORE,
        """
    Scalar x = inp[i];
    x *= 2;
    outp[i] = x * (i ? 0.5f : 0.5) + (x * 2.0) + x * (x * 2u);
    """,
    )
    code = _translate(tmp_path, suffix, source)
    assert code.count("asfloat(crosstl_product_bits_") == 3
    assert "x = asfloat(" in code
    assert "(x * (i ? 0.5f : 0.5))" in code
    assert "(x * 2.0)" in code


def test_user_operator_and_integer_products_are_unchanged(tmp_path, suffix):
    source = """
struct S { float x; };
__device__ float operator*(S a, S b) { return a.x + b.x; }
""" + SOURCE.replace(STORE, "S a = {inp[i]}; outp[i] = a * a + i * 2u;")
    code = _translate(tmp_path, suffix, source)
    assert "crosstl_product_bits" not in code
    assert code == _translate(tmp_path, suffix, source, profile=None)


def test_user_symbol_does_not_hide_profiled_intrinsics(tmp_path, suffix):
    source = (
        "__device__ float crosstl_product_bits_(float a) { return a + 1.0f; }\n"
        + SOURCE.replace(
            STORE, "outp[i] = crosstl_product_bits_(inp[i]) * __fmul_rn(inp[i], 0.5f);"
        )
    )
    code = _translate(tmp_path, suffix, source)
    assert code.count("asfloat(crosstl_product_bits__(") == 2
    assert "crosstl_product_bits_(inp[i])" in code


@pytest.mark.parametrize(
    "store",
    [
        "outp[i] = unknown(inp[i]) * 0.5f;",
        "outp[i++] *= 0.5f;",
        "float x = 1.0f; x *= inp[i++]; outp[i] = x;",
    ],
)
def test_ambiguous_products_are_refused(tmp_path, suffix, store):
    with pytest.raises(ProductProfileError):
        _translate(tmp_path, suffix, SOURCE.replace(STORE, store))


def test_profile_refuses_shadowed_bitcasts(tmp_path, suffix):
    source = "__device__ unsigned asuint(float x) { return 1u; }\n" + SOURCE.replace(
        STORE, "outp[i] = asuint(inp[i]) * 0.5f;"
    )
    with pytest.raises(ProductProfileError, match="built-in bit operations"):
        _translate(tmp_path, suffix, source)


def test_per_target_policy_is_in_provenance(tmp_path, suffix):
    source = "cuda" if suffix == "cu" else "hip"
    (tmp_path / f"product.{suffix}").write_text(SOURCE)
    (tmp_path / "crosstl.toml").write_text(f"""[project]
targets = ["directx"]
[project.source_options.{source}.target_options.directx]
binary32_multiplication_profile = "rne-gradual"
""")
    report = translate_project(load_project_config(tmp_path), format_output=False)
    path = tmp_path / "report.json"
    report.write_json(path)
    data = report.to_json()
    assert data["summary"]["translatedCount"] == 1, data["diagnostics"]
    assert validate_project_report(path)["success"]
    provenance = data["artifacts"][0]["provenance"]
    assert provenance["binary32MultiplicationProfile"] == "rne-gradual"
    provenance["binary32MultiplicationProfile"] = "rne-flush"
    path.write_text(json.dumps(data))
    result = validate_project_report(path)
    assert not result["success"]
    assert "binary32MultiplicationProfile" in json.dumps(result["diagnostics"])


def _execute(tmp_path, suffix, source, profile, inputs, expected):
    env = _vulkan_runtime()
    if env is None or not all(
        shutil.which(tool) for tool in ("spirv-as", "spirv-dis", "dxc")
    ):
        pytest.skip("needs DXC, SPIR-V Tools and a host Vulkan runner")
    code = _translate(tmp_path, suffix, source, "directx", profile)
    assembly = _assembly("directx", code)
    assert assembly, code
    guard = b"\x7f" * 128
    results = _run(tmp_path, env, assembly, [inputs, b"\xa5" * len(expected) + guard])
    assert results == [inputs, expected + guard]


@pytest.mark.parametrize("profile", PROFILES)
def test_tiny_products_execute_on_directx_output(tmp_path, suffix, profile):
    values = _denorm_inputs()
    oracle = o_half_ftz if profile == "rne-flush" else o_half_exact
    _execute(
        tmp_path, suffix, SOURCE, profile, values.tobytes(), oracle(values).tobytes()
    )


@pytest.mark.parametrize("profile", PROFILES)
def test_dynamic_operands_execute_once(tmp_path, suffix, profile):
    source = SOURCE.replace(
        STORE,
        """
    unsigned k = 2 * i;
    float product = inp[k++] * inp[2 * i + 1];
    outp[2 * i] = product;
    outp[2 * i + 1] = float(k);
    """,
    )
    edges = [
        0,
        0x80000000,
        1,
        0x807FFFFF,
        0x00800000,
        0x3F000000,
        0x7F800000,
        0xFFC00000,
    ]
    pairs = [(a, b) for a in edges for b in edges]
    values = b"".join(struct.pack("<II", a, b) for a, b in pairs)
    expected = b"".join(
        struct.pack("<If", _oracle(a, b, profile == "rne-flush"), 2 * i + 1)
        for i, (a, b) in enumerate(pairs)
    )
    _execute(tmp_path, suffix, source, profile, values, expected)


def test_mul_rn_stays_separate_from_the_add(tmp_path, suffix):
    values = _contraction_inputs()
    source = (CASES / "u_fmul_rn/src.cu").read_text()
    _execute(
        tmp_path,
        suffix,
        source,
        "rne-gradual",
        values.tobytes(),
        o_unfused(values).tobytes(),
    )


@pytest.mark.parametrize("profile", PROFILES)
def test_halves_round_ties_and_preserve_zero_signs(tmp_path, suffix, profile):
    source = SOURCE.replace(
        STORE,
        """
    unsigned k = i;
    outp[4 * i] = inp[k++] * 0.5f;
    outp[4 * i + 1] = -0.5f * inp[i];
    float x = inp[i];
    x *= .5f;
    outp[4 * i + 2] = x;
    outp[4 * i + 3] = float(k);
    """,
    )
    code = _translate(tmp_path, suffix, source, profile=profile)
    assert code.count("asfloat(crosstl_halve_bits_") == 3
    assert "crosstl_product_bits" not in code
    assert "findMSB" not in code
    # Include the carry from the largest tiny product to the first normal.
    edges = [
        0,
        1,
        2,
        3,
        5,
        7,
        0x7FFFFF,
        0x800000,
        0x800001,
        0xFFFFFE,
        0xFFFFFF,
        0x1000000,
        0x3F000000,
        0x7F7FFFFF,
        0x7F800000,
        0x7FC00000,
    ]
    words = [sign | x for x in edges for sign in (0, 0x80000000)] * 2
    expected = bytearray()
    for index, word in enumerate(words):
        positive = _oracle(word, 0x3F000000, profile == "rne-flush")
        negative = _oracle(word, 0xBF000000, profile == "rne-flush")
        expected.extend(struct.pack("<IIIf", positive, negative, positive, index + 1))
    _execute(
        tmp_path, suffix, source, profile, struct.pack("<64I", *words), bytes(expected)
    )


def test_halving_coexists_with_general_binary32_products(tmp_path, suffix):
    source = SOURCE.replace(STORE, "outp[i] = 0.5f * inp[i] + inp[i] * 0.50001f;")
    code = _translate(tmp_path, suffix, source)
    assert code.count("asfloat(crosstl_halve_bits_") == 1
    assert code.count("asfloat(crosstl_product_bits_") == 1
