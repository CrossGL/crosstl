"""Explicit HLSL product underflow, independent of the device's floating-point modes."""

import json
import random
import shutil
import struct
from pathlib import Path

import pytest

from crosstl import translate
from crosstl.backend.DirectX.DirectxCrossGLCodeGen import HLSLToCrossGLConverter
from crosstl.backend.DirectX.DirectxLexer import HLSLLexer
from crosstl.backend.DirectX.DirectxParser import HLSLParser
from crosstl.backend.DirectX.multiplication import HLSLProductError
from crosstl.project import (
    build_runtime_artifact_manifest,
    build_runtime_package,
    load_project_config,
    translate_project,
    validate_project_report,
)
from crosstl.translator.refusals import DirectXSourceRefusal
from tests.conformance.cases import _denorm_inputs, o_half_exact, o_half_ftz
from tests.test_translator.test_memory_views import _run, _vulkan_runtime
from tests.test_translator.test_metal_builtin_ownership import _compile
from tests.test_translator.test_metal_multiplication_profile import _oracle

SOURCE = (Path(__file__).parents[1] / "conformance/cases/h_denorm/src.hlsl").read_text()
PROFILES = ["rne-flush", "rne-gradual"]
GUARD = b"\x5c" * 128


def _translate(tmp_path, source=SOURCE, target="cgl", profile="rne-flush"):
    path = tmp_path / "product.hlsl"
    path.write_text(source, encoding="utf-8")
    return translate(
        str(path),
        backend=target,
        format_output=False,
        source_options={"binary32_multiplication_profile": profile},
    )


def test_default_still_uses_native_products(tmp_path):
    default = _translate(tmp_path, profile=None)
    assert default == translate(
        str(tmp_path / "product.hlsl"), backend="cgl", format_output=False
    )
    assert " * 0.5" in default
    assert "crosstl_hlsl_product" not in default
    with pytest.raises(DirectXSourceRefusal, match="binary32_multiplication_profile"):
        _translate(tmp_path, profile="auto")


@pytest.mark.parametrize("target", ["opengl", "directx"])
def test_vector_products_and_compound_stores_survive_saved_crossgl(tmp_path, target):
    source = SOURCE.replace(
        "o[id.x] = a[id.x] * 0.5f;",
        """
        uint k = id.x;
        float2 pair = float2(a[k++], a[id.x]);
        pair *= 0.5f;
        o[id.x] = (pair * pair).x;
    """,
    )
    cgl = _translate(tmp_path, source)
    assert cgl.count("k++") == 1
    assert "crosstl_hlsl_product_vec2(pair, vec2(" in cgl
    assert cgl.count("float crosstl_hlsl_product_float(") == 1
    path = tmp_path / "saved.cgl"
    path.write_text(cgl)
    generated = translate(str(path), backend=target, format_output=False)
    assert "Berkeley SoftFloat" in generated
    _compile(generated, target, tmp_path)


@pytest.mark.parametrize("profile", PROFILES)
def test_scalar_product_omits_fma_and_unused_normalization(tmp_path, profile):
    generated = _translate(tmp_path, profile=profile)
    assert "uint crosstl_hlsl_product_bits(uint a, uint b)" in generated
    assert "crosstl_hlsl_product_shift_jam" not in generated
    assert ("findMSB" in generated) == (profile == "rne-gradual")


def test_unrelated_products_are_unchanged(tmp_path):
    source = """
        uint64_t wide(uint64_t x, uint64_t y) {return x*y;}
        int imul(int x, int y) {return x*y;}
        double dmul(double x, double y) {return x*y;}
        float16_t hmul(float16_t x, float16_t y) {return x*y;}
        float2x2 mmul(float2x2 x, float2x2 y) {return x*y;}
        static const float folded = 0.5 * 2.0;
        struct V {float x; V operator*(V y) {return y;}};
        V custom(V x, V y) {return x*y;}
    """
    assert _translate(tmp_path, source) == _translate(tmp_path, source, profile=None)


def test_product_helpers_reset_across_inputs():
    converter = HLSLToCrossGLConverter(binary32_multiplication_profile="rne-flush")
    for source, expected in (
        (SOURCE, True),
        ("float identity(float x) {return x;}", False),
    ):
        tree = HLSLParser(HLSLLexer(source).tokenize()).parse()
        assert ("crosstl_hlsl_product_float" in converter.generate(tree)) is expected


def test_helpers_avoid_user_functions(tmp_path):
    source = "float crosstl_hlsl_product_float(float x) {return x;}\n" + SOURCE
    assert "float crosstl_hlsl_product_float_(float a, float b)" in _translate(
        tmp_path, source
    )


@pytest.mark.parametrize(
    "source",
    [
        "uint asuint(float x){return 0u;} float f(float x){return x * x;}",
        "float f(float x){return unknown(x) * x;}",
        "float f(float x, float y){x *= y++; return x;}",
        "float f(float2 x, float y){x.x *= y; return x.x;}",
        "float2 f(float2 x, float3 y){return x*y;}",
        "RWTexture2D<float4> img : register(u0); [numthreads(1,1,1)] void main(uint3 id : SV_DispatchThreadID){img[id.xy] *= 2.0;}",
    ],
)
def test_unproven_products_are_refused(tmp_path, source):
    with pytest.raises(HLSLProductError):
        _translate(tmp_path, source)


def test_report_preserves_profile_and_checks_provenance(tmp_path):
    (tmp_path / "product.hlsl").write_text(SOURCE)
    (tmp_path / "crosstl.toml").write_text("""[project]
targets = ["opengl", "vulkan"]
[project.source_options.directx]
binary32_multiplication_profile = "rne-flush"
[project.source_options.directx.target_options.vulkan]
binary32_multiplication_profile = "rne-gradual"
""")
    report = translate_project(load_project_config(tmp_path), format_output=False)
    path = tmp_path / "report.json"
    report.write_json(path)
    data = report.to_json()
    assert data["summary"]["translatedCount"] == 2, data["diagnostics"]
    assert validate_project_report(path)["success"]
    manifest = build_runtime_artifact_manifest(path)
    assert manifest["success"], manifest
    assert {
        a["target"]: a["provenance"]["binary32MultiplicationProfile"]
        for a in manifest["artifacts"]
    } == dict(zip(("opengl", "vulkan"), PROFILES))
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    assert build_runtime_package(manifest_path, tmp_path / "package")["success"]
    del data["artifacts"][0]["provenance"]["binary32MultiplicationProfile"]
    path.write_text(json.dumps(data))
    result = validate_project_report(path)
    assert not result["success"]
    assert "binary32MultiplicationProfile" in json.dumps(result["diagnostics"])


def _check(tmp_path, source, profile, values, expected):
    env = _vulkan_runtime()
    if env is None or not shutil.which("spirv-as"):
        pytest.skip("needs spirv-as and a host Vulkan runner")
    assembly = _translate(tmp_path, source, "vulkan", profile)
    inputs, outputs = _run(
        tmp_path, env, assembly, [values, b"\xcc" * len(expected) + GUARD]
    )
    assert inputs == values
    assert outputs == expected + GUARD


@pytest.mark.parametrize("profile", PROFILES)
def test_h_denorm_executes_the_selected_reading(tmp_path, profile):
    values = _denorm_inputs()
    oracle = o_half_ftz if profile == "rne-flush" else o_half_exact
    _check(tmp_path, SOURCE, profile, values.tobytes(), oracle(values).tobytes())


@pytest.mark.parametrize("profile", PROFILES)
def test_vector_products_execute_once_on_tiny_and_exceptional_values(tmp_path, profile):

    source = """
        StructuredBuffer<uint> words : register(t0);
        RWStructuredBuffer<uint> products : register(u1);
        [numthreads(64,1,1)] void main(uint3 id : SV_DispatchThreadID) {
            for (uint index = id.x; index < 1024; index += 64) {
                uint i = 2 * index;
                uint k = i;
                float b = asfloat(words[i+1]);
                float2 pair = float2(asfloat(words[k++]), b) * float2(b, asfloat(words[i]));
                pair *= 1.0;
                products[3*index] = asuint(pair.x);
                products[3*index+1] = asuint(pair.y);
                products[3*index+2] = k;
            }
        }
    """
    edges = [
        0x80000000,
        1,
        0x807FFFFF,
        0x00800000,
        0x3F7FFFFF,
        0x40000000,
        0x7F800000,
        0x7FC12345,
    ]
    values = bytearray()
    expected = bytearray()
    pairs = [(a, b) for a in edges for b in edges]
    rng = random.Random(1420)
    pairs.extend(
        (rng.getrandbits(32), rng.getrandbits(32)) for _ in range(1024 - len(pairs))
    )
    for a, b in pairs:
        result = _oracle(a, b, profile == "rne-flush")
        expected.extend(struct.pack("<III", result, result, len(values) // 4 + 1))
        values.extend(struct.pack("<II", a, b))
    _check(tmp_path, source, profile, bytes(values), bytes(expected))
