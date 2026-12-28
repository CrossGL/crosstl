"""Metal binary32 truth tests with raw words, independently selected by spelling."""

import json
import os
import sys
from functools import partial

import pytest

from crosstl import translate
from crosstl.backend.Metal.MetalCrossGLCodeGen import (
    MetalBooleanConversionProfileError,
    MetalToCrossGLConverter,
)
from crosstl.project import (
    build_runtime_artifact_manifest,
    load_project_config,
    translate_project,
    validate_project_report,
)
from tests.test_translator import test_fused_math as native
from tests.test_translator.test_metal_builtin_ownership import _compile

REQUIRE_ENV = "CROSTL_REQUIRE_BOOLEAN_CONVERSIONS"
PRESERVE = "preserve-subnormals"
FLUSH = "flush-subnormals"
GUARD = 0xDEADBEEF
WORDS = (
    0,
    0x80000000,
    1,
    0x80000001,
    0x7FFFFF,
    0x807FFFFF,
    0x800000,
    0x80800000,
    0x3F800000,
    0xBF800000,
    0x7F800000,
    0x7FC00001,
)
FLAGS = ("-std=metal3.1", "-fno-fast-math", "-Werror")
ORIGINAL = """#include <metal_stdlib>
using namespace metal;
kernel void convert_bool(const device uint* values [[buffer(0)]],
                         device uint* results [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    float a = as_type<float>(values[2u * i]);
    results[4u + 2u * i] = uint(bool(a));
    results[5u + 2u * i] = as_type<uint>(a);
}
"""
FORMS = (
    "constructor",
    "cast",
    "static_cast",
    "initializer",
    "assignment",
    "argument",
    "return",
    "conditional",
    "negation",
    "logical",
    "condition",
    "vector_constructor",
    "vector_components",
)
SOURCE = """#include <metal_stdlib>
using namespace metal;
using Real = float;
bool receive(bool flag) { return flag; }
bool answer(Real x) { return x; }
float record(thread uint& count, float x) { count += 1u; return x; }
float2 pair_value(thread uint& count, float x, float y) { count += 1u; return float2(x,y); }
kernel void convert_bool(const device uint* values [[buffer(0)]],
                         device uint* results [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    Real a = as_type<float>(values[2u*i]);
    float b = as_type<float>(values[2u*i+1u]);
    uint count = 0u;
    bool direct = bool(a);
    bool c_style = (bool)a;
    bool forced = static_cast<bool>(a);
    bool automatic = a;
    bool assigned = false;
    assigned = a;
    bool branch = false;
    if (a) { branch = true; }
    bool logical = a && (i < 1000u);
    bool skipped = (i > 1000u) && record(count, a);
    bool2 flags = bool2(pair_value(count, a, b));
    bool3 components = bool3(a, b, a);
    bool side = bool(record(count, a));
    uint j = 4u + 19u * i;
    results[j] = uint(direct);
    results[j+1u] = uint(c_style);
    results[j+2u] = uint(forced);
    results[j+3u] = uint(automatic);
    results[j+4u] = uint(assigned);
    results[j+5u] = uint(receive(a));
    results[j+6u] = uint(answer(a));
    results[j+7u] = a ? 1u : 0u;
    results[j+8u] = uint(!a);
    results[j+9u] = uint(logical);
    results[j+10u] = uint(branch);
    results[j+11u] = uint(flags.x);
    results[j+12u] = uint(components.x);
    results[j+13u] = uint(flags.y);
    results[j+14u] = uint(components.y);
    results[j+15u] = uint(side);
    results[j+16u] = count + uint(skipped);
    results[j+17u] = as_type<uint>(a);
    results[j+18u] = as_type<uint>(b);
}
"""


def _translate(tmp_path, profile, source=SOURCE, target="crossgl", **options):
    path = tmp_path / "conversion.metal"
    path.write_text(source, encoding="utf-8")
    return translate(
        str(path),
        backend=target,
        format_output=False,
        source_options={"binary32_boolean_conversion_profile": profile, **options},
    )


@pytest.mark.parametrize(
    "profile",
    [True, "", "flush-subnormals", [], {}, {"cast": None}, {"unknown": PRESERVE}],
)
def test_invalid_policy_is_structured(profile):
    with pytest.raises(
        MetalBooleanConversionProfileError, match="binary32_boolean_conversion_profile"
    ) as error:
        MetalToCrossGLConverter(binary32_boolean_conversion_profile=profile)
    assert (
        error.value.project_diagnostic_code
        == "project.translate.metal-boolean-conversion-profile-unsupported"
    )


def test_each_spelling_is_independent(tmp_path):
    source = """
bool direct(float a) { return bool(a); }
bool casted(float a) { return (bool)a; }
bool forced(float a) { return static_cast<bool>(a); }
bool compared(float a) { return a != 0.0f; }
bool automatic(float a) { return a; }
"""
    original = _translate(tmp_path, None, source)
    assert _translate(tmp_path, {"logical": FLUSH}, source) == original
    assert original.count("return bool(a);") == 3
    selected = _translate(tmp_path, {"constructor": FLUSH, "cast": PRESERVE}, source)
    assert "return bool(asuint(a) & 0x7f800000u);" in selected
    assert "return bool(asuint(a) & 0x7fffffffu);" in selected
    assert selected.count("return bool(a);") == 1
    assert "return a;" in selected
    assert "return a != 0.0f;" in selected
    assert _translate(
        tmp_path, None, ORIGINAL, binary32_comparison_profile=FLUSH
    ) == _translate(tmp_path, None, ORIGINAL)


def test_source_operators_overloads_and_builtin_name_are_preserved(tmp_path):
    source = """
struct Value { float x; operator bool() const { return false; } };
bool custom(Value a) { return bool(a); }
bool choose(bool a) { return a; }
bool choose(float a) { return false; }
bool pick(float x) { return choose(x); }
uint asuint(float a) { return 9u; }
uint check(float x) { return uint(bool(x)) + ::asuint(x); }
"""
    result = _translate(tmp_path, _policies(), source)
    assert "return Value__operator_bool(a);" in result
    assert "return choose(x);" in result
    assert "uint(bool(asuint(x) & 0x7fffffffu)) + asuint__metal_overload_1(x)" in result


def test_distinct_vector_forms_and_loop_conditions(tmp_path):
    source = """
bool2 casted(float2 a) { return (bool2)a; }
bool3 forced(float3 a) { return static_cast<bool3>(a); }
bool4 constructed(float4 a) { return bool4(a); }
bool test(float a) { while (a) {return true;} return false; }
"""
    result = _translate(
        tmp_path,
        {"vector_cast": FLUSH, "vector_static_cast": PRESERVE, "condition": PRESERVE},
        source,
    )
    assert "return bvec2(asuint(a) & uvec2(0x7f800000u));" in result
    assert "return bvec3(asuint(a) & uvec3(0x7fffffffu));" in result
    assert "return bvec4(a);" in result
    assert "while (bool(asuint(a) & 0x7fffffffu))" in result


def test_only_resolved_float_values_use_masks(tmp_path):
    source = """
using Truth = bool;
using Real = float;
bool integer(uint a) { return bool(a); }
bool narrow(half a) { return bool(a); }
bool wider(double a) { return bool(a); }
bool exact(bool a) { return bool(a); }
Truth converted(Real a) { return Truth(a); }
bool4 vector_conversion(float4 a) { return bool4(a); }
"""
    result = _translate(
        tmp_path, {"constructor": PRESERVE, "vector_constructor": FLUSH}, source
    )
    assert result.count("asuint(") == 2
    assert "bool(asuint(a) & 0x7fffffffu)" in result
    assert "asuint(a) & uvec4(0x7f800000u)" in result


@pytest.mark.parametrize(
    "source,reason",
    [
        ("bool f() { return bool(unknown()); }", "resolved"),
        ("bool value = bool(1.0f);", "function"),
        ("bool f(float2 a) { return bool(a); }", "compatible"),
    ],
)
def test_unsupported_context_is_diagnosed(tmp_path, source, reason):
    with pytest.raises(MetalBooleanConversionProfileError, match=reason):
        _translate(tmp_path, {"constructor": FLUSH}, source)


@pytest.mark.parametrize(
    "source",
    [
        "bool f(float a) { return bool(a, a++); }",
        "bool3 f(float2 a) { return bool3(a); }",
        "bool2 f(float2 a, float b) { return bool2(a, b); }",
    ],
)
def test_incompatible_constructor_cannot_drop_operands(tmp_path, source):
    with pytest.raises(MetalBooleanConversionProfileError, match="compatible"):
        _translate(tmp_path, _policies(), source)


def test_project_keeps_and_validates_selected_forms(tmp_path):
    (tmp_path / "conversion.metal").write_text(ORIGINAL, encoding="utf-8")
    (tmp_path / "crosstl.toml").write_text(
        """[project]
targets = ["directx", "opengl"]
[project.source_options.metal]
binary32_boolean_conversion_profile = { constructor = "flush-subnormals" }
[project.source_options.metal.target_options.opengl.source_patterns."conversion.metal"]
binary32_boolean_conversion_profile = { constructor = "preserve-subnormals" }
""",
        encoding="utf-8",
    )
    report = translate_project(
        load_project_config(tmp_path),
        validate=False,
        run_toolchains=False,
        format_output=False,
    )
    path = tmp_path / "report.json"
    report.write_json(path)
    assert validate_project_report(path)["success"]
    manifest = build_runtime_artifact_manifest(path)
    assert manifest["success"], manifest
    key = "binary32BooleanConversionProfile"
    assert {a["target"]: a["provenance"][key] for a in manifest["artifacts"]} == {
        "directx": {"constructor": FLUSH},
        "opengl": {"constructor": PRESERVE},
    }
    data = report.to_json()
    for replacement in ({"cast": PRESERVE}, {"constructor": "wrong"}):
        data["artifacts"][0]["provenance"][key] = replacement
        path.write_text(json.dumps(data), encoding="utf-8")
        assert not validate_project_report(path)["success"]


def _policies(reverse=False):
    return {
        form: PRESERVE if (i % 2 == 0) != reverse else FLUSH
        for i, form in enumerate(FORMS)
    }


@pytest.mark.parametrize("target", ("metal", "directx", "opengl"))
def test_profiled_artifact_compiles_from_saved_crossgl(tmp_path, target):
    path = tmp_path / "saved.cgl"
    path.write_text(_translate(tmp_path, _policies()), encoding="utf-8")
    generated = translate(str(path), backend=target, format_output=False)
    _compile(generated, target, tmp_path, metal_compile_flags=FLAGS)


def _expected(pairs, profile):
    words = [GUARD] * 4
    for a, b in pairs:

        def truth(form, word):
            return int(
                (word & 0x7FFFFFFF) >= (1 if profile[form] == PRESERVE else 0x800000)
            )

        words.extend(truth(form, a) ^ int(form == "negation") for form in FORMS)
        words.extend(
            [
                truth("vector_constructor", b),
                truth("vector_components", b),
                truth("constructor", a),
                2,
                a,
                b,
            ]
        )
    return words + [GUARD] * 4


@pytest.fixture
def native_target(monkeypatch):
    monkeypatch.setattr(
        native, "_compile", partial(_compile, metal_compile_flags=FLAGS)
    )
    return {"darwin": "metal", "linux": "opengl", "win32": "directx"}[sys.platform]


def _execute(path, target, shader, pairs, count):
    path.mkdir(exist_ok=True)
    actual, evidence = native._dispatch(
        path,
        target,
        shader,
        pairs,
        count,
        entry="convert_bool" if target == "metal" else None,
        initial_output=[GUARD] * count,
    )
    (path / "evidence.json").write_text(
        json.dumps(evidence, indent=2), encoding="utf-8"
    )
    return actual


def test_constructor_executes_on_issue_words(tmp_path, native_target):
    if os.environ.get(REQUIRE_ENV) != "1":
        pytest.skip(f"set {REQUIRE_ENV}=1 for native conversion profiles")
    pairs = [(word, 0) for word in WORDS]
    expected = [GUARD] * 4
    for index, word in enumerate(WORDS):
        expected.extend((int(index >= 6), word))
    expected.extend([GUARD] * 4)
    if native_target == "metal":
        assert (
            _execute(tmp_path / "original", "metal", ORIGINAL, pairs, len(expected))
            == expected
        )
    generated = _translate(tmp_path, {"constructor": FLUSH}, ORIGINAL, native_target)
    assert (
        _execute(tmp_path, native_target, generated, pairs, len(expected)) == expected
    )


@pytest.mark.parametrize("mode", ["alternating", "reversed", "original"])
def test_spelling_profiles_execute(tmp_path, native_target, mode):
    if os.environ.get(REQUIRE_ENV) != "1":
        pytest.skip(f"set {REQUIRE_ENV}=1 for native conversion profiles")
    edges = (
        *WORDS,
        0xFF800000,
        0x7F800001,
        0xFFC00001,
        0x7F7FFFFF,
        0x800001,
        0x80800001,
    )
    pairs = [(a, b) for a in edges for b in edges]
    if mode == "original":
        if native_target != "metal":
            pytest.skip("the original source requires Metal")
        actual = _execute(
            tmp_path / "original", "metal", SOURCE, pairs, len(pairs) * 19 + 8
        )
        # Calibrate each form on +min_subnormal, then check both signs, both
        # boundaries and every other lane against that choice.
        base = 4 + 19 * pairs.index((1, 0))
        profile = {
            form: PRESERVE if actual[base + i] ^ int(form == "negation") else FLUSH
            for i, form in enumerate(FORMS)
        }
        assert actual == _expected(pairs, profile)
    else:
        profile = _policies(mode == "reversed")
    (tmp_path / "policies.json").write_text(
        json.dumps(profile, indent=2), encoding="utf-8"
    )
    expected = _expected(pairs, profile)
    generated = _translate(tmp_path, profile, target=native_target)
    assert (
        _execute(tmp_path, native_target, generated, pairs, len(expected)) == expected
    )
