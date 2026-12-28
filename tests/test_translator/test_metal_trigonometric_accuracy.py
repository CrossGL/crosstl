"""The option that computes Metal's fast and default binary32 sine and cosine with the portable helper."""

import json
import re
from copy import deepcopy

import pytest

from crosstl import translate
from crosstl.backend.Metal.MetalCrossGLCodeGen import (
    MetalPreciseMathLoweringError,
    MetalToCrossGLConverter,
)
from crosstl.translator.codegen.precise_evaluation import (
    PreciseEvaluationUnsupportedError,
)
from tests.test_translator.test_metal_builtin_ownership import _compile

OPTION = "binary32_trigonometric_accuracy_profile"
FIELD = "binary32TrigonometricAccuracyProfile"
TARGETS = ("directx", "opengl", "metal", "vulkan", "cuda", "hip", "slang", "wgsl")
SOURCE = """#include <metal_stdlib>
using namespace metal;
float2 twiddle(int k, int length) {
    float theta = -2.0f * float(k) * M_PI_F / float(length);
    return float2(metal::NAMESPACE::cos(theta), metal::NAMESPACE::sin(theta));
}
kernel void rotate(device const float4* angles [[buffer(0)]],
                   device float4* results [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
    float cosine;
    float sine = NAMESPACE::sincos(angles[i].x, cosine);
    results[i] = NAMESPACE::sin(angles[i]) + NAMESPACE::cos(float(i))
        + float4(twiddle(int(i), 2048), sine, cosine);
}
"""
NATIVE_CALL = re.compile(r"(?<![\w])(?:sin|cos|sincos|sinf|cosf)\s*\(|Op\w* Sin |Cos ")


def _translate(tmp_path, source, target="directx", profile="portable"):
    path = tmp_path / "trigonometry.metal"
    path.write_text(source, encoding="utf-8")
    options = {} if profile is None else {OPTION: profile}
    return translate(
        str(path), backend=target, format_output=False, source_options=options
    )


@pytest.mark.parametrize("target", TARGETS)
def test_fast_and_default_calls_use_the_precise_helpers(tmp_path, target):
    precise = _translate(tmp_path, SOURCE.replace("NAMESPACE", "precise"), target, None)
    fast = _translate(tmp_path, SOURCE.replace("NAMESPACE", "fast"), target)
    default = _translate(
        tmp_path,
        SOURCE.replace("metal::NAMESPACE", "metal").replace("NAMESPACE::", ""),
        target,
    )

    assert fast == default == precise
    assert not NATIVE_CALL.search(fast)


def test_a_target_without_precise_evaluation_is_refused(tmp_path):
    """Mojo refuses ``precise::sin`` too: it can't keep the helper's operations from being reordered."""
    with pytest.raises(PreciseEvaluationUnsupportedError):
        _translate(tmp_path, SOURCE.replace("NAMESPACE", "fast"), "mojo")


@pytest.mark.parametrize("target", ("directx", "opengl", "metal"))
def test_profiled_calls_compile(tmp_path, target):
    generated = _translate(tmp_path, SOURCE.replace("NAMESPACE", "fast"), target)

    _compile(generated, target, tmp_path)


def test_calls_keep_the_target_function_without_the_profile(tmp_path):
    generated = _translate(tmp_path, SOURCE.replace("NAMESPACE", "fast"), profile=None)

    assert NATIVE_CALL.search(generated)
    assert "metal_precise" not in generated


def test_half_calls_and_source_functions_are_kept(tmp_path):
    source = """
float sin(float value) { return value + 1.0f; }
float source_call(float value) { return ::sin(value); }
half half_call(half value) { return metal::cos(value); }
half2 fast_half_call(half2 value) { return metal::fast::sin(value); }
"""

    assert _translate(tmp_path, source) == _translate(tmp_path, source, profile=None)


def test_an_integer_argument_is_converted(tmp_path):
    source = "float value(int angle) { return fast::sin(angle); }"

    assert "metal_precise_sin_float(float(angle))" in _translate(tmp_path, source)


def test_a_type_named_by_decltype_is_resolved(tmp_path):
    """MLX's FFT computes a twiddle factor's angle in ``decltype(M_PI_F * T(0))``."""
    source = """
template <typename T>
metal::vec<T, 2> twiddle(int k) {
    using phase_type = decltype(M_PI_F * T(0));
    phase_type theta = phase_type(k);
    auto sine = metal::fast::sin(theta);
    return metal::vec<T, 2>(T(metal::fast::cos(theta)), T(sine));
}
kernel void rotate(device float2* results [[buffer(0)]],
                   uint i [[thread_position_in_grid]]) {
    results[i] = twiddle<float>(int(i)) + float2(twiddle<half>(int(i)));
}
"""
    native = _translate(tmp_path, source, profile=None)
    portable = _translate(tmp_path, source)

    assert native.count("float sine = sin(theta)") == 2
    assert portable.count("float sine = __crossgl_metal_precise_sin_float(theta)") == 2
    _compile(portable, "directx", tmp_path)


def test_the_argument_is_evaluated_once(tmp_path):
    source = """
float next(thread float& state) { state += 1.0f; return state; }
float call(thread float& state) { return metal::sin(next(state)); }
"""
    generated = _translate(tmp_path, source)

    assert len(re.findall(r"\bnext\w*\(state\)", generated)) == 1


def test_a_global_constant_is_refused(tmp_path):
    source = """
constant float HALF_SINE = metal::sin(0.5f);
float value() { return HALF_SINE; }
"""

    with pytest.raises(MetalPreciseMathLoweringError, match="program-scope"):
        _translate(tmp_path, source)


@pytest.mark.parametrize("profile", ("native", "precise", "", False, 1))
def test_unsupported_configuration_is_rejected(profile):
    with pytest.raises(ValueError, match=OPTION):
        MetalToCrossGLConverter(**{OPTION: profile})


def test_the_profile_is_recorded_and_validated(tmp_path):
    from crosstl.project import (
        build_runtime_artifact_manifest,
        build_runtime_package,
        load_project_config,
        translate_project,
        validate_project_report,
    )

    (tmp_path / "trigonometry.metal").write_text(SOURCE.replace("NAMESPACE", "fast"))
    (tmp_path / "crosstl.toml").write_text(f"""[project]
targets = ["metal", "directx", "opengl"]
[project.source_options.metal.target_options.directx.source_patterns."trigonometry.metal"]
{OPTION} = "portable"
""")
    report = translate_project(load_project_config(tmp_path), format_output=False)
    data = report.to_json()
    assert data["summary"]["translatedCount"] == 3, data["diagnostics"]
    expected = {"metal": None, "directx": "portable", "opengl": None}

    def recorded(artifacts):
        return {
            artifact["target"]: artifact["provenance"].get(FIELD)
            for artifact in artifacts
        }

    assert recorded(data["artifacts"]) == expected
    path = tmp_path / "report.json"
    report.write_json(path)
    assert validate_project_report(path)["success"]
    manifest = build_runtime_artifact_manifest(path)
    assert manifest["success"], manifest
    assert recorded(manifest["artifacts"]) == expected
    manifest_path = tmp_path / "artifacts.json"
    manifest_path.write_text(json.dumps(manifest))
    assert build_runtime_package(manifest_path, tmp_path / "package")["success"]
    for invalid in (None, "native", False):
        changed = deepcopy(data)
        artifact = next(
            item for item in changed["artifacts"] if item["target"] == "directx"
        )
        if invalid is None:
            artifact["provenance"].pop(FIELD)
        else:
            artifact["provenance"][FIELD] = invalid
        path.write_text(json.dumps(changed))
        validation = validate_project_report(path)
        assert not validation["success"]
        assert FIELD in json.dumps(validation["diagnostics"])
