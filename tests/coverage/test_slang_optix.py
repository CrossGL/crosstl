"""OptiX traversal stays optional, is checked through nvcc, and keeps whole handles and transforms."""

from dataclasses import replace
from pathlib import Path

import pytest

from tools.coverage import optix, probes, runner, validators
from tools.coverage.features import slang

# The multilevel traversal signatures in Slang's hlsl.meta.slang.
_DECLARATIONS = (
    "uint64_t GetInstanceTraversable(uint64_t ias, uint instIdx)",
    "uint64_t GetTraversableChild(uint64_t handle)",
    "uint GetTraversableInstanceId(uint64_t handle)",
    "float3x4 GetTraversableObjectToWorld(uint64_t handle)",
    "float3x4 GetTraversableWorldToObject(uint64_t handle)",
    "TRAVERSABLE_TRANSFORM_TYPE GetTraversableTransformType(uint64_t handle)",
    "uint64_t GetTransformListHandle(uint index)",
    "uint GetTransformListSize()",
)


def _feature(declaration):
    stages = (
        "raytracing_anyhit_closesthit_intersection"
        if "GetTransformList" in declaration
        else "raytracing_stages"
    )
    source = (
        f"//@public:\n[require(optix_multilevel_traversal, {stages})]\n{declaration};"
    )
    (feature,) = slang.parse("", source)
    return feature


@pytest.mark.parametrize("declaration", _DECLARATIONS)
def test_closest_hit_probes_round_trip_without_truncating_results(declaration):
    feature = _feature(declaration)
    assert (feature.target, feature.stage) == ("optix", "closest-hit")
    native = probes.build(feature, "slang").source
    crossgl = probes.build(feature, "crossgl").source
    imported = runner.translate(native, ".slang", "cgl", "slang")
    for source in (crossgl, imported):
        translated = runner.translate(source, ".cgl", "slang", "cgl")
        assert translated.count(feature.name + "(") == 1
        assert '[shader("closesthit")]' in translated
        if "uint64_t" in declaration.partition("(")[2]:
            assert "RWStructuredBuffer<uint64_t> handles" in translated
        if declaration.startswith("uint64_t"):
            assert "RWStructuredBuffer<uint64_t> outp" in translated
        if declaration.startswith("float3x4"):
            assert "float3x4 transform =" in translated
            for row in range(3):
                assert f"outp[{row}] =" in translated
        if declaration.startswith("TRAVERSABLE"):
            assert "TRAVERSABLE_TRANSFORM_TYPE kind =" in translated
            assert "outp[0] = uint(kind);" in translated


@pytest.mark.parametrize(
    "declaration",
    [
        "uint64_t UnknownTraversal(uint64_t handle)",
        "uint64_t GetTraversableChild(uint handle)",
        "uint GetTraversableChild(uint64_t handle)",
    ],
)
def test_unknown_optix_signatures_stay_unprobed(declaration):
    feature = _feature(declaration)
    assert feature.signature is None
    assert feature.note == slang.OPTIX_NOTE
    with pytest.raises(probes.ProbeError):
        probes.build(replace(feature, target="optix"), "slang")


@pytest.mark.parametrize("run", [runner.run_input, runner.run_output])
def test_traversal_without_optix_is_untested(monkeypatch, run):
    monkeypatch.delenv(optix.INCLUDE, raising=False)
    result = run(_feature(_DECLARATIONS[1]), "slang")
    assert result.outcome == "untested"
    assert result.detail.startswith("needs the OptiX SDK headers")
    assert optix.INCLUDE in result.detail


def test_checker_uses_the_configured_optix_headers(tmp_path, monkeypatch):
    monkeypatch.setenv(optix.INCLUDE, str(tmp_path))
    monkeypatch.setattr(validators, "command", lambda tool: [tool])
    assert not validators.available("slang", "optix")
    for name in ("optix.h", "optix_device.h"):
        (tmp_path / name).touch()
    assert validators.available("slang", "optix")
    version = optix.fingerprint()
    (tmp_path / "optix_device.h").write_text("// updated")
    assert optix.fingerprint() != version

    calls = []

    def compile_probe(args, cwd, *rest, **kwargs):
        calls.append(args)
        if args[0] == "nvcc":
            Path(cwd, "probe.ptx").write_text(_PTX)
        return validators.Verdict(True)

    monkeypatch.setattr(validators, "run", compile_probe)
    probe = probes.build(_feature(_DECLARATIONS[1]), "slang")
    verdict = validators.validate("slang", probe.source, "closest-hit", "main", "optix")
    assert verdict.accepted, verdict.log
    slangc, nvcc = calls
    assert slangc[0] == "slangc" and slangc[slangc.index("-target") + 1] == "cuda"
    assert nvcc[0] == "nvcc"
    assert {"-ptx", "-DSLANG_CUDA_ENABLE_OPTIX", f"-I{tmp_path}", "probe.cu"} <= set(
        nvcc
    )


_PTX = """.visible .entry __closesthit__main_0()
{
    ld.global.u64 %rd2, [%rd4];
    call (%rd1), _optix_get_instance_child_from_handle, (%rd2);
    st.global.u64 [%rd6], %rd1;
}
"""


@pytest.mark.parametrize(
    "old,new",
    [
        ("__closesthit__", "__anyhit__"),
        ("instance_child", "instance_id"),
        ("ld.global.u64", "ld.global.u32"),
        ("call (", "// call ("),
        ("st.global.u64", "st.global.u32"),
    ],
)
def test_successful_compilation_still_requires_the_entry_query_and_full_store(old, new):
    source = probes.build(_feature(_DECLARATIONS[1]), "slang").source
    assert not optix.ptx_error(source, _PTX)
    assert optix.ptx_error(source, _PTX.replace(old, new))


@pytest.mark.skipif(
    not validators.available("slang", "optix"),
    reason="needs Slang, nvcc and OptiX SDK headers",
)
@pytest.mark.parametrize("run", [runner.run_input, runner.run_output])
@pytest.mark.parametrize("declaration", _DECLARATIONS)
def test_optix_queries_compile_on_the_configured_sdk(declaration, run):
    result = run(_feature(declaration), "slang")
    assert result.outcome == "supported", result.detail


@pytest.mark.parametrize("run", [runner.run_input, runner.run_output])
def test_a_different_query_cannot_validate_a_translation(monkeypatch, run):
    monkeypatch.setattr(validators, "available", lambda *args: True)
    monkeypatch.setattr(runner, "_validated", lambda *args: validators.Verdict(True))
    monkeypatch.setattr(runner, "translate", lambda *args: "GetTransformListHandle(0u)")
    result = run(_feature(_DECLARATIONS[1]), "slang")
    assert result.outcome == "wrong"
    assert "GetTraversableChild" in result.detail
