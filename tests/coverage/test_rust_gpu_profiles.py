"""An optimized Rust profile validates and executes both sides of the comparison the same way."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tools.coverage import executed, execution, lowering, report, rustgpu, validators
from tools.coverage.model import Feature, Result, Signature, Type

from .execution_cases import fake_harness


def _capture(monkeypatch, rejected=""):
    calls = []

    def run(arguments, scratch):
        calls.append(arguments)
        if arguments[0] == rejected:
            return validators.Verdict(False, f"{rejected} failed")
        if arguments[0] == "rustc":
            Path(scratch, "probe.spv").write_bytes(b"original")
        if arguments[0] == "spirv-val":
            assert Path(scratch, arguments[-1]).read_bytes() == b"original"
        return validators.Verdict(True)

    monkeypatch.setattr(rustgpu, "command", lambda target: ("rustc", target))
    monkeypatch.setattr(validators, "command", lambda tool: (tool,))
    monkeypatch.setattr(validators, "run", run)
    return calls


@pytest.mark.parametrize(
    "stage, profile",
    [
        ("compute", rustgpu.OPTIMIZED),
        ("fragment", rustgpu.OPTIMIZED),
        ("compute", rustgpu.SLICE_COPY),
    ],
)
@pytest.mark.parametrize("rejected", ("", "rustc", "spirv-val"))
def test_optimized_profile_validates_the_emitted_binary_before_disassembly(
    monkeypatch, rejected, stage, profile
):
    calls = _capture(monkeypatch, rejected)

    def disassemble(args, **kwargs):
        assert not rejected and args[0] == "spirv-dis"
        return SimpleNamespace(returncode=0, stdout="assembly")

    monkeypatch.setattr(lowering.subprocess, "run", disassemble)
    extra = []
    if profile == rustgpu.SLICE_COPY:
        monkeypatch.setattr(
            rustgpu, "command", lambda target: ("rustc", target, "-Zinline-mir=off")
        )
        extra = [
            "-Zmir-opt-level=3",
            "-Zinline-mir=yes",
            "-Zinline-mir-threshold=400",
            "-Zinline-mir-hint-threshold=400",
        ]
    assert validators.toolchain("rust", profile) == ("rust-gpu", "spirv-val")
    verdict = validators.validate("rust", "", stage, target=profile)
    asm, log = lowering.lower("rust", "", stage=stage, rust_profile=profile)
    assert verdict.accepted == (not rejected)
    assert asm == ("" if rejected else "assembly")
    assert log == verdict.log == (f"{rejected} failed" if rejected else "")
    steps = [
        [
            "rustc",
            rustgpu.TARGET,
            "-Copt-level=1",
            "-Clto=off",
            "-Ccodegen-units=1",
            *extra,
            "probe.rs",
            "--out-dir",
            ".",
        ]
    ]
    if rejected != "rustc":
        steps.append(["spirv-val", "--target-env", "vulkan1.1", "probe.spv"])
    assert calls == steps * 2


def test_unrelated_stages_keep_their_original_compiler_flags(monkeypatch):
    calls = _capture(monkeypatch)
    assert validators.validate("rust", "", "tessellation-control").accepted
    assert not validators.validate(
        "rust", "", "vertex", target=rustgpu.OPTIMIZED
    ).accepted
    assert not validators.validate(
        "rust", "", "fragment", target=rustgpu.SLICE_COPY
    ).accepted
    assert not validators.validate("rust", "", target="unknown").accepted
    assert calls == [["rustc", rustgpu.TARGET, "probe.rs", "--out-dir", "."]]


@pytest.mark.parametrize(
    "method, profile, changed",
    [
        ("Quat::to_euler", rustgpu.OPTIMIZED, None),
        *(
            ("Vec3::write_to_slice", rustgpu.SLICE_COPY, word)
            for word in (None, 0, 2, 3)
        ),
    ],
)
def test_optimized_runtime_and_report_keep_the_profile(
    monkeypatch, method, profile, changed
):
    # Check each end of the copied slice and the first untouched word.
    native = np.full(execution.THREADS * execution.WORDS, 0xDEADBEEF, np.uint32)
    native[:3] = np.array([1.5, -2.0, 4.25], np.float32).view(np.uint32)
    translated = native.copy()
    if changed is not None:
        translated[changed] = 0
    fake_harness(
        monkeypatch, "preserved", translated, "vulkan-lavapipe", native_word=native
    )
    monkeypatch.setattr(lowering, "can_lower", lambda language: True)
    seen = []

    def assembly(language, text, **kwargs):
        seen.append((language, kwargs.get("rust_profile")))
        return "; compiled shader"

    monkeypatch.setattr(execution, "as_spirv", assembly)
    feature = Feature(
        "rust",
        "function",
        method,
        Signature(Type("float"), ()),
        target=profile,
    )
    result = Result(feature, "output", "supported", sources=("fin[i]", "fin[i]"))
    [tested], _ = execution.run([result])
    assert tested.runtime == "vulkan-lavapipe"
    assert tested.outcome == ("supported" if changed is None else "wrong")
    if changed is not None:
        assert f"word {changed}," in tested.detail
    assert seen == [("rust", profile)] * 2
    assert report._verdict(tested)["rust_profile"] == profile


def test_a_pair_cannot_reuse_a_verdict_for_a_different_profile(monkeypatch, tmp_path):
    monkeypatch.setattr(executed, "code_digest", lambda: "fixed")
    monkeypatch.setattr(executed, "_compilers", lambda language: "fixed")
    cache = executed.Kept(tmp_path, "vulkan-lavapipe", "device")
    source = Feature("glsl", "function", "abs", Signature(Type("float"), ()))
    pair = Result(
        source, "pair", "supported", into="rust", sources=("native", "translated")
    )
    languages = ("glsl", "rust")
    cache.store(pair, languages, replace(pair, runtime="vulkan-lavapipe"))
    assert cache.lookup(pair, languages).runtime == "vulkan-lavapipe"
    optimized = replace(pair, partner_target=rustgpu.OPTIMIZED)
    assert cache.lookup(optimized, languages) is None


@pytest.mark.parametrize("rejected", ["", "rustc", "spirv-val"])
@pytest.mark.parametrize(
    "stage, profile, flags",
    [
        ("vertex", rustgpu.VERTEX_CORE, []),
        ("vertex", rustgpu.VERTEX_INDEX, ["-Ctarget-feature=+DrawParameters"]),
        ("vertex", rustgpu.VERTEX_CLIP, ["-Ctarget-feature=+ClipDistance"]),
        ("vertex", rustgpu.VERTEX_CULL, ["-Ctarget-feature=+CullDistance"]),
        ("fragment", rustgpu.FRAGMENT_CORE, []),
        ("fragment", rustgpu.FRAGMENT_QUERY, ["-Ctarget-feature=+ImageQuery"]),
        ("fragment", rustgpu.FRAGMENT_PRIMITIVE, ["-Ctarget-feature=+Geometry"]),
        ("fragment", rustgpu.FRAGMENT_SAMPLE, ["-Ctarget-feature=+SampleRateShading"]),
        ("fragment", rustgpu.FRAGMENT_VIEWPORT, ["-Ctarget-feature=+MultiViewport"]),
        ("fragment", rustgpu.FRAGMENT_MULTIVIEW, ["-Ctarget-feature=+MultiView"]),
        (
            "fragment",
            rustgpu.FRAGMENT_STENCIL,
            ["-Ctarget-feature=+StencilExportEXT,+ext:SPV_EXT_shader_stencil_export"],
        ),
    ],
)
def test_draw_profile_limits_target_features_before_compiling_both_sides(
    monkeypatch, rejected, stage, profile, flags
):
    calls = _capture(monkeypatch, rejected)
    monkeypatch.setattr(
        rustgpu,
        "command",
        lambda target: (
            "rustc",
            target,
            "-Ctarget-feature=+Geometry,+ext:SPV_KHR_ray_tracing",
            "-Zinline-mir=off",
        ),
    )
    monkeypatch.setattr(
        lowering.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="module"),
    )
    assert validators.toolchain("rust", profile) == ("rust-gpu", "spirv-val")
    verdict = validators.validate("rust", "", stage, target=profile)
    assembly, log = lowering.lower("rust", "", stage=stage, rust_profile=profile)
    assert verdict.accepted == (not rejected)
    assert assembly == ("" if rejected else "module")
    assert log == verdict.log == (f"{rejected} failed" if rejected else "")
    expected = [
        [
            "rustc",
            rustgpu.TARGET,
            "-Zinline-mir=off",
            *flags,
            "probe.rs",
            "--out-dir",
            ".",
        ]
    ]
    if rejected != "rustc":
        expected.append(["spirv-val", "--target-env", "vulkan1.1", "probe.spv"])
    assert calls == expected * 2
    other = "fragment" if stage == "vertex" else "vertex"
    assert not validators.validate("rust", "", other, target=profile).accepted
    assert not validators.validate("rust", "", "compute", target=profile).accepted
    assert calls == expected * 2
