"""Prove direct and paired hull-stage interfaces before offscreen Vulkan comparisons."""

import os
import re
from dataclasses import replace

import pytest

from tests.conformance import runtimes, vulkan_patches
from tests.conformance.interface import InterfaceChanged
from tools.coverage import (
    execution,
    lowering,
    pairs,
    probes,
    runner,
    validators,
    vulkan_control,
    vulkan_draws,
)
from tools.coverage.model import PAIR, Result
from tools.coverage.vulkan_vertices import IndirectOutput

from .construct_grammar import construct_feature

CONTROL = "tessellation-control"
EXTRA = vulkan_control.EXTRA
CASES = (("hlsl", CONTROL), ("hlsl", EXTRA), ("slang", CONTROL), ("slang", EXTRA))


@pytest.mark.parametrize(("language", "name"), CASES)
def test_hulls_require_the_native_profile_and_semantics(language, name):
    feature = construct_feature(language, name)
    row = Result(feature, "input", "supported", sources=("native", "translation"))
    assert execution.executable(row)
    assert execution.executable(replace(row, direction="output"))
    assert feature.target == ("hlsl" if language == "slang" and name == EXTRA else "")
    for wrong in (
        replace(feature, target="" if feature.target else "hlsl"),
        replace(feature, target="cuda"),
        replace(feature, stage="tessellation-evaluation"),
        replace(feature, name=vulkan_control.VERTICES),
        replace(feature, category="function"),
    ):
        assert not vulkan_draws.supports(wrong)
    for other in ("hlsl", "slang", "glsl", "spirv", "wgsl", "rust", "gles"):
        target = "hlsl" if other == "slang" and name == EXTRA else ""
        pair = replace(row, direction=PAIR, into=other, partner_target=target)
        compatible = {language, other} == {"hlsl", "slang"}
        reverse = replace(
            pair,
            feature=replace(feature, language=other, target=target),
            into=language,
            partner_target=feature.target,
        )
        for case in (pair, reverse):
            assert vulkan_draws.accepts(case) is compatible
            assert not vulkan_draws.accepts(
                replace(case, partner_target="" if case.partner_target else "hlsl")
            )
            assert not vulkan_draws.accepts(replace(case, reference="hlsl"))
            assert not vulkan_draws.accepts(
                replace(
                    case, feature=replace(case.feature, stage="tessellation-evaluation")
                )
            )
            assert not vulkan_draws.accepts(
                replace(
                    case,
                    feature=replace(
                        case.feature, target="" if case.feature.target else "hlsl"
                    ),
                )
            )
    native = probes.build(feature, language).source
    assert vulkan_control.semantics(native, name)
    assert not vulkan_control.semantics(native.replace("POSITION", "TEXCOORD"), name)
    if name == EXTRA:
        assert not vulkan_control.semantics(native.replace("EXTRA", "EXTRA1"), name)


def test_hlsl_patch_observer_follows_the_compiled_order():
    assert not vulkan_draws.supports(
        replace(construct_feature("slang", EXTRA), target="")
    )
    with pytest.raises(ValueError):
        vulkan_patches.evaluation(patch_output=False, patch_first=True)
    source = vulkan_patches.evaluation(
        patch_output=True, clockwise=True, patch_first=True
    )
    assert "layout(location = 0) patch in vec4 extra;" in source
    assert "layout(location = 1) in vec4 position[];" in source
    assert "equal_spacing, cw" in source
    other = vulkan_patches.evaluation(patch_output=True, clockwise=True)
    assert "layout(location = 1) patch in vec4 extra;" in other
    assert "layout(location = 0) in vec4 position[];" in other


@pytest.mark.parametrize(("language", "name"), CASES)
def test_hull_helpers_cannot_change_ownership_or_access_uninitialized_arguments(
    tmp_path, language, name
):
    compiler = "hlsl" if name == EXTRA else language
    if (
        not lowering.can_lower(language)
        or not lowering.can_lower(compiler)
        or not validators.available("spirv")
        or not validators.command("spirv-dis")
    ):
        pytest.skip("requires a hull compiler and SPIR-V tools")
    feature = construct_feature(language, name)
    source = probes.build(feature, language).source
    module, problem = vulkan_draws._module(
        tmp_path / "hull", language, source, name, 0, feature.target, origin=language
    )
    assert module, problem
    text = (tmp_path / "hull" / "checked.spvasm").read_text()
    assert vulkan_control.entry(text, name, compiler) == "main"
    barrier = re.search(r"^ *OpControlBarrier .*\n", text, re.M)[0]
    owner = re.search(r"OpIEqual %\w+ (%\w+) %\w+", text)
    every = owner[0].rsplit(" ", 1)[0] + " " + owner[1]
    arg = re.search(r"OpFunctionCall %\w+ %\w+ (%\w+)", text)[1]
    store = re.search(rf"^ *OpStore {arg} %\w+$", text, re.M)[0]
    for broken in (
        text.replace(barrier, ""),
        text.replace(owner[0], every),
        text.replace(store, ""),
        text.replace(store, store + "\n" + store),
    ):
        with pytest.raises(IndirectOutput):
            vulkan_control.entry(broken, name, compiler)
    if compiler == "hlsl":
        # DXC passes the ID by pointer. A use without the caller's store
        # is unsafe, even though a helper with no ID use can omit the store.
        id_arg = re.search(r"OpFunctionCall %\w+ %\w+ %\w+ (%\w+)", text)[1]
        id_store = re.search(rf"^ *OpStore {id_arg} %\w+$", text, re.M)[0]
        with pytest.raises(IndirectOutput):
            vulkan_control.entry(text.replace(id_store, ""), name, compiler)
    with pytest.raises(InterfaceChanged):
        vulkan_control.entry(
            text.replace("VertexOrderCw", "VertexOrderCcw"), name, compiler
        )


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize(("language", "name"), CASES)
def test_compare_native_and_translated_hull_helpers(language, name):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not all(
        lowering.can_lower(l)
        for l in ("glsl", language, "hlsl" if name == EXTRA else language)
    ) or not validators.available("spirv"):
        pytest.skip("requires a hull compiler, GLSL and SPIR-V tools")
    feature = construct_feature(language, name)
    jobs = [(feature, side, language) for side in ("input", "output")]
    source_row, output_row = runner.run(jobs, workers=1)
    assert source_row.sources and output_row.sources
    native, target = output_row.sources
    assert source_row.sources[0] == native
    before, after = (
        ("edges[2] = 1.0;", "edges[2] = 0.5;")
        if name == CONTROL
        else ("patch[0].position", "patch[1].position")
    )
    damaged = target.replace(before, after)
    incorrect = native.replace(before, after)
    aliased = target.replace("patch[id].position", "patch[0].position")
    assert len({target, damaged, aliased}) == 3 and native != incorrect
    controls = [
        replace(output_row, sources=sources)
        for sources in ((native, damaged), (incorrect, damaged), (native, aliased))
    ]
    results, devices = execution.run(
        [source_row, output_row, *controls], runtime.id, workers=1
    )
    assert devices == [runtime.id]
    good, output, changed, both, other_point = results
    assert vulkan_draws.tools([good, output]) == {
        "glslangValidator",
        "spirv-as",
        "spirv-dis",
        "spirv-val",
        *validators.toolchain(language, feature.target),
    }
    for result in (good, output):
        assert result.runtime == runtime.id and result.outcome == "supported"
    for result in (changed, other_point):
        assert (
            result.outcome == "wrong"
            and execution.failure(result.detail) == execution.DIVERGED
        )
    if name == EXTRA and language == "slang":
        assert "slangc (HLSL) then dxc" in changed.detail
    assert not both.runtime and "native probe diverged" in both.unrun


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize(("source", "target"), (("hlsl", "slang"), ("slang", "hlsl")))
@pytest.mark.parametrize("name", (CONTROL, EXTRA))
def test_hull_pairs_observe_patch_and_control_points(source, target, name, monkeypatch):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not all(
        lowering.can_lower(lang) for lang in (source, target, "glsl")
    ) or not validators.available("spirv"):
        pytest.skip("requires both hull compilers, GLSL and SPIR-V tools")
    feature = construct_feature(source, name)
    pair = pairs.run_pair(feature, source, target, construct_feature(target, name))
    assert pair.outcome == "supported" and pair.sources and not pair.reference
    native, translated = pair.sources
    assert native == probes.build(feature, source).source
    if name == EXTRA:
        assert pair.feature.target == ("hlsl" if source == "slang" else "")
        assert pair.partner_target == ("hlsl" if target == "slang" else "")
    bad_index = translated.replace("patch[id].position", "patch[0].position")
    level = "edges[2] = 1.0;"
    bad_level = "edges[2] = 0.5;"
    dropped = translated.replace(level, bad_level)
    wrong = native.replace(level, bad_level)
    assert len({translated, bad_index, dropped}) == 3 and wrong != native
    wrong_semantic, changes = re.subn(
        r":\s*POSITION;", ": TEXCOORD;", translated, flags=re.I
    )
    assert changes == 1
    wide = (
        native.replace("<ControlPoint, 3>", "<ControlPoint, 4>"),
        translated.replace("<ControlPoint, 3>", "<ControlPoint, 4>"),
    )
    assert wide[0] != native and wide[1] != translated
    controls = (
        (native, bad_index),
        (native, dropped),
        (wrong, dropped),
        (native, wrong_semantic),
        wide,
    )
    if name == EXTRA:
        patch = translated.replace("patch[0].position", "patch[1].position")
        assert patch != translated
        controls += ((native, patch),)
    results, devices = execution.run(
        [pair, *(replace(pair, sources=d) for d in controls)], runtime.id, workers=1
    )
    assert devices == [runtime.id]
    good, index, levels, both, rebound, unsupported, *extra = results
    assert good.outcome == "supported" and good.runtime == runtime.id
    assert vulkan_draws.tools([good]) == {
        "dxc",
        "slangc",
        "glslangValidator",
        "spirv-as",
        "spirv-dis",
        "spirv-val",
    }
    assert len(extra) == int(name == EXTRA)
    for bad in (index, levels, *extra):
        assert bad.outcome == "wrong" and bad.runtime == runtime.id
        assert execution.failure(bad.detail) == execution.DIVERGED
        if name == EXTRA:
            chain = "slangc (HLSL) then dxc"
            expected = (
                f"{chain} (native) and dxc (translation)"
                if source == "slang"
                else f"dxc (native) and {chain} (translation)"
            )
            assert expected in bad.detail
    assert not both.runtime and "native probe diverged" in both.unrun
    assert rebound.outcome == "wrong" and execution.REBOUND in rebound.detail
    assert (
        not unsupported.runtime and "control point or patch layout" in unsupported.unrun
    )
    if name == EXTRA:
        # A previous successful syntax check cannot replace either device compiler.
        compiler = validators.command
        monkeypatch.setattr(
            validators,
            "command",
            lambda tool: () if tool == "slangc" else compiler(tool),
        )
        (missing,), _ = execution.run([pair], runtime.id, workers=1)
        assert not missing.runtime and "slangc is not installed" in missing.unrun


def test_slang_patch_hulls_require_both_semantics_and_the_validated_intermediate(
    monkeypatch, tmp_path
):
    feature = construct_feature("slang", EXTRA)
    source = probes.build(feature, "slang").source
    renamed = source.replace("EXTRA", "TEXCOORD") + " // float4 extra : EXTRA;"
    assert not vulkan_control.semantics(renamed, EXTRA)

    def problem(code=source, target="hlsl"):
        module, error = vulkan_draws._module(
            tmp_path / "unused", "slang", code, EXTRA, 0, target
        )
        assert not module
        return error

    # The original semantic and profile are checked before invoking Slang.
    monkeypatch.setattr(
        validators,
        "checked_slang_hlsl",
        lambda *a, **kw: pytest.fail("unexpected validation"),
    )
    assert problem(target="")["outcome"] == "unavailable"
    assert problem(target="cuda")["outcome"] == "unavailable"
    assert problem(renamed)["outcome"] == "interface-changed"

    def compile_hull(code, *, stage):
        assert stage == "tessellation-control" and code == source
        return intermediate, reason

    monkeypatch.setattr(validators, "checked_slang_hlsl", compile_hull)
    intermediate, reason = renamed, ""
    assert problem()["outcome"] == "interface-changed"
    for reason in (
        "missing compiler or HLSL output",
        "validation failed",
        "validation timed out",
    ):
        intermediate = ""
        failure = problem()
        assert failure["outcome"] == "unavailable" and reason in failure["message"]
