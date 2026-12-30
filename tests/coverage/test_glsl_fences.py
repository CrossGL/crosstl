"""One-invocation GL memory fences leave the zero output unchanged even when omitted."""

from dataclasses import replace

import pytest

from tests.coverage.issue_cases import issues_after
from tools.coverage import glsl_fences, issues, report, runner, validators
from tools.coverage.model import VOID, Feature, Result, Signature
from tools.tracker import engine
from tools.tracker.model import Issue
from tools.tracker.sources import probes


def _result(name="memoryBarrierBuffer", language="glsl", direction="input"):
    feature = Feature(
        language,
        "function",
        name,
        Signature(VOID, ()),
        group=glsl_fences.GROUP,
        crossgl=name,
    )
    return Result(feature, direction, "supported", validator="glslangValidator")


def _tree(*operations):
    calls = "".join(f"0:8      {call} ( global void)\n" for call in operations)
    return f"""Shader version: 460
local_size = (1, 1, 1)
0:? Sequence
0:5  Function Definition: main( ( global void)
0:5    Function Parameters:
0:6    Sequence
0:6      Sequence
{calls}0:9      move second child to first child ( temp uint)
0:?   Linker Objects"""


def _measure(monkeypatch, result, native, translated):
    monkeypatch.setattr(
        glsl_fences, "compile_tree", lambda text: validators.Verdict(True, text)
    )
    return runner._with_sources(result, native, translated)


@pytest.mark.parametrize("name", sorted(glsl_fences.NAMES))
def test_missing_fence_is_wrong_only_with_an_independent_native_operation(
    name, monkeypatch
):
    result = _result(name)
    exact = _tree(name[0].upper() + name[1:])
    for target in (exact, _tree("MemoryBarrier")):
        passed = _measure(monkeypatch, result, exact, target)
        assert passed.sources == (exact, target)
        assert passed.outcome == "supported"
    missing = _measure(monkeypatch, result, exact, _tree())
    assert missing.outcome == "wrong" and not missing.sources
    assert (
        f"after the round trip: the translation loses the memory ordering of {name}"
        in missing.detail
    )
    invalid = _measure(monkeypatch, result, _tree(), _tree())
    assert invalid.outcome == "untested" and "native probe" in invalid.detail


@pytest.mark.parametrize(
    "required,replacement,expected",
    [
        ("groupMemoryBarrier", "MemoryBarrierBuffer", False),
        ("memoryBarrier", "GroupMemoryBarrier", False),
        ("memoryBarrierImage", "MemoryBarrierBuffer", False),
        ("memoryBarrierAtomicCounter", "MemoryBarrierImage", False),
        ("memoryBarrierShared", "GroupMemoryBarrier", True),
        ("memoryBarrierBuffer", "GroupMemoryBarrier", False),
    ],
)
def test_memory_class_and_execution_scope(required, replacement, expected):
    assert glsl_fences.ordered(required, _tree(replacement), native=False) is expected
    assert not glsl_fences.ordered(required, _tree(replacement), native=True)


def test_all_memory_classes_can_be_fenced_individually():
    kinds = (
        "MemoryBarrierImage",
        "MemoryBarrierBuffer",
        "MemoryBarrierAtomicCounter",
        "MemoryBarrierShared",
    )
    assert glsl_fences.ordered("memoryBarrier", _tree(*kinds), native=False)
    for omitted in kinds:
        tree = _tree(*(call for call in kinds if call != omitted))
        assert not glsl_fences.ordered("memoryBarrier", tree, native=False)


def test_missing_compiler_or_failed_tree_is_not_a_translation_verdict(monkeypatch):
    monkeypatch.setattr(validators, "command", lambda _: ())
    unavailable = runner._with_sources(_result(), "native", "translated")
    assert unavailable.outcome == "untested" and not unavailable.sources
    monkeypatch.setattr(
        glsl_fences,
        "compile_tree",
        lambda source: validators.Verdict(
            source == "native", _tree("MemoryBarrierBuffer")
        ),
    )
    rejected = runner._with_sources(_result(), "native", "translated")
    assert rejected.outcome == "untested" and not rejected.sources


def test_only_straight_line_builtins_in_main_are_evidence(monkeypatch):
    result = _result()
    native = _tree("MemoryBarrierBuffer")
    for program in (
        native.split("Linker Objects")[0],
        native.replace("Shader version:", "unrecognized:"),
        native.replace("MemoryBarrierBuffer", "Function Call: MemoryBarrierBuffer("),
        native.replace(
            "MemoryBarrierBuffer ( global void)", "Test condition and select"
        ),
        native.replace("main(", "other("),
        native.replace("local_size = (1", "local_size = (2"),
    ):
        failed = _measure(monkeypatch, result, native, program)
        assert failed.outcome == "untested" and not failed.sources
    ignored = _measure(monkeypatch, _result(language="wgsl"), native, _tree())
    assert ignored.outcome == "supported"
    unscoped = replace(result, feature=replace(result.feature, target="vulkan"))
    assert _measure(monkeypatch, unscoped, native, _tree()).outcome == "supported"


@pytest.mark.parametrize("native", [False, True])
def test_timeouts_use_the_original_validator_route(monkeypatch, native):
    def inspect(program):
        if program == "timeout":
            return validators.Verdict(
                False, "glslangValidator timed out", timed_out=True
            )
        return validators.Verdict(True, _tree("MemoryBarrierBuffer"))

    monkeypatch.setattr(glsl_fences, "compile_tree", inspect)
    actual = runner._with_sources(
        _result(), "timeout" if native else "native", "timeout"
    )
    assert actual.validation_timeout == "glslangValidator"
    assert not actual.sources
    assert actual.outcome == ("untested" if native else "wrong")


def test_checker_findings_remain_separate_from_translation_failures(monkeypatch):
    def rows(defect):
        records = []
        for name in ("memoryBarrierBuffer", "memoryBarrierImage"):
            for direction in ("input", "output"):
                native = _tree(name[0].upper() + name[1:])
                records.append(
                    _measure(
                        monkeypatch,
                        _result(name, "gles", direction),
                        _tree() if defect == "reference" else native,
                        _tree() if defect == "translated" else native,
                    )
                )
        records += [
            _result("abs", "gles", direction) for direction in ("input", "output")
        ]
        return report.build(records, ["gles"], ["input", "output"])

    good = rows("")
    broken = rows("translated")
    reference = rows("reference")
    assert not probes.rows(broken, "o/r").findings
    (finding,) = probes.rows(reference, "o/r").findings
    assert finding.key == "probe/gles/validator" and finding.weight == 4
    issue = Issue(1, finding.key, "open", finding.title, finding.body, finding.labels)
    assert not engine.plan([probes.rows(reference, "o/r")], [issue])[0]
    (closed,) = engine.plan([probes.rows(good, "o/r")], [issue])[0]
    assert closed.kind == "close"
    created = issues.plan(broken, [])
    wrong = [a for a in created if a.key.startswith("wrong/")]
    assert len(wrong) == 2
    assert all(
        "memoryBarrierBuffer" in a.body and "memoryBarrierImage" in a.body
        for a in wrong
    )
    active = issues_after(created)
    for data in (broken, reference):
        assert not any(
            a.kind in {"create", "close"} and a.key.startswith("wrong/")
            for a in issues.plan(data, active)
        )
    assert {a.key for a in issues.plan(good, active) if a.kind == "close"} >= {
        a.key for a in wrong
    }


@pytest.mark.skipif(
    not validators.command("glslangValidator"), reason="glslang not installed"
)
@pytest.mark.parametrize(
    "version", ["460", "310 es\nprecision highp int;\nprecision highp float;"]
)
def test_glslang_retains_real_calls_not_comments_or_dead_helpers(version):
    shader = f"""#version {version}
layout(local_size_x=1) in;
layout(std430, binding=1) buffer B {{ uint outp[]; }};
void unused() {{ memoryBarrierBuffer(); }}
#define FENCE memoryBarrierBuffer
void main() {{
    uint i=gl_GlobalInvocationID.x;
    FENCE();
    outp[i]=0u;
}}"""
    for call, expected in (
        ("FENCE();", True),
        ("/* memoryBarrierBuffer(); */", False),
        ("memoryBarrierImage();", False),
    ):
        verdict = glsl_fences.compile_tree(shader.replace("FENCE();", call))
        assert verdict.accepted, verdict.log
        assert (
            glsl_fences.ordered("memoryBarrierBuffer", verdict.log, native=False)
            is expected
        )
