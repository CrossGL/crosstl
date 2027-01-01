"""Desktop and ES counter fences need the original store and an independent exchange."""

from dataclasses import replace

import pytest

from tools.coverage import (
    execution,
    gles_fences,
    gles_qualifiers,
    glsl_fences,
    opengl_pairs,
    pairs,
    probes,
    report,
    runner,
    validators,
)
from tools.coverage.model import PAIR, VOID, Feature, Result, Signature
from tools.tracker import engine
from tools.tracker.model import Issue, items_of
from tools.tracker.sources import coverage

from .test_gl_counter_pairs import BOTH, ES, GL

NAME = "memoryBarrierAtomicCounter"


def _feature(language):
    return Feature(
        language,
        "function",
        NAME,
        Signature(VOID, ()),
        group=glsl_fences.GROUP,
        crossgl=NAME,
    )


def _translate(source, target, text):
    return runner.translate(
        text, ".comp", runner.OUTPUT_BACKENDS[target], runner.INPUT_BACKENDS[source]
    )


def _change(row, field, side, old, new):
    code = list(getattr(row, field))
    assert code[side].count(old) == 1
    code[side] = code[side].replace(old, new)
    return replace(row, **{field: tuple(code)})


def _scans(row):
    data = {
        "commit": "a" * 40,
        "backends": [],
        "matrix": {"commit": "b" * 40},
        "pairs": report._pairs([row], [], True),
    }
    return coverage.scan(data, "o/r", published=True)


def _check_report(failed, clean, *, native):
    actions, deferred = engine.plan(_scans(failed), [])
    assert not deferred
    source, target = failed.feature.language, failed.into
    runtime = clean.runtime
    if native:
        (bug,) = actions
        assert bug.key == f"pair-check/{source}/runtime/{runtime}"
        marker = f"runtime/{runtime}/{source}/{target}/function/{NAME}"
    else:
        (bug,) = (a for a in actions if a.key.startswith(f"matrix/{target}/"))
        assert not any(a.key.startswith("pair-check/") for a in actions)
        marker = f"runtime/{runtime}/{source}/{target}/{NAME}"
    assert bug.kind == "create" and items_of(bug.body) == {marker}
    assert f"--runtimes {runtime}" in bug.body
    existing = [
        Issue(
            1, bug.key, "open", bug.title, bug.body, bug.labels, milestone=bug.milestone
        )
    ]
    for pending in (
        failed,
        replace(clean, runtime=""),
        replace(clean, runtime="vulkan-lavapipe"),
    ):
        actions, _ = engine.plan(_scans(pending), existing)
        assert not any(a.key == bug.key for a in actions)
    actions, _ = engine.plan(_scans(clean), existing)
    assert [(a.kind, a.number) for a in actions if a.key == bug.key] == [("close", 1)]


@pytest.mark.parametrize("source,target", [("glsl", "gles"), ("gles", "glsl")])
def test_counter_fences_require_matching_profiles_and_complete_receipts(source, target):
    feature = _feature(source)
    raw = probes.build(feature, source).source
    exchange = gles_fences.source(NAME, probes.DIALECTS[source])
    row = Result(
        feature,
        PAIR,
        "supported",
        validator="glslangValidator",
        into=target,
        sources=(raw, _translate(source, target, raw)),
        companion_sources=(exchange, _translate(source, target, exchange)),
    )
    assert execution.executable(row)
    for bad in (
        replace(row, feature=replace(feature, group="other")),
        replace(row, reference=target),
        replace(row, partner_target="vulkan"),
        replace(row, companion_sources=()),
        replace(row, sources=row.companion_sources),
        replace(row, companion_sources=row.companion_sources[::-1]),
        _change(row, "companion_sources", 0, "local_size_x = 2", "local_size_x = 3"),
        _change(row, "companion_sources", 0, "barrier();", ""),
        _change(row, "companion_sources", 0, "atomicCounterIncrement(u0);", ""),
        _change(row, "companion_sources", 0, "outp[i]", "outp[0]"),
        _change(row, "sources", 0, "memoryBarrierAtomicCounter();", "memoryBarrier();"),
    ):
        assert not execution.executable(bad)
    runtime = opengl_pairs.device(source, target)
    stale = replace(
        row,
        runtime=runtime,
        companion_sources=(),
        runtime_failures={runtime: "timeout"},
    )
    (checked,), used = execution.run([stale], BOTH)
    assert not used and not checked.runtime and not checked.runtime_failures
    for device in (ES, GL, "vulkan-lavapipe"):
        (checked,), used = execution.run([row], device)
        assert (
            not used
            and not checked.runtime
            and checked.unrun == opengl_pairs.NOT_SELECTED
        )
    records = [
        {
            "device": opengl_pairs.DEVICES[lang],
            "context": lang,
            "matched": True,
            "exchange": True,
        }
        for lang in (source, target)
    ]
    good = opengl_pairs._compare(row, *records)
    assert good.runtime == runtime
    deleted = _change(row, "companion_sources", 1, "memoryBarrier();", "")
    fake = {
        "context": target,
        "device": opengl_pairs.DEVICES[target],
        "omitted": "barrier",
    }
    for candidate, reply in (
        (row, fake),
        (deleted, fake),
        (deleted, records[1]),
        (deleted, {**fake, "omitted": "memoryBarrier", "matched": True}),
        (row, {**fake, "matched": True, "exchange": True}),
        (
            row,
            {
                "context": target,
                "device": opengl_pairs.DEVICES[target],
                "wrong": "unrecognized result",
            },
        ),
    ):
        blocked = opengl_pairs._compare(candidate, records[0], reply)
        assert blocked.unrun and not blocked.runtime and not blocked.withheld
    for old, new in (
        ("barrier();", "if (i == 1u) { barrier(); }"),
        ("barrier();", "memoryBarrier();"),
        ("memoryBarrier();", "groupMemoryBarrier();"),
        ("layout(binding = 0)", "layout(binding = 1)"),
        ("outp[i]", "outp[i + 1u]"),
    ):
        assert not opengl_pairs._schedule(
            _change(row, "companion_sources", 1, old, new), 1
        )

    for side in (0, 1):
        for change in (
            {"exchange": False},
            {"matched": False},
            {"wrong": execution.DIVERGED},
            {"device": "other"},
        ):
            damaged = records.copy()
            damaged[side] = damaged[side] | change
            partial = opengl_pairs._compare(row, *damaged)
            assert (
                partial.unrun and not partial.runtime and partial.outcome == "supported"
            )


def test_both_apis_check_each_store_and_atomic_counter_exchange():
    pytest.importorskip("moderngl")
    from .test_linking import _context

    if not validators.available("glsl") or not all(
        _context(api) for api in ("opengl", "opengles")
    ):
        pytest.skip("requires glslang and both GL contexts")
    cases = []
    for source, target in (("glsl", "gles"), ("gles", "glsl")):
        feature = _feature(source)
        row = pairs.run_pair(feature, source, target, _feature(target))
        assert row.outcome == "supported" and execution.executable(row), row
        original = probes.build(feature, source).source
        assert row.sources == (original, _translate(source, target, original))
        assert row.companion_sources[1] == _translate(
            source, target, row.companion_sources[0]
        )
        cases.append(row)
        for field, old, new in (
            ("sources", " = 0u;", " = 1u;"),
            ("companion_sources", " + 7u);", " + 8u);"),
        ):
            for sides in ((0,), (1,), (0, 1)):
                damaged = row
                for side in sides:
                    damaged = _change(damaged, field, side, old, new)
                cases.append(damaged)
        cases.append(_change(row, "companion_sources", 1, "outp[i]", "outp[0]"))
        for call in ("memoryBarrier", "barrier"):
            cases.append(_change(row, "companion_sources", 1, call + "();", ""))
    results, used = execution.run(cases, BOTH)
    assert set(used) == {GL, ES}
    assert len(results) == len(cases) == 20
    for start in (0, 10):
        clean = results[start]
        assert clean.runtime == opengl_pairs.device(clean.feature.language, clean.into)
        assert "two-lane" in clean.detail and "memoryBarrier()" in clean.detail
        assert clean.outcome == "supported" and not clean.unrun
        for offset, diagnostic in (
            (1, gles_fences.RAW_MISMATCH),
            (4, gles_fences.MISMATCH),
        ):
            native, wrong, both = results[start + offset : start + offset + 3]
            for blocked in (native, both):
                assert blocked.outcome == "supported" and not blocked.runtime
                assert diagnostic in blocked.unrun
                _check_report(blocked, clean, native=True)
            assert wrong.outcome == "wrong" and wrong.runtime == clean.runtime
            assert (
                execution.failure(wrong.detail) == execution.DIVERGED
                and diagnostic in wrong.detail
            )
            _check_report(wrong, clean, native=False)
        held = results[start + 7]
        assert held.unrun and not held.runtime and held.outcome == "supported"
        for index, loss in enumerate(
            (execution.LOST_FENCE, execution.LOST_BARRIER), start + 8
        ):
            fault = results[index]
            assert (
                fault.outcome == "wrong"
                and fault.withheld == clean.runtime
                and not fault.runtime
            ), fault
            assert execution.failure(fault.detail) == loss
            (cell,) = report._pairs([fault], [], True)
            assert cell["executed"] == 0 and not list(report.execution_verdicts(cell))
            _check_report(fault, clean, native=False)


def test_a_truncated_or_contradictory_tree_cannot_prove_a_lost_operation(monkeypatch):
    tree = "local_size = (2, 1, 1)\n0:18      Barrier ( global void)\n"
    monkeypatch.setattr(gles_qualifiers, "intermediate_tree", lambda text, stage: text)
    assert gles_fences.confirms_omission(tree, "memoryBarrier")
    for unknown in (
        "",
        tree.replace("(2,", "(1,"),
        tree.replace("Barrier", "MemoryBarrier"),
        tree + tree,
    ):
        assert not gles_fences.confirms_omission(unknown, "memoryBarrier")


@pytest.mark.parametrize("source,target", [("glsl", "gles"), ("gles", "glsl")])
def test_counter_translation_diagnostics_follow_the_failing_stage(
    source, target, monkeypatch
):
    if not validators.available("glsl"):
        pytest.skip("requires glslang")
    translate = runner.translate

    def change(program, *args, **kwargs):
        if "local_size_x = 2" in program:
            if cause == "exception":
                raise runner.Broken("TypeError: unexpected argument")
            if cause == "refusal":
                raise runner.Refused("crossgl.unsupported: unsupported synchronization")
            if cause == "compiler":
                return translate(program, *args, **kwargs).replace(
                    " + 7u", " + missingValue"
                )
            pytest.fail("the original weak fence must already have been diagnosed")
        text = translate(program, *args, **kwargs)
        return (
            text.replace("memoryBarrier();", "memoryBarrierShared();")
            if cause == "weakened"
            else text
        )

    monkeypatch.setattr(runner, "translate", change)
    for cause in ("weakened", "compiler", "exception", "refusal"):
        row = pairs.run_pair(_feature(source), source, target, _feature(target))
        assert not execution.executable(row) and not row.runtime
        actions, deferred = engine.plan(_scans(row), [])
        assert not deferred
        if cause == "weakened":
            assert row.outcome == "wrong" and "memory ordering" in row.detail
            assert (
                len([a for a in actions if a.key.startswith(f"matrix/{target}/")]) == 1
            )
        else:
            assert row.outcome == "supported" and row.unrun
            if cause == "refusal":
                assert not actions
            else:
                (issue,) = actions
                assert (
                    issue.key
                    == f"pair-check/{target}/runtime/{opengl_pairs.device(source,target)}"
                )
                assert (
                    "TypeError" if cause == "exception" else "missingValue"
                ) in issue.body
