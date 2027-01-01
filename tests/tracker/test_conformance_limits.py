"""A driver limitation on one target must not hide a measured regression on another."""

from dataclasses import replace

import pytest

from tools.tracker import engine
from tools.tracker.model import LIMITATION, items_of

from .test_check_reports import checked, compiled
from .test_conformance import baseline, created, scan


def _cell(target, config="strict"):
    return dict(checked(target, config, case="h_wave_sum"), language="hlsl")


def _driver(config):
    return dict(
        compiled(_cell("glsl", config)),
        runtime="opengl-llvmpipe",
        outcome="driver-rejected",
        execution={"status": "driver-rejected", "message": "extension unsupported"},
    )


def _wrong(target="spirv", config="strict"):
    return dict(
        _cell(target, config),
        outcome="diverged",
        numericalMatch=False,
        comparison={"n": 128, "mismatches": 112},
    )


def _invalid():
    row = dict(compiled(_cell("spirv")), runtime="vulkan-lavapipe", outcome="invalid")
    row["validation"][-1].update(
        status="rejected",
        returncode=1,
        log="error: expected a floating-point scalar or vector",
    )
    return row


DRIVER = [_driver(config) for config in ("strict", "relaxed")]
BOARD = baseline(*DRIVER, _cell("spirv"), _cell("spirv", "relaxed"), _cell("metal"))


def _settled():
    original = next(
        i for i in created(scan(*DRIVER, board=BOARD)) if i.key != "conformance"
    )
    return replace(
        original,
        state="closed",
        reason="not_planned",
        labels=original.labels + (LIMITATION,),
    )


def _actions(issues, *rows, board=BOARD):
    return [
        a
        for a in engine.plan([scan(*rows, board=board)], issues)[0]
        if a.key != "conformance"
    ]


@pytest.mark.parametrize("failure", [_wrong(), _invalid()])
def test_report_separate_target_once_and_require_exact_recovery(failure):
    old = _settled()
    (new,) = _actions([old], *DRIVER, failure)
    assert new.kind == "create" and new.key == "conformance/h_wave_sum/spirv"
    assert "SPIR-V" in new.title and "GLSL" not in new.title
    assert "opengl-llvmpipe" not in new.body and "--targets spirv" in new.body
    assert len(items_of(new.body)) == 1
    detail = (
        "112 of 128"
        if failure["outcome"] == "diverged"
        else "expected a floating-point scalar"
    )
    assert detail in new.body
    issues = engine.applied([old], [(new, 42, 42)])
    assert not _actions(issues, *DRIVER, failure)
    assert not _actions(issues, failure)
    for missing in (
        dict(_cell("spirv"), outcome="refused"),
        dict(_cell("spirv"), outputGuardIntact=False),
        _cell("metal"),
        _cell("spirv", "relaxed"),
        dict(_cell("spirv"), inputSHA256="f" * 64),
        dict(_cell("spirv"), validation=[]),
        dict(_cell("spirv"), outcome="unavailable"),
    ):
        assert not _actions(issues, *DRIVER, missing)
    (close,) = _actions(issues, *DRIVER, _cell("spirv"))
    assert (close.kind, close.number) == ("close", 42)
    resolved = engine.applied(issues, [(close, 42, 42)])
    (again,) = _actions(resolved, *DRIVER, failure)
    assert (again.kind, again.number) == ("reopen", 42)


def test_keep_distinct_targets_and_both_modes_without_reopening_the_limit():
    old = _settled()
    old = replace(old, body=old.body.replace("\n", "\r\n"))
    rows = [*DRIVER, _wrong(), _wrong(config="relaxed"), _wrong("metal")]
    changes = _actions([old], *rows)
    assert {a.key: len(items_of(a.body)) for a in changes} == {
        "conformance/h_wave_sum/metal": 1,
        "conformance/h_wave_sum/spirv": 2,
    }
    issues = engine.applied([old], [(a, n, n) for n, a in enumerate(changes, 42)])
    assert not _actions(issues, *DRIVER, _cell("spirv"))
    (partial,) = _actions(issues, *DRIVER, _wrong())
    assert partial.kind == "edit" and partial.key.endswith("/spirv")
    assert items_of(partial.body) == items_of(
        next(a.body for a in changes if a.key == partial.key)
    )
    (recovered,) = _actions(issues, *DRIVER, _cell("spirv"), _cell("spirv", "relaxed"))
    assert recovered.kind == "close" and recovered.key == partial.key
    actions, deferred = engine.plan([scan(*rows, board=BOARD)], [old], new=0)
    assert deferred == 2 and [a.key for a in actions] == ["conformance"]


def test_only_an_exact_held_driver_report_and_a_proven_new_regression_qualify():
    old = _settled()
    assert not _actions([old], *DRIVER, _cell("spirv"))
    for other in (
        replace(old, body="Legacy issue"),
        replace(old, labels=()),
        replace(old, reason="duplicate"),
        replace(old, body=old.body + "Edited"),
    ):
        assert not _actions([other], *DRIVER, _wrong())
    for row in (
        dict(_wrong(), sourceSHA256="f" * 64),
        dict(_wrong(), execution={}),
        dict(_wrong(), comparison={"n": 128, "mismatches": 0}),
        dict(_wrong(), validation=_cell("spirv", "relaxed")["validation"]),
        dict(_invalid(), validation=[]),
        dict(_invalid(), validation=_cell("spirv")["validation"]),
    ):
        assert not _actions([old], *DRIVER, row)
    assert not _actions([old], DRIVER[0], _wrong())
    assert not _actions([old], *DRIVER, _wrong(), dict(_wrong(), route="reference"))
    assert not _actions([old], *DRIVER, _invalid() | {"execution": {}})
    assert not _actions([old], *DRIVER, dict(_wrong(), runtime="compile-only@linux"))
    other = dict(_wrong(), sourceSHA256="e" * 64)
    assert not _actions(
        [old], *DRIVER, other, board=baseline(*DRIVER, dict(other, outcome="preserved"))
    )
    assert not _actions(
        [old],
        *DRIVER,
        _wrong(),
        board=baseline(*DRIVER, dict(_cell("spirv"), outcome="diverged")),
    )
    assert not _actions([old], DRIVER[0], dict(DRIVER[1], validation=[]), _wrong())
    claimed = replace(
        old, state="open", reason="", labels=("automated",), unclaimed=False
    )
    (current,) = _actions([claimed], *DRIVER, _wrong())
    assert (current.kind, current.number) == ("edit", claimed.number)
    assert not _actions([old], *DRIVER, _wrong(), board=baseline(*DRIVER))
    (normal,) = _actions([], *DRIVER, _wrong())
    assert normal.key == old.key and len(items_of(normal.body)) == 3


def test_driver_limit_confirmed_by_native_rejection_outside_the_scoreboard():
    # The source shader itself cannot run on this OpenGL driver. Its translated
    # Vulkan version has an independent and previously passing regression check.
    case = "g_wave_rotations"

    def driver(config, route="translated"):
        return dict(
            compiled(checked("glsl", config, case=case, route=route)),
            host="Linux",
            rule="Rotate active lanes",
            runtime="opengl-llvmpipe",
            outcome="driver-rejected",
            execution={"status": "driver-rejected", "message": "extension unsupported"},
        )

    strict, relaxed = driver("strict"), driver("relaxed")
    source = driver("strict", "reference")
    target = checked("spirv", case=case)
    failure = dict(
        target,
        outcome="diverged",
        numericalMatch=False,
        comparison={"n": 128, "mismatches": 128},
    )
    board = baseline(target)
    original = next(
        i
        for i in created(scan(strict, relaxed, source, board=board))
        if i.key != "conformance"
    )
    held = replace(
        original,
        state="closed",
        reason="not_planned",
        labels=original.labels + (LIMITATION,),
    )
    (new,) = _actions([held], strict, relaxed, source, failure, board=board)
    assert new.key == f"conformance/{case}/spirv" and new.kind == "create"
    assert "128 of 128" in new.body and "opengl-llvmpipe" not in new.body
    issues = engine.applied([held], [(new, 42, 42)])
    assert not _actions(issues, strict, relaxed, source, failure, board=board)
    (close,) = _actions(issues, target, board=board)
    assert (close.kind, close.number) == ("close", 42)
    for missing in (
        dict(source, inputSHA256="f" * 64),
        dict(source, sourceSHA256="f" * 64, artifactSHA256="f" * 64),
        dict(source, host="different platform"),
        {k: v for k, v in source.items() if k != "rule"},
        {k: v for k, v in source.items() if k != "host"},
        dict(source, rule="different rule"),
        dict(source, readings={"spec": False}),
        dict(source, constantsSHA256="0" * 64),
        dict(source, comparison={"n": 128, "mismatches": 1}),
        dict(source, numericalMatch=True),
        dict(source, outputSHA256="e" * 64),
        dict(source, artifactSHA256="f" * 64),
        dict(source, validation=[]),
        dict(source, validation=strict["validation"]),
        dict(source, translation={"status": "translated"}),
        dict(source, validation=[dict(source["validation"][0], returncode=1)]),
        dict(source, execution={}),
        dict(source, execution=dict(source["execution"], runtime="another-driver")),
        dict(source, execution=dict(source["execution"], status="executed")),
        dict(source, execution=dict(source["execution"], message="")),
        dict(source, config="relaxed"),
        dict(source, runtime="opengl-other"),
        dict(source, outcome="unavailable"),
    ):
        assert not _actions([held], strict, relaxed, missing, failure, board=board)
    assert not _actions([held], strict, relaxed, failure, board=board)
    assert not _actions([held], strict, source, failure, board=board)
    assert not _actions([held], strict, relaxed, source, failure, board={})
    assert not _actions(
        [held],
        strict,
        relaxed,
        source,
        failure,
        board=baseline(target, checked("glsl", case=case)),
    )
