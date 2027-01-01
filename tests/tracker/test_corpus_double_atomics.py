"""Preserve a CUDA atomic refusal across Metal's change of diagnostics."""

from dataclasses import replace

import pytest

from tools.tracker import engine
from tools.tracker.model import items_of, key_of

from .test_corpus_issues import findings, issued
from .test_sources import cell

OLD = "corpus/9eb5296fd2bb"
TYPED = "corpus/9920a5076a49"


def _before(unit="a.cu", operation="atomicAdd", kind="double"):
    return cell(
        unit,
        "metal",
        message=(
            f"Metal cannot lower 2 constructs: buffer atomic: {operation} requires "
            f"a supported scalar device/threadgroup target, got {kind}; "
            "double-precision value: Metal has no double type "
            "(Metal Shading Language Specification, section 2.1); the program uses double, "
            "first at line 467: double maxg_2(double a, double b) { (target metal) "
            "[project.translate.metal-lowering-unsupported]"
        ),
        diagnosticCode="project.translate.metal-lowering-unsupported",
        exception="MetalLoweringRefused",
    )


def _after(unit="a.cu", operation="atomicAdd"):
    return cell(
        unit,
        "metal",
        message=(
            f"metal output cannot write the atomic '{operation}' on a double: "
            "Metal has no double type (Metal Shading Language Specification, section 2.1) "
            "(target metal) [project.translate.metal-double-unsupported]"
        ),
        diagnosticCode="project.translate.metal-double-unsupported",
        exception="DoubleUnsupportedError",
    )


def _issue(*rows):
    (issue,) = (i for i in issued(findings(rows)) if i.key != "corpus/cuda")
    return issue


def _changes(rows, issues):
    actions, deferred = engine.plan(findings(rows), issues)
    assert not deferred
    return [
        a
        for a in actions
        if a.key.startswith("corpus/") and a.key not in {"corpus/cuda", "corpus/hip"}
    ]


def test_same_double_atomic_keeps_its_issue_and_recovery_evidence():
    from .test_engine import Repository, quiet

    legacy, current = _issue(_before()), _after()
    assert legacy.key == OLD and _issue(current).key == TYPED
    (edit,) = _changes([current], [legacy])
    assert (edit.kind, edit.number, edit.key, key_of(edit.body)) == (
        "edit",
        legacy.number,
        OLD,
        OLD,
    )
    assert current["message"] in edit.body
    active = engine.applied([legacy], [(edit, legacy.number, legacy.id)])
    assert not _changes([current], active)
    for outcome in ("unvalidated", "timeout"):
        assert not _changes([cell("a.cu", "metal", outcome)], active)
    (close,) = _changes([cell("a.cu", "metal", "usable")], active)
    assert (close.kind, close.number) == ("close", legacy.number)

    closed = replace(legacy, state="closed", reason="completed")
    historical = [replace(s, create_only=True) for s in findings([current])]
    history = [closed, *(i for i in issued(findings([_before()])) if i.key != OLD)]
    assert engine.plan(historical, history) == ([], 0)
    (again,) = _changes([current], [closed])
    assert (again.kind, again.key, again.number) == ("reopen", OLD, closed.number)
    reopened = engine.applied([closed], [(again, closed.number, closed.id)])
    assert not _changes([current], reopened)
    for decided in (
        replace(closed, reason="not_planned"),
        replace(closed, reason="duplicate"),
        replace(closed, labels=(*closed.labels, engine.LIMITATION)),
    ):
        assert not _changes([current], [decided])
    repo = Repository([closed], closers={closed.number: "later-fix"})
    assert not any(
        a.kind == "reopen"
        for a in engine.reconcile(findings([current]), repo, log=quiet)
    )


def test_addition_and_exchange_have_distinct_metal_refusals():
    add = _after()
    swap = _after(operation="atomicExchange")
    old = _issue(_before())
    assert _issue(add).key != _issue(swap).key
    actions = _changes([add, _after("b.cu", "atomicExchange")], [old])
    assert {(a.kind, a.key) for a in actions} == {
        ("edit", OLD),
        ("create", _issue(swap).key),
    }
    assert all(len(items_of(a.body)) == 1 for a in actions)
    assert (
        _changes([swap], [replace(old, state="closed", reason="completed")])[0].kind
        == "create"
    )
    # An active typed report takes precedence over a second, older key.
    assert not _changes(
        [add],
        [_issue(add), replace(old, number=99, state="closed", reason="completed")],
    )


@pytest.mark.parametrize(
    "earlier,later",
    [
        (_before(), _after("b.cu")),
        (_before(kind="bfloat"), _after()),
        (_before(operation="atomicExchange"), _after()),
        (_before(), dict(_after(), diagnosticCode="project.translate.other")),
        (_before(), dict(_after(), exception="TypeError")),
        (_before(), dict(_after(), errors=["unrelated checker error"])),
        (_before(), dict(_after(), message=_after()["message"] + " and another error")),
        (
            _before(),
            dict(
                _after(),
                message=_after()["message"].replace(
                    "the atomic 'atomicAdd'", "a method call"
                ),
            ),
        ),
        (_before(), dict(_after(), language="hip")),
        (_before(), dict(_after(), target="wgsl", cell="ours:a.cu|wgsl")),
        (
            _before(),
            dict(
                _after(),
                target="wgsl",
                cell="ours:a.cu|wgsl",
                message=_after()["message"].replace("metal", "wgsl"),
            ),
        ),
    ],
)
def test_a_different_failure_cannot_inherit_an_earlier_decision(earlier, later):
    old = replace(_issue(earlier), state="closed", reason="completed")
    (new,) = _changes([later], [old])
    assert new.kind == "create" and new.key != old.key


def test_different_cells_and_mixed_diagnostic_versions_remain_distinguishable():
    first, second = _after(), _after("b.cu")
    old = _issue(_before(), _before("b.cu"))
    (change,) = _changes([second, first], [old])
    assert (change.key, change.kind) == (OLD, "edit")
    assert items_of(change.body) == {first["cell"], second["cell"]}
    # A matching set of programs with mixed causes is not evidence for an alias.
    closed = replace(old, state="closed", reason="completed")
    for rows in ([first, dict(second, exception="TypeError")], [first, _after("c.cu")]):
        (fresh,) = _changes(rows, [closed])
        assert fresh.kind == "create" and fresh.key == TYPED
    # The older key may already be an active finding in a combined report.
    mixed = _changes([first, _before("b.cu")], [_issue(_before())])
    assert len(mixed) == len({a.key for a in mixed})
    assert set().union(*(items_of(a.body) for a in mixed)) == {
        first["cell"],
        second["cell"],
    }
