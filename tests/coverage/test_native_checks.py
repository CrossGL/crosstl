"""A failed device reference invalidates the comparison, leaving the translation unjudged."""

import pytest

from tests.conformance import runner as harness
from tools.coverage import execution

from .execution_cases import fake_harness, supported


@pytest.mark.parametrize(
    "outcome,fields,expected",
    [
        (
            "diverged",
            {
                "numericalMatch": False,
                "comparison": {"reason": "unexpected native queue"},
            },
            "diverged from the expected output\nunexpected native queue",
        ),
        (
            "memory-corruption",
            {"inputUnchanged": False},
            "changed an input or the output guard",
        ),
        (
            "memory-corruption",
            {"outputGuardIntact": False},
            "changed an input or the output guard",
        ),
    ],
)
def test_reference_failure_keeps_the_comparison_unmeasured(
    monkeypatch, outcome, fields, expected
):
    fake_harness(monkeypatch, "runtime-error", 0)
    original = harness.run_suite

    def native_fault(*args, **kwargs):
        records = original(*args, **kwargs)
        for record in records:
            if record["case"].endswith("-native"):
                record.update(
                    outcome=outcome, execution={"status": "executed"}, **fields
                )
        return records

    monkeypatch.setattr(harness, "run_suite", native_fault)
    [result], _ = execution.run([supported()])
    assert result.unrun == f"on metal-apple, its native probe {expected}"
    assert result.outcome == "supported"
    assert not result.runtime and not result.runtime_failures


@pytest.mark.parametrize(
    "record",
    [
        {"outcome": "memory-corruption", "inputUnchanged": False},
        {
            "outcome": "memory-corruption",
            "inputUnchanged": True,
            "execution": {"status": "executed"},
        },
        {
            "outcome": "diverged",
            "numericalMatch": False,
            "comparison": {"reason": "unexpected native queue"},
        },
        {
            "outcome": "diverged",
            "execution": {"status": "executed"},
            "comparison": {"reason": "unexpected native queue"},
        },
        {
            "outcome": "diverged",
            "numericalMatch": False,
            "execution": {"status": "executed"},
            "comparison": {},
        },
    ],
)
def test_an_incomplete_record_is_not_proof_of_a_failed_check(record):
    assert "did not run" in execution._unran("its native probe", record)


def test_reference_detail_is_bounded_and_specific_to_the_native_probe():
    record = {
        "outcome": "diverged",
        "execution": {"status": "executed"},
        "numericalMatch": False,
        "comparison": {"reason": "discard " * 200},
    }
    native = execution._unran("its native probe", record)
    assert native.startswith("its native probe diverged from the expected output\n")
    assert len(native.partition("\n")[2]) == execution._QUOTED_CHARS
    assert (
        execution._unran("the translation", record)
        == "the translation did not run (diverged)"
    )
