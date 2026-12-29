"""Check raw conformance recoveries before upload and before acting on an artifact."""

from __future__ import annotations

import re


def _digest(value) -> bool:
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def _execution_error(row: dict) -> str:
    execution = row.get("execution")
    readings = row.get("readings")
    comparison = row.get("comparison")
    if not (
        isinstance(execution, dict)
        and execution.get("status") == "executed"
        and execution.get("runtime") == row["runtime"]
        and isinstance(execution.get("device"), str)
        and execution["device"].strip()
    ):
        return "missing or mismatched device execution"
    if not (
        row.get("inputUnchanged") is True
        and row.get("outputGuardIntact") is True
        and _digest(row.get("outputSHA256"))
    ):
        return "missing readback or damaged buffer guard"
    if not (
        isinstance(readings, dict)
        and readings
        and all(isinstance(value, bool) for value in readings.values())
        and isinstance(comparison, dict)
    ):
        return "missing source rule readings or comparison"
    # An unconstrained observation runs on the device but has no required numerical answer.
    count, wrong = comparison.get("n"), comparison.get("mismatches")
    if not (
        type(count) is int and count > 0 and type(wrong) is int and 0 <= wrong <= count
    ):
        return "invalid comparison counts"
    if row.get("numericalMatch") is not (wrong == 0):
        return "comparison contradicts numericalMatch"
    if row["outcome"] == "observed":
        return (
            "an observation has a required source rule"
            if any(readings.values())
            else ""
        )
    return (
        ""
        if any(readings.values()) and wrong == 0
        else "no matching source rule result"
    )


def _error(row: dict) -> str:
    outcome = row["outcome"]
    translation = row.get("translation")
    status = translation.get("status") if isinstance(translation, dict) else None
    if outcome == "refused":
        # A refusal exits before validation or execution, even on a compile-only host.
        if (
            status == "refused"
            and row["route"] == "translated"
            and "artifactSHA256" not in row
            and "execution" not in row
        ):
            return ""
        return "missing or contradictory translator refusal"
    validation = row.get("validation")
    if not (
        status == row["route"]
        and _digest(row.get("artifactSHA256"))
        and (status != "reference" or row.get("sourceSHA256") == row["artifactSHA256"])
    ):
        return "missing or mismatched shader artifact"
    if not (
        isinstance(validation, list)
        and validation
        and all(
            isinstance(v, dict)
            and v.get("status") == "accepted"
            and type(v.get("returncode")) is int
            and v.get("returncode") == 0
            for v in validation
        )
    ):
        return "missing or failed compiler check"
    if row["runtime"].startswith("compile-only@"):
        if (
            outcome == "compiled-only"
            and "execution" not in row
            and "outputSHA256" not in row
        ):
            return ""
        return "compile-only profile claims a device result"
    if outcome == "compiled-only":
        return "device profile has no execution"
    return _execution_error(row)


def check_result(row: dict) -> None:
    """Only a verified result can retire a failure. Keep genuine failures even without a binary or output."""
    if row["outcome"] in ("preserved", "observed", "compiled-only", "refused"):
        if reason := _error(row):
            raise ValueError(
                f"Unverified {row['outcome']} result for {row['case']} on {row['runtime']}: {reason}"
            )
