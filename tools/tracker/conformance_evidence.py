"""Check raw conformance recoveries before upload and before acting on an artifact."""

from __future__ import annotations

import re
from pathlib import PurePosixPath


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
    if row["outcome"] == "diverged":
        return "" if wrong and any(readings.values()) else "no measured mismatch"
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


def _compiler_checks(row: dict, validation: list[dict]) -> bool:
    """Match the commands from conformance.validators to one runner.prepare cell.

    DXC reflects on the compiled binary. Likewise, spirv-val checks the assembled module.
    Tool paths can be overridden and Windows reports are also read on Linux.
    """
    target, config = row["target"], row["config"]
    expected = 1 if target in {"glsl", "metal"} else 2
    commands = [step.get("command") for step in validation]
    if len(commands) != expected or not all(
        isinstance(cmd, list)
        and cmd
        and all(isinstance(arg, str) and arg.strip() for arg in cmd)
        for cmd in commands
    ):
        return False
    build = commands[0]
    if config not in {"strict", "relaxed"}:
        return False
    if target == "glsl":
        # glslang checks the same compute source for both configurations, without a binary.
        if len(build) != 4 or build[1:3] != ["-S", "comp"]:
            return False
        source, output = build[3], None
        shader, binary = "shader.comp", None
    elif target == "metal":
        from tests.conformance.native import METAL_LANGUAGE_VERSIONS

        standards = {
            f"-std=metal{major}.{minor}" for major, minor in METAL_LANGUAGE_VERSIONS
        }
        if (
            len(build) != 10
            or PurePosixPath(build[0]).name != "xcrun"
            or build[1:4] != ["-sdk", "macosx", "metal"]
            or build[4] not in standards
            or build[5] != "-c"
            or build[7] != "-o"
            or build[9] != ("-fno-fast-math" if config == "strict" else "-ffast-math")
        ):
            return False
        source, output = build[6], build[8]
        shader, binary = "shader.metal", "shader.air"
    elif target == "hlsl":
        check = commands[1]
        if (
            len(build) < 10
            or build[2] != "-T"
            or build[4] != "-E"
            or build[6] != "-HV"
            or build[8] != "-Fo"
            or build.count("-Fo") != 1
            or ("-Gis" in build) != (config == "strict")
            or check != [build[0], "-dumpbin", build[9]]
        ):
            return False
        source, output = build[1], build[9]
        shader, binary = "shader.hlsl", "shader.dxil"
    else:
        check = commands[1]
        environment = ["--target-env", row["environment"]]
        if (
            len(build) != 6
            or build[1:3] != environment
            or build[4] != "-o"
            or check[1:3] != environment
            or check[3:-1] not in ([], ["--scalar-block-layout"])
            or check[-1] != build[-1]
        ):
            return False
        source, output = build[3], build[5]
        shader, binary = "shader.spvasm", "shader.spv"
    # A check from a different case, route or configuration cannot verify this shader.
    artifact = PurePosixPath(source.replace("\\", "/"))
    if artifact.parts[-4:] != (row["case"], target, row["route"], shader):
        return False
    return (
        output is None
        or PurePosixPath(output.replace("\\", "/")) == artifact.parent / config / binary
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
    if row["target"] in {"glsl", "metal", "hlsl", "spirv"} and not _compiler_checks(
        row, validation
    ):
        return "incomplete or mismatched compiler checks"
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


def confirmed_translation(row: dict) -> bool:
    """Require complete evidence before separating a regression from a driver limit."""
    return row["route"] == "translated" and _confirmed_result(row)


def confirmed_driver_reference(row: dict) -> bool:
    """A driver rejection of the checked, unmodified source on its own runtime."""
    return (
        row["route"] == "reference"
        and row["language"] == row["target"]
        and row["outcome"] == "driver-rejected"
        and row.get("artifactSHA256") == row.get("sourceSHA256")
        and {"comparison", "outputGuardIntact", "inputUnchanged"}.isdisjoint(row)
        and _confirmed_result(row)
    )


def _confirmed_result(row: dict) -> bool:
    if row["runtime"].startswith("compile-only@"):
        return False
    if row["target"] not in {"glsl", "metal", "hlsl", "spirv"}:
        return False
    outcome = row["outcome"]
    if outcome in {"preserved", "diverged"}:
        return not _error(row)
    steps = row.get("validation")
    if not (
        row.get("translation", {}).get("status") == row["route"]
        and _digest(row.get("artifactSHA256"))
        and steps
        and _compiler_checks(row, steps)
        and "outputSHA256" not in row
        and "numericalMatch" not in row
    ):
        return False
    if outcome == "invalid":
        failed = steps[-1]
        if not (
            "execution" not in row
            and failed.get("status") == "rejected"
            and type(failed.get("returncode")) is int
            and failed["returncode"] > 0
            and failed.get("log", "").strip()
        ):
            return False
        steps = steps[:-1]
    else:
        execution = row.get("execution", {})
        if (
            outcome != "driver-rejected"
            or execution.get("status") != outcome
            or execution.get("runtime", row["runtime"]) != row["runtime"]
            or not execution.get("message", "").strip()
        ):
            return False
    return all(
        step.get("status") == "accepted"
        and type(step.get("returncode")) is int
        and step["returncode"] == 0
        for step in steps
    )


def _valid_failure_details(row: dict) -> bool:
    """An early failure can omit any diagnostic. Validate present fields before grouping cases."""
    validation = row.get("validation", [])
    if not isinstance(validation, list) or not all(
        isinstance(step, dict) and isinstance(step.get("log", ""), str)
        for step in validation
    ):
        return False
    return isinstance(row.get("comparison", {}), dict) and all(
        isinstance(part, dict)
        and isinstance(part.get("message", ""), str)
        and isinstance(part.get("process", {}), dict)
        for part in (row, row.get("translation", {}), row.get("execution", {}))
    )


def check_result(row: dict) -> None:
    """Only a verified result can retire a failure. Keep genuine failures even without a binary or output."""
    # A compile-only run stops at validation. It can still report an earlier failure.
    if row["outcome"] in (
        "diverged",
        "memory-corruption",
        "driver-rejected",
        "runtime-error",
    ) and str(row.get("runtime", "")).startswith("compile-only@"):
        raise ValueError(
            f"Unexpected device outcome {row['outcome']} for {row['case']} on {row['runtime']}"
        )
    if row["outcome"] in ("preserved", "observed", "compiled-only", "refused"):
        if reason := _error(row):
            raise ValueError(
                f"Unverified {row['outcome']} result for {row['case']} on {row['runtime']}: {reason}"
            )
        if row["outcome"] != "refused":
            return
    # A refusal can itself be a regression against a previously working cell.
    if not _valid_failure_details(row):
        raise ValueError(
            f"Malformed failure details for {row['case']} on {row['runtime']}"
        )
