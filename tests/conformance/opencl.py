"""Check unchanged translations with the OpenCL C compiler used by coverage."""

import hashlib
import re
from pathlib import PurePosixPath

from .process import run

# Required numbers of preserved source readings in the Apple reference run.
HALF_CASES = {
    "m_half_div": 512,
    "m_half_fma": 512,
    "m_half_mul": 64,
    "m_half_round": 512,
    "m_half_sqrt": 2560,
}

# A compiler without half arithmetic cannot diagnose these programs for us.
_CONTROL = """#ifndef cl_khr_fp16
#error Half arithmetic unavailable
#endif
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
float half_arithmetic(float value, half scale) {
    half x = (half)value;
    return (float)fma(x * scale, x / scale, sqrt(x));
}
"""
_CONTROL_SHA = hashlib.sha256(_CONTROL.encode()).hexdigest()


def _command(source):
    from tools.coverage.validators import COMPILE_ARGUMENTS

    return (
        "clang-18",
        *(part.format(source=source) for part in COMPILE_ARGUMENTS["opencl"]),
    )


def validate(artifact, *, control_source=_CONTROL):
    control = run(_command("-"), input=control_source).to_json()
    control["sourceSHA256"] = hashlib.sha256(control_source.encode()).hexdigest()
    if control["status"] != "accepted":
        return [control]
    return [control, run(_command(artifact)).to_json()]


def located_error(shader):
    """Keep line and column, omitting the CI job's temporary directory."""
    path = shader["command"][-1]
    match = re.search(
        r"^" + re.escape(path) + r"(:[1-9]\d*:[1-9]\d*: error: .+)$",
        shader["log"],
        re.MULTILINE,
    )
    return "shader.cl" + match[1] if match else ""


def outcome(case, checks):
    if not checks:
        return "unavailable"
    if not isinstance(case, str) or case not in HALF_CASES:
        return "harness-error"
    return compiler_outcome(case, checks, _CONTROL_SHA)


def compiler_outcome(case, checks, control_sha):
    """Both the control and the exact SPIR64 shader must have conclusive checks."""
    if not checks:
        return "unavailable"
    if not (
        isinstance(checks, list)
        and len(checks) in (1, 2)
        and all(isinstance(check, dict) for check in checks)
    ):
        return "harness-error"
    for status in ("unavailable", "timeout"):
        if any(check.get("status") == status for check in checks):
            return status
    if len(checks) != 2:
        return "harness-error"
    control, shader = checks
    if not all(
        isinstance(check.get("command"), (list, tuple))
        and check["command"]
        and isinstance(check["command"][-1], str)
        and isinstance(check.get("log"), str)
        and type(check.get("returncode")) is int
        for check in checks
    ):
        return "harness-error"
    path = shader["command"][-1]
    if not (
        tuple(control["command"]) == _command("-")
        and control.get("sourceSHA256") == control_sha
        and control.get("status") == "accepted"
        and control["returncode"] == 0
        and "error:" not in control["log"]
        and tuple(shader["command"]) == _command(path)
        and PurePosixPath(path).parts[-4:]
        == (case, "opencl", "translated", "shader.cl")
    ):
        return "harness-error"
    if (
        shader.get("status") == "accepted"
        and shader["returncode"] == 0
        and "error:" not in shader["log"]
    ):
        return "compiled-only"
    if (
        shader.get("status") == "rejected"
        and shader["returncode"] == 1
        and located_error(shader)
    ):
        return "invalid"
    return "harness-error"
