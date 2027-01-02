"""Check both compilers on one unmodified HLSL aggregate translation, without a device."""

import re
from pathlib import PurePosixPath

from .process import run

# These cases use core WGSL. Do not strip extensions or rewrite the source for either compiler.
AGGREGATES = (
    "h_brace_lists",
    "h_cbuffer_packing",
    "h_cbuffer_row_major",
    "h_float3_stride",
    "h_matrix_orientation",
    "h_struct_stride",
)


def validate(artifact):
    from tools.coverage import tint

    checker = tint.command()
    if not checker:
        return []
    return [
        run(command).to_json() for command in (("naga", artifact), (*checker, artifact))
    ]


def outcome(case, checks):
    """Require two independent decisions on the same shader, including locations for failures."""
    if not checks:
        return "unavailable"
    if not (
        case in AGGREGATES
        and isinstance(checks, list)
        and len(checks) == 2
        and all(
            isinstance(check, dict)
            and isinstance(check.get("command"), (list, tuple))
            and all(isinstance(arg, str) and arg.strip() for arg in check["command"])
            and isinstance(check.get("log"), str)
            for check in checks
        )
    ):
        return "harness-error"
    naga, tint = checks
    first, second = naga["command"], tint["command"]
    if not (
        len(first) == 2
        and first[0] == "naga"
        and PurePosixPath(first[1]).parts[-4:]
        == (case, "wgsl", "translated", "shader.wgsl")
        and len(second) == 4
        and PurePosixPath(second[0]).name == "node"
        and PurePosixPath(second[1]).parts[-4:]
        == ("tools", "coverage", "webgpu", "tint.mjs")
        and second[-1] == first[1]
    ):
        return "harness-error"
    for status in ("unavailable", "timeout"):
        if any(check.get("status") == status for check in checks):
            return status
    if not all(type(check.get("returncode")) is int for check in checks):
        return "harness-error"
    if all(
        check.get("status") == "accepted"
        and check["returncode"] == 0
        and "error:" not in check["log"]
        for check in checks
    ):
        return "compiled-only"
    location = re.escape(first[1]) + r":[1-9]\d*:[1-9]\d*"
    if (
        all(check.get("status") == "rejected" for check in checks)
        and naga["returncode"] in (1, 255)
        and tint["returncode"] == 1
        and "error:" in naga["log"]
        and re.search(location, naga["log"])
        and re.search("^" + location + ": error: ", tint["log"], re.MULTILINE)
    ):
        return "invalid"
    return "harness-error"
