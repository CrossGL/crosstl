"""Compile both originals of the SDK reduction and their unchanged OpenCL C outputs."""

import argparse
import hashlib
import json
import os
import traceback
from pathlib import Path, PurePosixPath

from . import opencl, validators
from .process import require_artifact, run

_SDK = "demos/open-source-porting/cases/opencl-sdk-reduce/crosstl-out"
INPUTS = {
    f"{_SDK}/directx/reduce.hlsl": "hlsl",
    f"{_SDK}/opengl/reduce.glsl": "glsl",
}
REPORT = "fixture-compilers.json"
_CONTROL = """int load(__local const int values[1024], uint i) { return values[i]; }
__kernel void probe(__global int* dst) {
    __local int values[1024];
    values[0] = 1;
    barrier(CLK_LOCAL_MEM_FENCE);
    dst[0] = load(values, 0);
}
"""
_CONTROL_SHA = hashlib.sha256(_CONTROL.encode()).hexdigest()


def _native(source, language, binary):
    if language == "hlsl":
        checks, _ = validators.validate(source, "hlsl", binary, "CSMain")
        return checks
    build = require_artifact(
        run(["glslangValidator", "-G", "-S", "comp", source, "-o", binary]), binary
    )
    if build.status != "accepted":
        return [build]
    return [build, run(["spirv-val", "--target-env", "opengl4.5", binary])]


def _accepted(checks, source, language, binary):
    if not (isinstance(checks, list) and len(checks) == 2):
        return False
    commands = []
    for check in checks:
        if not (
            isinstance(check, dict)
            and check.get("status") == "accepted"
            and type(check.get("returncode")) is int
            and check["returncode"] == 0
            and isinstance(check.get("log"), str)
            and "error:" not in check["log"].lower()
        ):
            return False
        cmd = check.get("command")
        if not (
            isinstance(cmd, (list, tuple))
            and cmd
            and all(isinstance(arg, str) for arg in cmd)
        ):
            return False
        commands.append(list(cmd))
    if language == "hlsl":
        dxc = commands[0][0]
        return PurePosixPath(dxc).name == "dxc" and commands == [
            [
                dxc,
                source,
                "-T",
                "cs_6_6",
                "-E",
                "CSMain",
                "-HV",
                "2021",
                "-Fo",
                binary,
                "-Gis",
            ],
            [dxc, "-dumpbin", binary],
        ]
    return commands == [
        ["glslangValidator", "-G", "-S", "comp", source, "-o", binary],
        ["spirv-val", "--target-env", "opengl4.5", binary],
    ]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _paths(folder, language):
    case = f"sdk-reduce-{language}"
    root = folder / case
    binary = root / ("source.dxil" if language == "hlsl" else "source.spv")
    return case, binary, root / "opencl" / "translated" / "shader.cl"


def verified(folder, source, row):
    """Require the recorded invocations to refer to this exact shader and source binary."""
    language = INPUTS[source]
    case, binary, artifact = _paths(folder, language)
    if row.get("source") != source or row.get("target") != "opencl":
        return False
    checks = row.get("validation")
    outcome = opencl.compiler_outcome(case, checks, _CONTROL_SHA)
    if outcome not in ("invalid", "compiled-only") or outcome != row.get("outcome"):
        return False
    # The uploaded directory has moved. Never open a path read from the report.
    original = PurePosixPath(checks[-1]["command"][-1])
    if not original.is_absolute() or ".." in original.parts:
        return False
    expected_binary = str(original.parents[2] / binary.name)
    if not _accepted(row.get("reference"), source, language, expected_binary):
        return False
    try:
        return (
            all(p.is_file() and p.resolve() == p.absolute() for p in (binary, artifact))
            and binary.stat().st_size >= 20
            and binary.stat().st_size % 4 == 0
            and digest(binary) == row.get("binarySHA256")
            and artifact.stat().st_size > 0
            and digest(artifact) == row.get("artifactSHA256")
            and (
                validators.dxil_is_signed(binary)
                if language == "hlsl"
                else binary.read_bytes().startswith(b"\x03\x02\x23\x07")
            )
        )
    except (OSError, RuntimeError):
        return False


def measure(folder, source):
    import crosstl

    language = INPUTS[source]
    case, binary, artifact = _paths(folder, language)
    artifact.parent.mkdir(parents=True)
    row = {"source": source, "sourceSHA256": digest(Path(source)), "target": "opencl"}
    native = _native(source, language, binary)
    row["reference"] = [step.to_json() for step in native]
    if not _accepted(row["reference"], source, language, str(binary)):
        return row
    row["binarySHA256"] = digest(binary)
    artifact.write_bytes(crosstl.translate(source, backend="opencl").encode("utf-8"))
    row["artifactSHA256"] = digest(artifact)
    row["validation"] = opencl.validate(artifact, control_source=_CONTROL)
    row["outcome"] = opencl.compiler_outcome(case, row["validation"], _CONTROL_SHA)
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args(argv).folder.resolve()
    folder.mkdir(parents=True)
    rows = []
    complete = True
    for source in INPUTS:
        try:
            row = measure(folder, source)
            rows.append(row)
            print(source, row.get("outcome", "no verified reference"))
            if row.get("outcome") == "invalid":
                print(opencl.located_error(row["validation"][-1]))
            complete &= verified(folder, source, row)
        except Exception:
            traceback.print_exc()
            complete = False
    report = {"commit": os.environ.get("GITHUB_SHA", ""), "checks": rows}
    (folder / REPORT).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Compiler records saved to {folder / REPORT}")
    # A demonstrated rejection goes to the tracker. A missing check fails the job.
    return int(not complete)


if __name__ == "__main__":
    raise SystemExit(main())
