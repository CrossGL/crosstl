"""Only compiler-backed OpenCL C findings are eligible. No device run is inferred."""

import json
from pathlib import Path

import pytest

from . import opencl, runner
from .process import CommandResult

ARGS = ["--targets", "opencl", "--runtimes", "none", "--cases", "m_half_round"]


def test_opencl_source_profiles_match_the_apple_readbacks():
    for name, count in opencl.HALF_CASES.items():
        case = runner.BY_ID[name]
        assert case.lang == "metal" and case.group == 64
        assert case.out_count == count and case.readings == {"spec": True}


@pytest.mark.parametrize(
    "extra",
    [
        ["--runtimes", "available"],
        ["--targets", "opencl,wgsl"],
        ["--configs", "relaxed"],
        ["--reference"],
        ["--heldout-per-family", "1"],
        ["--cases", "m_uchar_wrap"],
        ["--baseline", "board.json"],
    ],
)
def test_opencl_is_a_bounded_compile_only_profile(tmp_path, extra):
    assert "opencl" not in runner.TARGETS
    with pytest.raises(SystemExit) as exc:
        runner.main([*ARGS, *extra, "--output", str(tmp_path / "translated")])
    assert exc.value.code == 2
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "control, shader, expected",
    [
        ("unavailable", None, "unavailable"),
        ("rejected", None, "harness-error"),
        ("timeout", None, "timeout"),
        ("accepted", "timeout", "timeout"),
        ("accepted", "accepted", "compiled-only"),
        ("accepted", "rejected", "invalid"),
    ],
)
def test_opencl_checks_half_capability_before_compiling_the_exact_output(
    tmp_path, monkeypatch, control, shader, expected
):
    source = b"float round_trip(float value) { return (float)(half)value; }"
    checked = []

    def translated(job, *args):
        assert (job["language"], job["target"]) == ("metal", "opencl")
        assert job["source_options"] == {"threadgroup_size": [64, 1, 1]}
        Path(job["artifact"]).write_bytes(source)
        return {"status": "translated"}

    def check(command, *, input=None):
        assert command[:5] == ("clang-18", "-x", "cl", "-cl-std=CL3.0", "-target")
        assert command[5] == "spir64" and command[-2] == "-fsyntax-only"
        checked.append(command)
        if input is not None:
            assert command[-1] == "-"
            assert "#ifndef cl_khr_fp16" in input
            assert "#pragma OPENCL EXTENSION cl_khr_fp16 : enable" in input
            status = control
        else:
            assert checked[0][:-1] == command[:-1]
            assert Path(command[-1]).read_bytes() == source
            status = shader
        log = (
            f"{command[-1]}:1:46: error: unsupported cast"
            if status == "rejected"
            else ""
        )
        return CommandResult(command, status, int(status != "accepted"), log)

    monkeypatch.setattr(runner, "isolated", translated)
    monkeypatch.setattr(opencl, "run", check)
    out = tmp_path / "translated"
    assert runner.main([*ARGS, "--output", str(out)]) == int(
        expected not in {"compiled-only", "invalid"}
    )
    row = json.loads((out / "results.jsonl").read_text())
    assert len(checked) == (1 if shader is None else 2)
    assert row["artifactSHA256"] == runner.digest(source)
    assert row["outcome"] == expected and row["runtime"].startswith("compile-only@")
    assert "execution" not in row and "outputSHA256" not in row
