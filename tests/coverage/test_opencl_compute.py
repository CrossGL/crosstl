"""OpenCL C row execution requires an observable reference with a known buffer layout."""

import json
import os
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution
from tools.coverage import opencl_compute as host
from tools.coverage.model import Feature, Result

WRITE = "outp[i] = iin[i] + 1;"
SOURCE = """__kernel __attribute__((reqd_work_group_size(1, 1, 1))) void probe(__global int* iin, __global int* outp) {
    uint i = get_global_id(0);
    outp[i] = iin[i] + 1;
}
"""


def pair(native=SOURCE, output=SOURCE, direction="output"):
    return Result(
        Feature("opencl", "operator", "integer-arithmetic", None),
        direction,
        "supported",
        sources=(native, output),
    )


@pytest.mark.parametrize(
    "source",
    [
        SOURCE.replace("1, 1, 1", "2, 1, 1"),
        SOURCE.replace("get_global_id(0)", "get_global_id(0) * 2"),
        SOURCE.replace(WRITE, "i += 1u; " + WRITE),
        SOURCE.replace(WRITE, "++i; " + WRITE),
        SOURCE.replace("__global", "__constant"),
        SOURCE.replace("int*", "int4*"),
        SOURCE.replace("iin", "unknown"),
        SOURCE.replace("iin[i]", "iin[i + 9u]"),
        SOURCE.replace("outp[i]", "outp[i + 1u]"),
        SOURCE.replace(WRITE, "barrier(CLK_LOCAL_MEM_FENCE); outp[i] = 0;"),
        SOURCE.replace(WRITE, "outp[i] = 0;"),
        SOURCE.replace("outp)", "outp, read_only image2d_t tex)"),
    ],
)
def test_leave_unknown_resources_and_unobserved_work_unmeasured(source):
    assert not execution.executable(pair(source, source))
    assert not execution.executable(pair(source, SOURCE))


@pytest.mark.parametrize("remaining", ["", "    int x = iin[i] + 1;\n"])
def test_a_missing_store_only_disqualifies_the_native_reference(remaining):
    dropped = SOURCE.replace(f"    {WRITE}\n", remaining)
    assert execution.executable(pair(output=dropped))
    assert not execution.executable(pair(native=dropped))
    assert not execution.executable(
        pair(output=dropped.replace(", __global int* outp", ""))
    )


@pytest.mark.parametrize(
    "body", ["int x = iin[i + 9u];", "outp[i + 1u] = iin[i];", "barrier(0);"]
)
def test_a_dropped_store_does_not_bypass_the_translation_bounds(body):
    assert not execution.executable(pair(output=SOURCE.replace(WRITE, body)))


def test_dispatch_selection_does_not_leak_onto_other_runtimes_or_pairs(monkeypatch):
    case = pair()
    assert execution.executable(case)
    assert not execution.executable(replace(case, outcome="refused"))
    assert not execution.executable(
        replace(case, feature=replace(case.feature, stage="fragment"))
    )
    monkeypatch.setattr(
        host, "run", lambda *args: pytest.fail("unexpected OpenCL execution")
    )
    results, used = execution.run([case], runtimes="vulkan-lavapipe")
    assert not results[0].runtime and not used
    results, used = execution.run([replace(case, into="metal")], runtimes=host.RUNTIME)
    assert not results[0].runtime and not used


@pytest.mark.parametrize(
    "verdict", [{}, {"matched": False}, {"unrun": "native probe failed"}]
)
def test_a_missing_result_never_proves_an_execution(verdict):
    checked = host._judge(pair(), verdict)
    assert checked.unrun and checked.outcome == "supported" and not checked.runtime


def test_runtime_failure_is_distinct_from_a_mismatch():
    result = host._judge(pair(), {"failure": "timeout"})
    assert not result.runtime and result.outcome == "supported"
    assert result.runtime_failures == {host.RUNTIME: "timeout"}
    assert "timeout" in result.unrun


def test_math_inputs_are_in_the_domain_of_the_chosen_overload():
    assert (host._input("acosh", "math", "fin") >= 1).all()
    assert (host._input("rootn", "math", "iin") > 0).all()
    mix = host._input("mix", "common", "fin")
    assert ((mix > 0) & (mix < 1)).all()
    assert (np.diff(host._input("smoothstep", "common", "fin")) > 0).all()
    assert (host._input("convert_uint", "explicit-conversions", "fin") >= 0).all()
    np.testing.assert_array_equal(
        host._input("abs", "integer", "iin"), execution.inputs("iin")
    )


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL and PoCL"
)
def test_pocl_high_bit_tie_detects_an_exclusive_comparison(monkeypatch):
    from .test_comparison_readbacks import _check_high_bit_tie

    _check_high_bit_tie(monkeypatch, "opencl", host)


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL and PoCL"
)
def test_pocl_vector_comparison_detects_swapped_components(monkeypatch):
    from .test_comparison_readbacks import _check_vector_comparison

    _check_vector_comparison(monkeypatch, "opencl", host)


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL and PoCL"
)
def test_pocl_vector_conversion_checks_the_entire_unsigned_result(monkeypatch):
    from .test_comparison_readbacks import _check_vector_conversion

    _check_vector_conversion(monkeypatch, "opencl", host)


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL and PoCL"
)
def test_pocl_vector_truncation_detects_changes_hidden_by_the_sum(monkeypatch):
    from .test_comparison_readbacks import _check_vector_truncation

    _check_vector_truncation(monkeypatch, "opencl", host)


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL and PoCL"
)
def test_direct_worker_does_not_load_the_full_execution_engine(tmp_path):
    request = tmp_path / "jobs.json"
    answers = tmp_path / "answers.jsonl"
    request.write_text(json.dumps([[0, "integer-arithmetic", "", [SOURCE, SOURCE]]]))
    # A fresh worker can check both kernels without importing the graphics hosts.
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from tools.coverage import opencl_compute\n"
        "opencl_compute._serve(Path(sys.argv[1]), Path(sys.argv[2]))\n"
        "assert 'tools.coverage.execution' not in sys.modules\n"
    )
    subprocess.run(
        [sys.executable, "-c", script, request, answers], check=True, timeout=35
    )
    assert [json.loads(line) for line in answers.read_text().splitlines()] == [
        [0, {"unrun": "native probe interrupted"}],
        [0, {"started": True}],
        [0, {"matched": True}],
    ]


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL and PoCL"
)
def test_pocl_compares_outputs_and_protects_input_storage():
    different = SOURCE.replace("+ 1;", "+ 2;")
    partial = SOURCE.replace(WRITE, "if (i != 0u) " + WRITE)
    changed = SOURCE.replace(WRITE, WRITE + " iin[i] = 100;")
    # These two integer words look like NaNs if the harness treats them as floats.
    bits = SOURCE.replace("iin[i] + 1", "iin[i] | 2143289344")
    other = bits.replace("2143289344", "2143289376")
    items = [
        pair(),
        pair(output=different, direction="input"),
        pair(output=changed),
        pair(native=changed),
        pair(native=partial),
        pair(output=partial),
        pair(output=SOURCE.replace(f"    {WRITE}\n", "")),
        pair(bits, other),
        pair(output=SOURCE.replace("+ 1;", "+ missing;")),
        pair(native=SOURCE.replace("+ 1;", "+ missing;")),
        pair(),
    ]
    results, used = execution.run(items, runtimes=host.RUNTIME, workers=1)
    assert used == [host.RUNTIME]
    (
        good,
        bad,
        corrupt,
        spoiled,
        missing,
        incomplete,
        dropped,
        integer,
        rejected,
        invalid,
        last,
    ) = results
    assert good.runtime == host.RUNTIME and good.outcome == "supported"
    for case in bad, incomplete, dropped, integer:
        assert case.runtime == host.RUNTIME and case.outcome == "wrong", case
        assert execution.failure(case.detail) == execution.DIVERGED
    assert f"{execution.THREADS} output words differ" in dropped.detail
    assert "word 0" in bad.detail and "word 0" in integer.detail
    assert corrupt.outcome == "wrong"
    assert execution.failure(corrupt.detail) == execution._BROKEN["memory-corruption"]
    assert (
        rejected.outcome == "wrong"
        and execution.failure(rejected.detail) == execution.REJECTED
    )
    assert last.runtime == host.RUNTIME and last.outcome == "supported"
    for case in spoiled, missing, invalid:
        assert case.outcome == "supported" and not case.runtime and case.unrun


@pytest.mark.parametrize("timed_out", [True, False])
def test_interrupted_worker_only_attributes_started_translations(
    monkeypatch, tmp_path, timed_out
):
    attempts = []

    def interrupt(*args, **kwargs):
        attempts.append(json.loads((tmp_path / "worker" / "jobs.json").read_text()))
        if len(attempts) == 2:
            (tmp_path / "worker" / "answers.jsonl").write_text(
                '[3, {"started": true}]\n[3, {"matched": true}]\n'
            )
            return
        (tmp_path / "worker" / "answers.jsonl").write_text(
            '[1, {"started": true}]\n[1, {"matched": true}]\n[2, {"started": true}]\n[2, {"mat'
        )
        if timed_out:
            raise host.subprocess.TimeoutExpired(["worker"], 10)

    monkeypatch.setattr(host.subprocess, "run", interrupt)
    verdicts = host._batch((tmp_path / "worker", [[1], [2], [3]]))
    assert verdicts[1] == {"matched": True}
    assert verdicts[2] == {"failure": "timeout" if timed_out else "runtime-error"}
    assert attempts == [[[1], [2], [3]], [[3]]]
    assert verdicts[3] == {"matched": True}
    assert not host._judge(pair(), {}).runtime_failures


def test_unavailable_opencl_driver_is_not_a_shader_error(monkeypatch, tmp_path):
    def unavailable():
        raise RuntimeError("no OpenCL ICD")

    monkeypatch.setattr(host, "_device", unavailable)
    request, answers = tmp_path / "input.json", tmp_path / "answers.jsonl"
    request.write_text(json.dumps([[3, "one", "math", [SOURCE, SOURCE]]]))
    host._serve(request, answers)
    index, verdict = json.loads(answers.read_text())
    assert index == 3 and verdict == {"unrun": "no OpenCL ICD"}


@pytest.mark.parametrize(
    "output", ["", "corrupt]", "[1, null]", "[{}, {}]", '[4, {"matched": true}]']
)
def test_unusable_output_stops_retrying_without_runtime_credit(
    monkeypatch, tmp_path, output
):
    def interrupt(*args, **kwargs):
        (tmp_path / "worker" / "answers.jsonl").write_text(output)

    monkeypatch.setattr(host.subprocess, "run", interrupt)
    assert host._batch((tmp_path / "worker", [[1]])) == {}


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL and PoCL"
)
def test_dispatch_detects_a_write_just_beyond_the_output():
    device = host._device()
    assert device is not None
    inputs = [host._input("abs", "integer", "iin")]
    sentinel = np.full(
        execution.THREADS + host._GUARD_WORDS, execution._UNWRITTEN, np.uint32
    )
    just_past_end = SOURCE.replace("outp[i]", "outp[i + 1]")
    assert host._dispatch(device, just_past_end, inputs, sentinel) is None


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL and PoCL"
)
def test_only_the_expected_conditional_writes_count():
    source = SOURCE.replace(
        "__global int* iin, __global int* outp",
        "__global float* fin, __global int* iin, __global float* outp",
    ).replace(
        WRITE,
        """
    if (iin[i] > 0 && fin[i] / (float)iin[i] > 1.0f) {
        outp[i] = 1.0f;
    } else if (iin[i] < 0 || fin[i] < 0.0f) {
        outp[i] = 2.0f;
    }""",
    )
    extra = source.replace("    if (iin[i]", "    outp[i] = 0.0f; if (iin[i]")
    feature = replace(pair().feature, name="short-circuit-logic")
    items = [
        replace(pair(a, b), feature=feature)
        for a, b in ((source, source), (source, extra), (extra, extra))
    ]
    (correct, wrong, invalid), _ = execution.run(
        items, runtimes=host.RUNTIME, workers=1
    )
    assert correct.runtime == host.RUNTIME and correct.outcome == "supported"
    assert wrong.runtime == host.RUNTIME and wrong.outcome == "wrong"
    assert "word 3" in wrong.detail
    assert invalid.unrun and not invalid.runtime
