"""A translated typed load must match an independently verified HLSL source twice."""

import os
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tests.conformance import runner
from tools.coverage import execution, hlsl_texels, lowering, probes
from tools.coverage import runner as coverage_runner
from tools.coverage import validators
from tools.coverage.model import PAIR, Result

from .test_execution_rounding import module

HOST = "vulkan-lavapipe"
LOAD = Result(hlsl_texels.LOAD, "input", "supported")
RW_LOAD = replace(LOAD, feature=hlsl_texels.RW_LOAD)


def test_only_the_checked_compiled_buffer_views_use_the_second_dispatch():
    for row in (LOAD, RW_LOAD):
        assert hlsl_texels.typed_views(row, HOST)
        assert hlsl_texels.typed_views(replace(row, direction="output"), HOST)
        assert not hlsl_texels.typed_views(row, "d3d12-warp")
        for target in ("rust", "wgsl", "glsl", "gles", "opencl", "spirv"):
            pair = replace(row, direction=PAIR, into=target)
            assert hlsl_texels.typed_views(pair, HOST) == (
                target == "rust" or (row == RW_LOAD and target in {"glsl", "gles"})
            )
        for altered in (
            replace(row, reference="hlsl"),
            replace(row, storage_offset=1),
            replace(row, storage_format="r32f"),
            replace(row, partner_target="target"),
            replace(row, feature=replace(row.feature, language="slang")),
            replace(row, feature=replace(row.feature, signature=None)),
            replace(row, feature=replace(row.feature, stage="fragment")),
            replace(row, feature=replace(row.feature, group="Texture1D")),
        ):
            assert not hlsl_texels.typed_views(altered, HOST)


def _words(indices):
    # Independent of the host's resource upload and the production oracle.
    texels = np.array([((i * 7) % 61) / 8 + 1 / 16 for i in range(256)], np.float32)
    words = np.full(1024, execution._UNWRITTEN, np.uint32)
    words[:256] = texels.reshape(64, 4)[indices[:64]].ravel().view(np.uint32)
    return words


def test_original_indices_and_extra_permutation_require_distinct_receipts():
    indices = execution.inputs("iin")
    original = indices.copy()
    row = replace(RW_LOAD, sources=("native", "translated"))

    def references(data, names=("iin",), shader="DXC module"):
        return hlsl_texels.readbacks(
            row, names, data, 64, 16, execution._UNWRITTEN, shader
        )

    first, ((extra,), second) = references((indices,))
    np.testing.assert_array_equal(indices, original)
    np.testing.assert_array_equal(extra[:64], [(17 * i + 11) % 64 for i in range(64)])
    np.testing.assert_array_equal(extra[64:], indices[64:])
    assert len(set(extra[:64])) == 64
    for values, reference in ((original, first), (extra, second)):
        np.testing.assert_array_equal(reference[0], _words(values))
    assert first[3] != second[3]
    assert first[3] != references((indices,), shader="other")[0][3]
    assert not references((indices,), ("uin",))
    assert not references((indices, indices))
    for damaged in (
        indices[:63],
        indices.view(np.uint32),
        indices[:, None],
        indices - 16,
        indices + 64,
    ):
        assert references((damaged,)) is None


def _run(monkeypatch, tmp_path, fault=""):
    source = probes.build(hlsl_texels.LOAD, "hlsl").source
    row = replace(LOAD, sources=(source, source))
    text = 'OpEntryPoint GLCompute %main "main"\n' + module("%v4float")
    monkeypatch.setattr(execution, "as_spirv", lambda *a, **k: text)
    monkeypatch.setattr(hlsl_texels, "layout_error", lambda *a, **k: "")
    submitted = []

    def simulate(cases, *args, **kwargs):
        result = []
        for case in cases:
            extra = case.id.startswith("texels-")
            translated = case.id.endswith("-translated")
            (values,) = case.inputs
            submitted.append((case.src, case.slots, values.copy()))
            words = _words(values)
            if fault == "both" or (fault == "mask" and translated):
                words = _words(values & 15)
            if translated and fault == "original" and not extra:
                words[1] ^= 1
            if translated and extra and fault in ("last", "padding"):
                words[255 if fault == "last" else -1] ^= 1
            if extra and fault == "both-padding":
                words[-1] ^= 1
            matched, comparison = case.check(case.inputs, words)
            assembly = runner.digest(case.src.read_bytes())
            record = dict(
                case=case.id,
                runtime=HOST,
                outcome="preserved" if matched else "diverged",
                numericalMatch=matched,
                comparison=comparison,
                inputUnchanged=True,
                outputGuardIntact=True,
                execution=dict(status="executed", runtime=HOST, device="same"),
                sourceSHA256=assembly,
                artifactSHA256=assembly,
                inputSHA256=runner.digest(values.tobytes()),
            )
            if extra and translated:
                if fault == "missing":
                    continue
                if fault == "duplicate":
                    result.append(record)
                if fault in ("sourceSHA256", "artifactSHA256", "inputSHA256"):
                    record[fault] = "0" * 64
                if fault == "other":
                    record["execution"]["device"] = "other"
                if fault == "guard":
                    record["outputGuardIntact"] = False
                if fault == "compile":
                    record.pop("execution")
                if fault == "rejected":
                    record["outcome"] = "driver-rejected"
            if translated and fault == "other-target":
                record["execution"]["device"] = "other"
            result.append(record)
        return result

    monkeypatch.setattr(runner, "run_suite", simulate)
    selected = {"spirv": [(SimpleNamespace(id=HOST), None)]}
    results, skipped = execution._execute("hlsl", [(0, row)], selected, tmp_path, True)
    assert not skipped and len(submitted) == 4
    for first, extra in zip(submitted[::2], submitted[1::2]):
        assert first[:2] == extra[:2]
        np.testing.assert_array_equal(first[2], execution.inputs("iin"))
        assert len(set(extra[2][:64])) == 64
    *fields, floating = results[0]
    return execution._judge(row, *fields, 0, floating=floating)


@pytest.mark.parametrize(
    "fault", ["", "original", "mask", "last", "padding", "rejected"]
)
def test_original_and_extra_results_are_both_required(monkeypatch, tmp_path, fault):
    row = _run(monkeypatch, tmp_path, fault)
    assert row.runtime == HOST
    assert row.outcome == ("wrong" if fault else "supported")
    if fault == "mask":
        assert "192 output words differ" in row.detail and "every texel" in row.detail
    if fault in ("original", "last", "padding"):
        word = {"original": 1, "last": 1279, "padding": 2047}[fault]
        assert f"word {word}," in row.detail


@pytest.mark.parametrize(
    "fault",
    [
        "both",
        "both-padding",
        "missing",
        "duplicate",
        "other",
        "other-target",
        "guard",
        "compile",
        "sourceSHA256",
        "artifactSHA256",
        "inputSHA256",
    ],
)
def test_no_credit_for_shared_damage_or_incomplete_evidence(
    monkeypatch, tmp_path, fault
):
    row = _run(monkeypatch, tmp_path, fault)
    assert row.outcome == "supported" and not row.runtime and row.unrun
    if fault.startswith("both"):
        assert "native probe diverged" in row.unrun and ", reference " in row.unrun


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="requires native conformance runtimes",
)
def test_read_every_typed_texel_on_lavapipe():
    from tests.conformance.runtimes import provision

    if not lowering.can_lower("hlsl") or not all(
        validators.command(tool) for tool in ("spirv-as", "spirv-val")
    ):
        pytest.skip("needs DXC and SPIR-V Tools")
    runtime = provision(HOST)
    if not runtime.available:
        pytest.skip(runtime.reason)
    jobs = []
    for feature in (hlsl_texels.LOAD, hlsl_texels.RW_LOAD):
        for generate in (coverage_runner.run_input, coverage_runner.run_output):
            row = generate(feature, "hlsl")
            assert row.outcome == "supported" and len(row.sources) == 2
            native, target = row.sources
            masked = target.replace("obj.Load(a0)", "obj.Load(a0 & 15)").replace(
                "obj[a0]", "obj[a0 & 15]"
            )
            damaged = native.replace("obj.Load(a0)", "obj.Load(a0 & 15)")
            assert masked != target and damaged != native
            narrow = target.replace("Buffer<float4> obj", "Buffer<float> obj")
            moved = (
                target.replace("register(t4)", "register(t11)")
                .replace("register(u8)", "register(u11)")
                .replace("register(t2)", "register(t11)")
                .replace("register(u2)", "register(u11)")
            )
            assert narrow != target and moved != target
            jobs.extend(
                [
                    row,
                    replace(row, sources=(native, masked)),
                    replace(row, sources=(damaged, masked)),
                    replace(row, sources=(native, narrow)),
                    replace(row, sources=(native, moved)),
                ]
            )
    results, used = execution.run(jobs, runtimes=HOST, workers=1)
    assert used == [HOST] and len(results) == 20
    for start in range(0, len(results), 5):
        same, lost, both, narrow, moved = results[start : start + 5]
        assert (same.outcome, same.runtime) == ("supported", HOST), same
        assert (lost.outcome, lost.runtime) == ("wrong", HOST), lost
        assert "192 output words differ" in lost.detail and "word 1028," in lost.detail
        assert both.outcome == "supported" and not both.runtime
        assert "native probe diverged" in both.unrun and "at word 4," in both.unrun
        # An unverified target profile may still fail the original comparison.
        # If it passes, the missing full-address dispatch prevents credit.
        assert (narrow.outcome, narrow.runtime) == ("wrong", HOST), narrow
        assert "every texel" not in narrow.detail
        assert not moved.runtime and hlsl_texels.PARTIAL in moved.unrun
