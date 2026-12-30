"""A storage helper must update the calling invocation's element on both devices."""

import os
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tools.coverage import execution, gles_from_opencl
from tools.coverage import gles_opencl_calls as calls
from tools.coverage import opencl_from_gles, pairs, probes, validators
from tools.coverage.model import DirectCompute, Feature, Result

ROUTES = (("gles", "opencl"), ("opencl", "gles"))


def _features(source, target):
    for name, group in calls.GROUPS.items():
        feature = Feature(source, calls.category(name), name, None, group=group)
        yield feature, replace(feature, language=target)


@pytest.mark.parametrize("source,target", ROUTES)
def test_helper_calls_require_both_layouts_and_complete_lanes(source, target):
    host = execution.DIRECT_PAIRS[source, target]
    for feature, partner in _features(source, target):
        name = feature.name
        assert host.matches(feature, partner)
        for changed in (
            replace(partner, group=""),
            replace(partner, stage="vertex"),
            replace(partner, category="function"),
        ):
            assert not host.matches(feature, changed)
            assert not host.matches(replace(changed, language=source), changed)
        raw = probes.build(feature, source).source
        template = probes.build(partner, target).source
        prepared = DirectCompute(feature, raw, target_templates=(template, ""))
        row = Result(
            feature,
            "pair",
            "supported",
            sources=(raw, "other"),
            into=target,
            direct=prepared,
        )
        assert host.accepts(row)
        assert not host.accepts(replace(row, sources=(raw + "\n", "other")))
        assert not calls.safe(raw, name, source, None, native=True)
        assert not calls.safe(raw + "\n", name, source, raw, native=True)
        data, expected = calls.samples(name)
        assert len(data) == len(set(expected)) == len(expected) == 64
        if name == "compute":
            assert expected[0] == 0x80000000 and 0 in expected
        words = expected.tolist()

        def valid():
            if source == "gles":
                return not host._unverified(row, {"words": words, "version": "ES"})
            return host._expected(feature, words)

        assert valid()
        for index in (0, 63):
            words[index] ^= 1
            assert not valid()
            words[index] ^= 1
        words.pop()
        assert not valid()


@pytest.mark.parametrize("flag", [None, False])
def test_generic_pointer_needs_the_device_feature(monkeypatch, flag):
    # Start with the registered OpenCL template, using a generic parameter
    # instead of a qualified global pointer. No PoCL installation is needed.
    name = "buffer-element-argument"
    feature = Feature("opencl", "resource", name, None, group=calls.GROUPS[name])
    template = probes.build(feature, "opencl").source
    source = opencl_from_gles._HEADER + template.replace(
        "__global float* x,", "float* x,"
    )
    assert calls.safe(source, name, "opencl", template)
    assert not calls.safe(
        source.replace("&outp[i]", "(&outp)[i]"), name, "opencl", template
    )
    job = {"translation": source, "inputs": ["iin"], "template": template}
    monkeypatch.setitem(sys.modules, "pyopencl", SimpleNamespace())
    device = SimpleNamespace()
    if flag is not None:
        device.generic_address_space_support = flag
    record = opencl_from_gles.dispatch(
        SimpleNamespace(device=device),
        job,
        name,
        lambda: pytest.fail("unguarded kernel launch"),
    )
    assert set(record) == {"unrun"} and "generic address" in record["unrun"]


def _cases(row):
    source, target = row.sources
    name = row.feature.name
    es = row.into == "gles"

    def changed(text):
        assert text != target
        return replace(row, sources=(source, text))

    yield row, ""
    if name == "compute":
        out, operand = ("outp", "fin") if es else ("b1", "b0")
        store = f"{out}[i] = {operand}[i];"
        wrong = target.replace(store, f"{out}[i] = 0.0f;")
        faulty = source.replace("outp[i] = fin[i];", "outp[i] = 0.0f;")
        yield changed(wrong), "Word 0: expected 0x80000000, got 0x00000000"
        # Change only the sign of the lone negative zero.
        positive = f"{out}[i] = {operand}[i] == 0.0f ? 0.0f : {operand}[i];"
        yield (
            changed(target.replace(store, positive)),
            "Word 0: expected 0x80000000, got 0x00000000",
        )
        yield changed(target.replace(store, "")), "Word 0:"
        guard = execution._BROKEN["memory-corruption"]
        yield changed(target.replace(f"{out}[i]", f"{out}[i + 1u]")), guard
        yield changed(target.replace(store, store + f" {operand}[i] = 0.0f;")), guard
        yield changed(target.replace(f"{operand}[i]", f"{operand}[i+1u]")), "unverified"
    else:
        wrong = target.replace("2.0", "3.0")
        faulty = source.replace("2.0", "3.0")
        yield changed(wrong), "Word 0:"
        if name == "invocation-id-in-helper":
            unsafe = (
                target.replace("gl_GlobalInvocationID.x", "gl_GlobalInvocationID.y")
                if es
                else target.replace("get_global_id(0)", "get_global_id(1)")
            )
        elif name == "buffer-in-helper":
            unsafe = (
                target.replace("int(0)", "int(1)")
                if es
                else target.replace("b0[j]", "b0[j+1]")
            )
        else:
            last = "grow_glsl_x_outp_float_2(3, int(i));" if es else "grow(&b1[i], 3);"
            yield changed(target.replace(last, "")), "Word 0:"
            unsafe = (
                target.replace("int(i)", "int(i+1u)")
                if es
                else target.replace("&b1[i]", "(&b1)[i]")
            )
        yield changed(unsafe), "unverified"
    if es:
        yield changed(target.replace("binding = 1", "binding = 3")), execution.REBOUND
    # Even an identical computation on both devices earns no credit if
    # the native kernel differs from the independent definition.
    assert faulty != source
    yield (
        replace(
            row, direct=replace(row.direct, source=faulty), sources=(faulty, wrong)
        ),
        "native",
    )


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PoCL and llvmpipe"
)
def test_lane_local_storage_helpers_on_both_devices():
    cases = []
    for source, target in ROUTES:
        for feature, partner in _features(source, target):
            raw = probes.build(feature, source)
            assert validators.validate(
                source, raw.source, "compute", raw.entry
            ).accepted
            row = pairs.run_pair(feature, source, target, partner)
            assert execution.executable(row) and row.sources[0] == raw.source
            assert row.direct.target_templates == (
                probes.build(partner, target).source,
                "",
            )
            assert not row.direct.companion
            cases.extend(_cases(row))
    devices = gles_from_opencl.DEVICES
    results, used = execution.run([row for row, _ in cases], ",".join(devices))
    assert len(results) == len(cases) and set(used) == set(devices)
    for result, (row, marker) in zip(results, cases):
        assert result.sources == row.sources
        if marker in {"unverified", "native"}:
            assert not result.runtime and marker in result.unrun, result
        else:
            route = devices if row.into == "gles" else devices[::-1]
            assert result.runtime == "-to-".join(route), result
            if marker:
                assert result.outcome == "wrong" and marker in result.detail, result
            else:
                assert result.outcome == "supported", result
