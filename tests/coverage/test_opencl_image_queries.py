"""Read every word of the direct OpenCL C image metadata probes."""

import os
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tools.coverage import (
    execution,
    opencl_compute,
    opencl_image_queries,
    probes,
    runner,
)
from tools.coverage.features import opencl
from tools.coverage.model import Result

_HEADER = """
// OpenCL v2.0 s6.13.14 - Image read and write functions
int __ovld get_image_width(read_only image2d_t);
int __ovld get_image_height(read_only image2d_t);
int __ovld get_image_depth(read_only image3d_t);
int2 __ovld get_image_dim(read_only image2d_t);
size_t __ovld get_image_array_size(read_only image1d_array_t);
int __ovld get_image_channel_data_type(read_only image2d_t);
int __ovld get_image_channel_order(read_only image2d_t);
"""
_FEATURES = {f.name: opencl.counterpart(f, set()) for f in opencl.parse(_HEADER)}


@pytest.mark.parametrize("name", sorted(_FEATURES))
def test_only_direct_queries_with_bounded_writes_can_run(name):
    f = _FEATURES[name]
    source = runner._row_probe(f, "opencl").source
    row = Result(f, "input", "supported", sources=(source, source))
    assert opencl_compute.accepts(row)
    for field, change in (
        ("language", "glsl"),
        ("category", "operator"),
        ("stage", "fragment"),
        ("target", "other"),
        ("signature", None),
        ("counterpart", None),
        ("crossgl", "other"),
        ("name", "get_image_num_samples"),
        ("group", "other"),
    ):
        assert not opencl_compute.accepts(
            replace(row, feature=replace(f, **{field: change}))
        )
    assert not opencl_compute.accepts(replace(row, into="other"))
    assert not opencl_compute.accepts(replace(row, reference="opencl"))
    assert not opencl_compute.accepts(replace(row, direction="pair"))
    for before, after in (
        ("read_only", "read_write"),
        ("image", "unknown"),
        ("* outp", "4* outp"),
        ("outp[i]", "outp[i+1]"),
        ("outp[i]", "i = 0; outp[i]"),
        ("outp[i]", "helper(); outp[i]"),
        ("1, 1, 1", "2, 1, 1"),
    ):
        changed = source.replace(before, after)
        assert changed != source
        for pair in ((changed, source), (source, changed)):
            assert not opencl_compute.accepts(replace(row, sources=pair))
    missing = "".join(line for line in source.splitlines(True) if "outp[i]" not in line)
    assert not opencl_compute.accepts(replace(row, sources=(missing, source)))
    assert opencl_compute.accepts(replace(row, sources=(source, missing)))


def test_only_the_direct_array_query_observes_both_words_of_size_t():
    feature = _FEATURES["get_image_array_size"]
    for lang, layout in (("opencl", "uint2* outp"), ("crossgl", "uvec2* outp")):
        direct = runner._row_probe(feature, lang).source
        assert layout in direct and "r >> 32" in direct
        assert layout not in probes.build(feature, lang).source
        other = replace(feature, group="other")
        assert runner._row_probe(other, lang) == probes.build(other, lang)
    raw = runner._row_probe(feature, "opencl").source
    single = probes.build(feature, "opencl").source
    for sources in ((raw, single), (single, raw), (single, single)):
        assert not opencl_compute.accepts(
            Result(feature, "input", "supported", sources=sources)
        )


def test_no_images_or_a_one_layer_substitute_cannot_start_a_comparison(monkeypatch):
    def image(context, flags, fmt, *, desc):
        assert desc.array_size == 3
        return SimpleNamespace(width=7, height=0, depth=0, array_size=1, format=fmt)

    cl = SimpleNamespace(
        Error=ValueError,
        Image=image,
        ImageDescriptor=SimpleNamespace,
        ImageFormat=lambda order, channel: SimpleNamespace(
            channel_order=order, channel_data_type=channel
        ),
        channel_type=SimpleNamespace(SIGNED_INT32=4313, UNORM_INT8=4306),
        channel_order=SimpleNamespace(R=4272, RGBA=4277),
        mem_flags=SimpleNamespace(READ_ONLY=4),
        mem_object_type=SimpleNamespace(IMAGE1D_ARRAY=4341),
    )
    monkeypatch.setitem(sys.modules, "pyopencl", cl)
    monkeypatch.setattr(
        opencl_compute, "_dispatch", lambda *a, **kw: pytest.fail("dispatched")
    )
    for supported in (False, True):
        queue = SimpleNamespace(
            device=SimpleNamespace(image_support=supported), context=None
        )
        verdict = opencl_compute._compare(
            queue,
            "get_image_array_size",
            "image-read-and-write",
            ("source", "target"),
            lambda: pytest.fail("a partial reference cannot implicate a translation"),
        )
        assert verdict == {"unrun": opencl_image_queries.UNAVAILABLE}


@pytest.mark.parametrize("leg", range(4))
@pytest.mark.parametrize("damage", ["guard", "short", "bit"])
def test_both_dispatches_must_be_complete_before_credit(monkeypatch, leg, damage):
    monkeypatch.setitem(sys.modules, "pyopencl", SimpleNamespace(Error=RuntimeError))
    n = execution.THREADS
    expected = np.repeat(np.array([7, 4], np.uint32), n)
    monkeypatch.setattr(opencl_image_queries, "prepare", lambda *_: ((7, 4), expected))
    seen = []
    started = []

    def launch(queue, source, inputs, initial, *, by_value):
        assert not inputs and len(initial) == n + opencl_compute._GUARD_WORDS
        assert np.all(initial == execution._UNWRITTEN)
        current = len(seen)
        seen.append((source, by_value))
        words = np.full(n, by_value, np.uint32)
        if current == leg:
            if damage == "guard":
                return None
            if damage == "short":
                return words[:-1]
            words[-1] ^= 1
        return words

    monkeypatch.setattr(opencl_compute, "_dispatch", launch)
    verdict = opencl_compute._compare(
        None,
        "get_image_width",
        "image-read-and-write",
        ("raw", "generated"),
        lambda: started.append(True),
    )
    source_fault = leg < 2
    assert seen == [("raw", 7), ("raw", 4)] + (
        [] if source_fault else [("generated", 7), ("generated", 4)]
    )
    assert started == ([] if source_fault else [True])
    key = "unrun" if source_fault or damage == "short" else "wrong"
    assert set(verdict) == {key}
    if damage == "bit":
        assert f"word {n-1+leg%2*n}" in verdict[key]


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires clang, PyOpenCL and PoCL",
)
def test_direct_queries_observe_both_images_and_each_component():
    assert len(_FEATURES) == 7
    rows = runner.run(
        [
            (f, side, "opencl")
            for f in _FEATURES.values()
            for side in ("input", "output")
        ],
        workers=1,
    )
    assert all(row.sources and row.outcome == "supported" for row in rows)

    def corrupt(src):
        # Keep all of the first dispatch and the first word of every result.
        assert src.count("outp[i] = ") == 1
        before, value = src.split("outp[i] = ")
        expression, end = value.split(";", 1)
        if "uint2* outp" in src:
            mask = "(uint2)(0u, (uint)(i == 63 && r == 5))"
        else:
            mask = "(int2)(0, i == 63 && r.y == 5)"
        return f"{before}outp[i] = {expression} ^ {mask};{end}"

    controls = []
    for row in rows:
        if row.direction == "output" and row.feature.name in (
            "get_image_dim",
            "get_image_array_size",
        ):
            ref, target = row.sources
            controls.append(replace(row, sources=(ref, corrupt(target))))
            controls.append(replace(row, sources=(corrupt(ref), target)))
    measured, devices = execution.run([*rows, *controls], "opencl-pocl", workers=1)
    assert devices == ["opencl-pocl"] and len(measured) == 18
    for row in measured[:-4]:
        assert row.outcome == "supported" and row.runtime == "opencl-pocl", row
    for bad, native in zip(measured[-4::2], measured[-3::2]):
        assert bad.outcome == "wrong" and bad.runtime == "opencl-pocl"
        assert "word 255" in bad.detail and "second dispatch" in bad.detail
        assert not native.runtime and native.outcome == "supported"
        assert (
            opencl_image_queries.MISMATCH in native.unrun and "word 255" in native.unrun
        )
