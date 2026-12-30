"""Device and boundary checks for the selected OpenCL image overloads."""

import os
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tools.coverage import executed, execution, opencl_compute
from tools.coverage import opencl_image_texels as texels
from tools.coverage import probes, runner
from tools.coverage.features import opencl
from tools.coverage.model import Result

_HEADER = """
// OpenCL v2.0 s6.13.14 - Image read and write functions
float4 __ovld read_imagef(read_only image2d_t, sampler_t, float2);
int4 __ovld read_imagei(read_only image2d_t, sampler_t, float2);
uint4 __ovld read_imageui(read_only image2d_t, sampler_t, float2);
void __ovld write_imagef(write_only image2d_t, int2, float4);
void __ovld write_imagei(write_only image2d_t, int2, int4);
void __ovld write_imageui(write_only image2d_t, int2, uint4);
"""
_FEATURES = {f.name: opencl.counterpart(f, set()) for f in opencl.parse(_HEADER)}


@pytest.mark.parametrize("name", sorted(_FEATURES))
def test_only_the_selected_overload_and_bounded_layout_run(name):
    f = _FEATURES[name]
    raw = probes.build(f, "opencl").source
    row = Result(f, "input", "supported", sources=(raw, raw))
    assert opencl_compute.accepts(row)
    for field, value in (
        ("signature", None),
        ("counterpart", None),
        ("extension", "cl_khr_fp16"),
        ("stage", "fragment"),
        ("crossgl", ""),
        ("name", "read_imageh"),
        ("language", "glsl"),
        ("category", "operator"),
        ("group", "other"),
    ):
        changed = replace(f, **{field: value})
        assert not opencl_compute.accepts(replace(row, feature=changed))
    for changes in (
        {"into": "spirv"},
        {"reference": "glsl"},
        {"direction": "pair"},
        {"storage_format": "rgba32f"},
    ):
        assert not opencl_compute.accepts(replace(row, **changes))

    invalid = [
        raw.replace("image2d_t", "image3d_t"),
        raw.replace("1, 1, 1", "2, 1, 1"),
        raw.replace("in[i + 1u]", "in[i + 99u]"),
        raw.replace("outp[i]", "outp[i + 1u]"),
        raw.replace("outp[i]", "i = 0; outp[i]"),
        raw.replace("__kernel", "void helper(void) {}\n__kernel"),
    ]
    if name.startswith("read"):
        invalid.extend(
            (
                raw.replace("read_only", "read_write"),
                raw.replace("CLAMP_TO_EDGE", "NONE"),
                raw.replace("FILTER_NEAREST", "FILTER_LINEAR"),
                raw.replace("4* outp", "2* outp"),
            )
        )
    else:
        invalid.extend(
            (
                raw.replace("write_only", "read_only"),
                raw.replace(", a1, a2", ", a1.yy, a2"),
                raw.replace(", a1, a2", ", a1 + 100, a2"),
                raw.replace("uint* outp", "uint2* outp"),
            )
        )
    for source in invalid:
        assert source != raw
        for pair in ((source, raw), (raw, source)):
            assert not opencl_compute.accepts(replace(row, sources=pair))


def test_declared_write_layout_reaches_the_execution_cache(tmp_path, monkeypatch):
    f = _FEATURES["write_imageui"]
    source = probes.build(f, "crossgl").source
    raw = probes.build(f, "opencl").source
    rgba = source.replace("(r32ui)", "(rgba32ui)")
    assert texels.storage_format(f, source) == "r32ui"
    assert texels.storage_format(f, rgba) == "rgba32ui"
    for invalid in (
        source.replace("r32ui", "r32i"),
        source + rgba,
        "//\n" + source,
        raw,
    ):
        assert not texels.storage_format(f, invalid)
    row = Result(f, "output", "supported", sources=(raw, raw))
    for layout in ("", "r32f", "r32i", "rgba8"):
        assert not opencl_compute.accepts(replace(row, storage_format=layout))
    red = replace(row, storage_format="r32ui")
    full = replace(row, storage_format="rgba32ui")
    assert opencl_compute.accepts(red) and opencl_compute.accepts(full)
    monkeypatch.setattr(executed, "code_digest", lambda: "code")
    cache = executed.Kept(tmp_path, "opencl-pocl", "driver")
    cache.store(red, (), replace(red, runtime="opencl-pocl"))
    assert cache.lookup(red, ()).runtime == "opencl-pocl"
    assert cache.lookup(full, ()) is None


@pytest.mark.parametrize(
    "suffix, channels", [("f", 4), ("i", 4), ("ui", 4), ("i", 1), ("ui", 1)]
)
def test_every_write_changes_its_own_pixel_and_leaves_every_other_one_intact(
    suffix, channels
):
    for reverse in (False, True):
        inputs, pixels, words, stored = texels._payload(
            "write_image" + suffix, channels, reverse
        )
        coordinates = inputs[1 if suffix == "f" else 0][:65]
        positions = set(zip(coordinates, coordinates[1:]))
        assert (
            len(positions) == 64
            and coordinates.min() > 0
            and coordinates.max() < min(pixels.shape[:2]) - 1
        )
        assert np.array_equal(words, np.zeros(64, np.uint32))
        changed = np.count_nonzero(stored != pixels, axis=2)
        assert all(changed[y, x] == channels for x, y in positions)
        assert np.count_nonzero(changed) == 64


@pytest.mark.parametrize("problem", ["unsupported", "format", "upload"])
def test_unverified_image_contents_cannot_start_a_comparison(monkeypatch, problem):
    visits = []
    queue = SimpleNamespace(
        device=SimpleNamespace(image_support=problem != "unsupported"), context=None
    )

    def image(context, flags, fmt, *, shape, hostbuf):
        visits.append(hostbuf.shape)
        if problem == "format" and len(visits) == 4:
            fmt.channel_order = 999
        return SimpleNamespace(
            width=shape[0],
            height=shape[1],
            depth=0,
            array_size=0,
            format=fmt,
            pixels=hostbuf,
        )

    def copy(queue, image, shape):
        pixels = image.pixels.view(np.uint32).copy()
        if problem == "upload" and len(visits) == 4:
            pixels[-1, -1, -1] ^= 1
        return pixels

    cl = SimpleNamespace(
        Error=ValueError,
        create_image=image,
        ImageFormat=lambda order, kind: SimpleNamespace(
            channel_order=order, channel_data_type=kind
        ),
        channel_order=SimpleNamespace(R=1, RGBA=2),
        channel_type=SimpleNamespace(FLOAT=1, SIGNED_INT32=2, UNSIGNED_INT32=3),
        mem_flags=SimpleNamespace(WRITE_ONLY=1, COPY_HOST_PTR=2),
    )
    monkeypatch.setitem(sys.modules, "pyopencl", cl)
    monkeypatch.setattr(texels, "_copy", copy)
    monkeypatch.setattr(
        opencl_compute, "_dispatch", lambda *a, **kw: pytest.fail("dispatched")
    )
    f = _FEATURES["write_imageui"]
    assert not texels.prepare(queue, f.name, 63, "r32ui")
    result = opencl_compute._compare(
        queue,
        f.name,
        f.group,
        ("native", "generated"),
        lambda: pytest.fail("started"),
        storage_format="r32ui",
    )
    assert result == {"unrun": texels.UNAVAILABLE}
    assert len(visits) == (0 if problem == "unsupported" else 4)


@pytest.mark.parametrize("leg", range(4))
@pytest.mark.parametrize("damage", ["changed", "marker", "short", "guard"])
def test_each_upload_is_fresh_and_the_whole_buffer_and_image_matter(
    monkeypatch, leg, damage
):
    f = _FEATURES["write_imageui"]
    monkeypatch.setitem(sys.modules, "pyopencl", SimpleNamespace(Error=ValueError))
    shape = (14, 15, 1)
    images = [np.zeros(shape, np.uint32) for _ in range(4)]
    setup = [([], (images[i], images[i + 2]), shape) for i in (0, 1)]
    expected = np.zeros(2 * (64 + 14 * 15), np.uint32)
    monkeypatch.setattr(texels, "prepare", lambda *_: (setup, expected))
    monkeypatch.setattr(texels, "_copy", lambda queue, image, shape: image)
    seen = []
    started = []

    def launch(queue, source, inputs, initial, *, by_value):
        n = len(seen)
        assert by_value is images[n]
        assert len(initial) == 64 + opencl_compute._GUARD_WORDS
        seen.append(n)
        words = np.zeros(64, np.uint32)
        if n == leg:
            if damage == "guard":
                return None
            if damage == "short":
                return words[:-1]
            if damage == "changed":
                by_value[-1, -1, -1] = 1
            if damage == "marker":
                words[-1] = 1
        return words

    monkeypatch.setattr(opencl_compute, "_dispatch", launch)
    # Identical text must still use four independent allocations.
    verdict = opencl_compute._compare(
        None,
        f.name,
        f.group,
        ("same", "same"),
        lambda: started.append(1),
        storage_format="r32ui",
    )
    assert seen == list(range(2 if leg < 2 else 4))
    assert started == ([] if leg < 2 else [1])
    key = "unrun" if leg < 2 or damage == "short" else "wrong"
    assert set(verdict) == {key}
    if damage == "changed":
        assert "Image texel (14, 13), channel R" in verdict[key]
    if damage == "marker":
        assert f"word {63+(leg%2)*274}" in verdict[key]


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires Clang, PyOpenCL and PoCL",
)
def test_checked_pixel_reads_and_writes_on_pocl(monkeypatch):
    rows = runner.run(
        [
            (f, side, "opencl")
            for f in _FEATURES.values()
            for side in ("input", "output")
        ],
        workers=1,
    )
    assert len(rows) == 12 and all(r.outcome == "supported" and r.sources for r in rows)
    outputs = {r.feature.name: r for r in rows if r.direction == "output"}

    def change(row, before, after, *, native=False):
        pair = list(row.sources)
        index = 0 if native else 1
        assert pair[index].count(before) == 1
        pair[index] = pair[index].replace(before, after)
        return replace(row, sources=tuple(pair))

    # Check a full four-channel integer image separately from the declared R layout.
    build = runner._row_probe

    def four_channel(feature, language):
        probe = build(feature, language)
        if language == "crossgl":
            probe = replace(
                probe, source=probe.source.replace("layout(r32ui)", "layout(rgba32ui)")
            )
        return probe

    with monkeypatch.context() as patch:
        patch.setattr(runner, "_row_probe", four_channel)
        rgba = runner.run_output(_FEATURES["write_imageui"], "opencl")
    red = outputs["write_imageui"]
    assert (red.storage_format, rgba.storage_format) == ("r32ui", "rgba32ui")
    alpha = ("u0, a1, a2);", "u0, a1, a2.xyzz);")
    store = ("    write_imagef(u0, a1, a2);\n", "")
    controls = [
        rgba,
        change(red, *alpha),
        change(rgba, *alpha),
        change(outputs["read_imagei"], "outp[i] = r;", "outp[i] = r.xyzz;"),
        change(outputs["write_imagef"], *store),
        change(outputs["read_imagef"], "CLAMP_TO_EDGE", "CLAMP"),
        change(red, "outp[i] = 0u;", "outp[i] = 1u;"),
        change(outputs["write_imagef"], *store, native=True),
    ]
    results, devices = execution.run(rows + controls, "opencl-pocl", workers=1)
    assert devices == ["opencl-pocl"] and len(results) == 20
    assert all(
        r.runtime == "opencl-pocl" and r.outcome == "supported" for r in results[:14]
    )
    alpha, read, lost, border, marker, invalid = results[14:]
    for row in (alpha, read, lost, border, marker):
        assert (
            row.runtime == "opencl-pocl"
            and row.outcome == "wrong"
            and execution.DIVERGED in row.detail
        )
    assert "channel A" in alpha.detail and "word 3" in read.detail
    assert "Image texel" in lost.detail
    assert "word 0," in border.detail and "word 0," in marker.detail
    assert (
        not invalid.runtime
        and invalid.outcome == "supported"
        and texels.MISMATCH in invalid.unrun
    )
