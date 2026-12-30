"""Exercise the original image bindings in both OpenCL C and OpenGL ES."""

import os
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tools.coverage import execution, gles_from_opencl
from tools.coverage import gles_opencl_images as images
from tools.coverage import opencl_from_gles, pairs, probes, validators
from tools.coverage.model import DirectCompute, Feature, Result

ROUTES = (("gles", "opencl"), ("opencl", "gles"))


def _features(source, target):
    for name, group in images.GROUPS.items():
        feature = Feature(source, "resource", name, None, group=group)
        yield feature, replace(feature, language=target)


@pytest.mark.parametrize("source,target", ROUTES)
def test_direct_images_require_the_exact_layout_and_complete_readbacks(source, target):
    host = execution.DIRECT_PAIRS[source, target]
    for feature, partner in _features(source, target):
        name = feature.name
        assert host.matches(feature, partner)
        for changed in (
            replace(partner, target="vulkan"),
            replace(partner, group=""),
            replace(partner, stage="fragment"),
            replace(partner, name="shared-sampler"),
        ):
            assert not host.matches(feature, changed)
            assert not host.matches(replace(changed, language=source), changed)
        raw = probes.build(feature, source).source
        row = Result(
            feature,
            "pair",
            "supported",
            sources=(raw, "other"),
            into=target,
            direct=DirectCompute(feature, raw),
        )
        assert host.accepts(row)
        assert not host.accepts(replace(row, sources=(raw + "\n", "other")))
        dim = images.dimension(name)

        def safe(text):
            if source == "gles":
                return images.layout.es(text, dim, storage=name in images.STORAGE)
            return images.kernel(text, name, native=True)

        assert safe(raw)
        assert not safe(raw.replace("fin[i]", "fin[0]"))
        assert not safe(raw.replace("outp[i]", "outp[3 * i]"))
        words = images.expected(name).tolist()
        if name in images.STORAGE:
            assert words[0] == 0
            assert len(words) == 1 + {
                "storage-image": 140,
                "storage-texel-buffer": 28,
                "storage-image-array": 420,
                "storage-image-3d": 420,
            }.get(name, 35)
            # Neither a dynamic address nor a one-past-the-end write is safe.
            address = "img, 0," if dim == "Buffer" else "(0, 0"
            for bad in ("i", "7"):
                unsafe = raw.replace(
                    address, f"img, {bad}," if dim == "Buffer" else f"({bad}, 0", 1
                )
                assert unsafe != raw and not safe(unsafe)
            indices = (0, 1, len(words) - 1)
        else:
            if dim == "Buffer":
                assert not safe(raw.replace("& 7", "& 15"))
            count = 8 if dim == "Buffer" else 9
            assert len(words) == 128
            first, second = set(words[:64]), set(words[64:])
            assert len(first) == len(second) == count and first.isdisjoint(second)
            indices = (0, 63, 64, 127)

        def matches():
            if source == "gles":
                return not host._unverified(row, {"words": words, "version": "ES"})
            return host._expected(feature, words)

        assert matches()
        for index in indices:
            words[index] ^= 1
            assert not matches()
            words[index] ^= 1
        words.pop()
        assert not matches()


def test_missing_image_support_never_reaches_the_kernel(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyopencl", SimpleNamespace())
    queue = SimpleNamespace(device=SimpleNamespace(image_support=False))
    feature = next(
        f for f, _ in _features("opencl", "gles") if f.name == "sampled-texture"
    )
    source = probes.build(feature, "opencl").source
    unavailable = gles_from_opencl.reference(queue, source, feature.name)
    assert set(unavailable) == {"unrun"} and "image support" in unavailable["unrun"]
    translated = (
        opencl_from_gles._HEADER
        + opencl_from_gles._ENTRY
        + "(__read_only image2d_t tex, sampler_t tex_sampler, __global float* b0, __global float* b1) {\n"
        + opencl_from_gles._INDEX
        + "    b1[i] = read_imagef(tex, tex_sampler, (float2)(b0[i], 0.5f)).x;\n}\n"
    )
    result = opencl_from_gles.dispatch(
        queue,
        {"translation": translated, "inputs": ["fin"]},
        feature.name,
        lambda: pytest.fail("launched without image support"),
    )
    assert result == unavailable
    assert not images.layout.kernel(
        translated.replace("tex_sampler, (float2)", "(int2)"), "2D", native=False
    )


@pytest.mark.parametrize(
    "name,flag",
    (
        ("storage-image-3d", "__opencl_c_3d_image_writes"),
        ("read-write-image", "__opencl_c_read_write_images"),
    ),
)
def test_storage_checks_optional_opencl_features(name, flag):
    device = SimpleNamespace(image_support=True)
    assert not images.available(device, name)
    device.opencl_c_features = [SimpleNamespace(name=flag)]
    assert images.available(device, name)
    device.image_support = False
    assert not images.available(device, name)


def _corner(name, es):
    """An extra in-bounds store leaves all intended writes unchanged."""
    dim = images.dimension(name)
    integer = name == "integer-storage-image"
    if es:
        index = {"Buffer": "6", "2D": "ivec2(6, 4)"}.get(dim, "ivec3(6, 4, 2)")
        texel = "uvec4(0u)" if integer else "vec4(0.0)"
        return f"imageStore(img, {index}, {texel});"
    index = {"Buffer": "6", "2D": "(int2)(6, 4)"}.get(dim, "(int4)(6, 4, 2, 0)")
    if integer:
        return f"write_imageui(img, {index}, (uint4)(0u));"
    return f"write_imagef(img, {index}, (float4)(0.0f));"


def _cases(row):
    source, target = row.sources
    es = row.into == "gles"
    out, operand = ("outp", "fin") if es else ("b1", "b0")

    def changed(text):
        assert text != target
        return replace(row, sources=(source, text))

    yield row, ""
    name = row.feature.name
    if name in images.STORAGE:
        wrong = target.replace(f"{operand}[i]", f"({operand}[i] * 0.25f)")
        faulty = source.replace("fin[i]", "(fin[i] * 0.25f)")
        first = 141 if name == "storage-image-array" else 1
        yield changed(wrong), f"Word {first}:"
        # Keep the correct write and check the furthest untouched texel.
        corner = _corner(name, es)
        size = len(images.expected(name))
        channels = (
            4
            if name in {
                "storage-image",
                "storage-texel-buffer",
                "storage-image-array",
                "storage-image-3d",
            }
            else 1
        )
        yield (
            changed(target.replace(f"{out}[i]", f"{corner} {out}[i]")),
            f"Word {size - channels}:",
        )
        yield (
            changed(target.replace(" = 0.0", " = -0.0")),
            "Word 0: expected 0x00000000, got 0x80000000",
        )
        if es and name == "unorm-storage-image":
            yield changed(target.replace("rgba8", "rgba32f")), execution.REBOUND
    else:
        faulty = source.replace(").x;", ").w;")
        wrong = target.replace(").x;", ").w;")
        yield changed(wrong), "Word 0:"
        if row.feature.name == "texel-buffer":
            yield changed(target.replace("& 7", "& 3")), "Word "
        else:
            yield changed(target.replace("0.5", "0.125", 1)), "Word 0:"
    yield (
        changed(target.replace(f"{out}[i]", f"{out}[i + 1u]")),
        execution._BROKEN["memory-corruption"],
    )
    yield changed(target.replace(f"{operand}[i]", f"{operand}[i+1u]")), "unverified"
    if es:
        yield changed(target.replace("binding = 2", "binding = 5")), execution.REBOUND
    else:
        yield (
            changed(
                target.replace(
                    "float* b0, __global float* b1", "float* b1, __global float* b0"
                )
            ),
            "unverified",
        )
    assert faulty != source
    yield (
        replace(
            row, direct=replace(row.direct, source=faulty), sources=(faulty, wrong)
        ),
        "native probe diverged",
    )


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PoCL and llvmpipe"
)
def test_images_on_both_devices():
    cases = []
    for source, target in ROUTES:
        for feature, partner in _features(source, target):
            raw = probes.build(feature, source)
            assert validators.validate(
                source, raw.source, "compute", raw.entry
            ).accepted
            row = pairs.run_pair(feature, source, target, partner)
            assert execution.executable(row) and row.sources[0] == raw.source
            assert row.direct and not row.direct.companion
            cases.extend(_cases(row))
    devices = gles_from_opencl.DEVICES
    results, used = execution.run([row for row, _ in cases], ",".join(devices))
    assert len(results) == len(cases) and set(used) == set(devices)
    for result, (row, marker) in zip(results, cases):
        assert result.sources == row.sources
        if marker in {"unverified", "native probe diverged"}:
            assert not result.runtime and marker in result.unrun, result
        else:
            route = devices if row.into == "gles" else devices[::-1]
            assert result.runtime == "-to-".join(route), result
            if marker:
                assert result.outcome == "wrong" and marker in result.detail, result
            else:
                assert result.outcome == "supported", result
