"""A zero result buffer cannot show that a compute image store survived translation."""

import os
import struct
from dataclasses import replace

import numpy as np
import pytest

from tests.conformance import vulkan_resources
from tools.coverage import execution, lowering, probes, storage_writes
from tools.coverage.model import VOID, Feature, Param, Result, Signature, Type


def _store(language):
    wgsl = language == "wgsl"
    image = Type.other("texture_storage_2d<F, W>" if wgsl else "image2D")
    return Feature(
        language,
        "function",
        "textureStore" if wgsl else "imageStore",
        Signature(
            VOID, (Param(image), Param(Type("int", (2,))), Param(Type("float", (4,))))
        ),
        group="textures" if wgsl else "image-functions",
        crossgl="imageStore",
    )


def _inputs():
    return execution.inputs("fin"), execution.inputs("iin")


@pytest.mark.parametrize("language", ("glsl", "gles", "wgsl"))
def test_store_oracle_checks_every_pixel_and_output_word(language, tmp_path):
    feature = _store(language)
    assert storage_writes.image_store(feature)
    data = _inputs()
    write, pixels = storage_writes.seed_image_store(feature, ("fin", "iin"), data)
    assert pixels == ((1, 2), (2, 3), (3, 0), (0, 1))
    record = dict(
        type=vulkan_resources.STORAGE_IMAGE,
        count=1,
        dimension="2D",
        format="rgba32f",
        ordinal=0,
    )
    expected = bytearray(vulkan_resources.element_bytes(record, 0))
    for i, (x, y) in enumerate(pixels):
        assert tuple(data[1][i : i + 2]) == (x, y)
        color = data[0][i : i + 4]
        assert len(set(color)) == 4
        struct.pack_into("<4f", expected, 16 * (4 * y + x), *color)
    assert vulkan_resources.after_store([record], *write, positions=pixels) == expected
    for malformed in (
        pixels[:3],
        pixels[:3] + pixels[:1],
        pixels[:3] + ((1, 4),),
        pixels[:3] + ((-1, 3),),
    ):
        with pytest.raises(ValueError, match="distinct in-bounds"):
            vulkan_resources.after_store([record], *write, positions=malformed)
    path = tmp_path / "probe.spvasm"
    path.touch()
    case = execution._case(
        "native",
        path,
        "spirv",
        data,
        None,
        {},
        1,
        storage_write=write,
        storage_positions=pixels,
    )
    assert case.group == 1 and case.threads == case.out_count == 4
    clean = np.zeros(4, np.uint32)
    assert case.check(data, clean)[0]
    assert not case.check(data, clean[:-1])[0]
    clean[-1] = 1
    assert not case.check(data, clean)[0]


def test_other_probes_and_malformed_inputs_cannot_borrow_the_store_check():
    feature = _store("wgsl")
    assert not storage_writes.image_store(replace(feature, category="resource"))
    assert not storage_writes.image_store(replace(feature, language="glsl"))
    assert not storage_writes.image_store(replace(feature, name="textureLoad"))
    names = ("fin", "iin")
    data = _inputs()
    for bad in (
        replace(feature, stage="fragment"),
        replace(feature, signature=_store("glsl").signature),
    ):
        assert storage_writes.seed_image_store(bad, names, data) is None
    assert storage_writes.seed_image_store(feature, names[::-1], data) is None
    for malformed in (
        data[:1],
        data[::-1],
        (data[0], data[1].view(np.uint32)),
        (data[0][:2], data[1][:2]),
    ):
        assert storage_writes.seed_image_store(feature, names, malformed) is None
    assert all(np.array_equal(a, b) for a, b in zip(data, _inputs()))


@pytest.mark.skipif(
    os.getenv("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="set CROSSTL_CONFORMANCE_NATIVE=1 for Mesa readback",
)
@pytest.mark.parametrize(
    "language,runtime", [("glsl", "opengl-llvmpipe"), ("wgsl", "vulkan-lavapipe")]
)
def test_compare_image_stores_with_an_unchanged_zero_output(language, runtime):
    if language == "wgsl" and not lowering.can_lower(language):
        pytest.skip("needs Naga and SPIR-V tools")
    feature = _store(language)
    source = probes.build(feature, language).source
    call = f"{feature.name}(u0, a1, a2);"
    assert call in source
    wrong_color = source.replace(call, call.replace("a2", "a2.wzyx"))
    wrong_coord = source.replace(call, call.replace("a1", "a1.yx"))
    missing = source.replace(call, "if (i != 3u) { " + call + " }")
    extra = source.replace(
        call, call + " if (i == 3u) { " + call.replace("a1", "a1.yx") + " }"
    )
    rows = [
        Result(feature, "input", "supported", sources=(source, text))
        for text in (source, wrong_color, wrong_coord, missing, extra)
    ]
    rows.append(replace(rows[0], sources=(wrong_color, source)))
    seen, used = execution.run(rows, runtime, workers=1)
    if not used:
        pytest.skip(f"{runtime} unavailable")
    assert seen[0].runtime == runtime and seen[0].outcome == "supported", seen[0]
    for result in seen[1:-1]:
        assert result.runtime == runtime and result.outcome == "wrong", result
        assert "Storage resource differs at byte" in result.detail
    assert not seen[-1].runtime and seen[-1].outcome == "supported"
    assert "native probe diverged from the expected output" in seen[-1].unrun
