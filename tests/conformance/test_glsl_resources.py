"""The textures, images and atomic counters the OpenGL harness binds (:mod:`tests.conformance.glsl_resources`).

The parsing and unit checks run everywhere. The llvmpipe checks opt in with CROSSTL_CONFORMANCE_NATIVE=1, as
:mod:`tests.conformance.test_native_runtimes` does, and run on host Mesa or in the Mesa container: a translation that
reads the resources the native probe reads is supported even where it binds them at other units, and one that reads
another component, another texture or another counter operation is wrong.
"""

import itertools
import os
import struct

import pytest

from . import glsl_resources, storage_controls, vulkan_resources
from .interface import InterfaceChanged, interface
from .runtimes import RUNTIMES, provision

_SHADER = """#version 450 core
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(std430, binding = 0) buffer B0 {{ {element} {input}[]; }};
layout(std430, binding = 1) buffer B1 {{ {element} outp[]; }};
{declarations}
void main() {{
    uint i = gl_GlobalInvocationID.x;
    {body}
}}
"""
_SAMPLED = "layout(binding = 8) uniform sampler2D u0;"
_SAMPLE = "outp[i] = textureLod(u0, vec2(fin[i], fin[i + 1u]), 0.0).x;"
_LEVEL = _SAMPLE.replace("0.0)", "1.0)")
_FETCH = "ivec2 at = ivec2(i % 2u, (i / 2u) % 2u); outp[i] = texelFetch(u0, at, int((i / 4u) % 2u)).z;"
_SHADOW = "layout(binding = 8) uniform sampler2DShadow u0;"
_COMPARE = "outp[i] = textureLod(u0, vec3(fin[i], 0.5, 0.4), 0.0);"
_COUNTED = "layout(binding = 0) uniform atomic_uint u0;"
_COUNT = "outp[i] = atomicCounterIncrement(u0) + uin[i];"


def _shader(declarations=_SAMPLED, body=_SAMPLE, element="float", input="fin"):
    return _SHADER.format(
        declarations=declarations, body=body, element=element, input=input
    )


@pytest.mark.parametrize(
    "declaration, expected",
    [
        (
            "layout(binding = 8) uniform sampler2D u0;",
            {
                "kind": "sampler",
                "type": "sampler2D",
                "dimension": "2D",
                "element": "float",
                "format": "rgba32f",
                "binding": 8,
                "count": 1,
                "ordinal": 0,
            },
        ),
        (
            "layout(r32ui, binding = 4) uniform writeonly uimage2DArray img;",
            {
                "kind": "image",
                "type": "uimage2DArray",
                "dimension": "2DArray",
                "element": "uint",
                "format": "r32ui",
                "binding": 4,
                "count": 1,
                "ordinal": 0,
            },
        ),
        (
            "layout(rgba32f, CROSSGL_BINDING(0, 2, 5)) writeonly uniform image1D img;",
            {
                "kind": "image",
                "type": "image1D",
                "dimension": "1D",
                "element": "float",
                "format": "rgba32f",
                "binding": 5,
                "count": 1,
                "ordinal": 0,
            },
        ),
        (
            "layout(binding = 3) uniform isamplerCubeArray tex[2];",
            {
                "kind": "sampler",
                "type": "isamplerCubeArray",
                "dimension": "CubeArray",
                "element": "int",
                "format": "rgba32i",
                "binding": 3,
                "count": 2,
                "ordinal": 0,
            },
        ),
        (
            "layout(binding = 1, offset = 8) uniform atomic_uint c;",
            {"kind": "counter", "binding": 1, "offset": 8, "count": 1, "ordinal": 0},
        ),
    ],
)
def test_declarations_read_the_unit_type_and_format(declaration, expected):
    assert glsl_resources.declarations(declaration) == [expected]


def test_ordinals_count_array_elements_and_counters_follow_each_other():
    records = glsl_resources.declarations(
        "layout(binding = 3) uniform sampler2D tex[2];\n"
        "layout(r32f, binding = 0) uniform image2D img;\n"
        "layout(binding = 6) uniform usampler3D vol;\n"
        "layout(binding = 0) uniform atomic_uint a;\n"
        "layout(binding = 0) uniform atomic_uint b;\n"
    )
    assert [(r["kind"], r["ordinal"]) for r in records] == [
        ("sampler", 0),
        ("image", 0),
        ("sampler", 2),
        ("counter", 0),
        ("counter", 1),
    ]
    assert [r["offset"] for r in records if r["kind"] == "counter"] == [0, 4]


@pytest.mark.parametrize(
    "declaration, message",
    [
        ("layout(binding = 8) uniform sampler2DRect u0;", "no sampler2DRect"),
        ("uniform sampler2D u0;", "no explicit binding"),
        ("layout(binding = 0) uniform atomic_uint c[];", "without a size"),
        ("layout(binding = 4) uniform image2D img;", "no format"),
    ],
)
def test_declarations_refuse_what_the_harness_cannot_create(declaration, message):
    with pytest.raises(InterfaceChanged, match=message):
        glsl_resources.declarations(declaration)


@pytest.mark.parametrize(
    "declaration, what",
    [
        ("layout(binding = 3) uniform texture2D t;", "texture2D"),
        ("layout(binding = 5) uniform sampler s;", "sampler"),
        ("layout(binding = 1) uniform utextureCubeArray t;", "utextureCubeArray"),
        ("layout(binding = 3) uniform sampler2D tex[];", "unsized array"),
    ],
)
def test_vulkan_only_declarations_are_left_to_the_driver(declaration, what):
    # GLSL defines these only for Vulkan: the OpenGL driver rejects the shader, which then runs on Vulkan
    # (tools.coverage.execution), so discovery passes them on and binding refuses them if a driver did not.
    records = glsl_resources.declarations(declaration)
    assert len(records) == 1
    entries = glsl_resources.resources(records, "")
    with pytest.raises(
        RuntimeError, match=f"with a {what}, which GLSL defines only for Vulkan"
    ):
        glsl_resources.bind(entries)


@pytest.mark.parametrize(
    "image_type, dimension, image_format, packed, size",
    [
        (
            "image2DArray",
            "2DArray",
            "rgba32f",
            struct.pack("<4f", 1.0, 2.0, 3.0, 4.0),
            512,
        ),
        (
            "imageBuffer",
            "Buffer",
            "rgba32f",
            struct.pack("<4f", 1.0, 2.0, 3.0, 4.0),
            1024,
        ),
        ("uimage2D", "2D", "r32ui", struct.pack("<I", 137), 64),
        ("image2D", "2D", "rgba8", bytes([83]) * 4, 64),
    ],
)
def test_a_storage_readback_uses_the_internal_component_count_and_width(
    image_type, dimension, image_format, packed, size
):
    text = f"layout({image_format}, binding = 0) uniform writeonly {image_type} img;"
    records = glsl_resources.declarations(text)
    storage = vulkan_resources.storage_from_glsl(records)
    expected = vulkan_resources.after_store(storage, dimension, image_format, 0, packed)
    assert len(expected) == size
    assert expected.startswith(packed)
    assert records[0]["type"] == image_type
    with pytest.raises(InterfaceChanged, match="Expected one"):
        vulkan_resources.after_store(storage, dimension, "r32f", 0, packed)


def test_a_sampler_or_an_extra_binding_cannot_stand_in_for_a_written_image():
    image = glsl_resources.declarations(
        "layout(rgba8, binding = 0) uniform image2D img;"
    )
    sampler = glsl_resources.declarations("layout(binding = 2) uniform sampler2D t;")
    for records in ([], sampler, image + sampler):
        with pytest.raises(InterfaceChanged, match="Expected one OpenGL"):
            vulkan_resources.storage_from_glsl(records)


def test_two_resources_on_one_unit_are_refused():
    records = glsl_resources.declarations(
        "layout(binding = 3) uniform sampler2D tex[2];\n"
        "layout(binding = 4) uniform sampler2D other;\n"
    )
    with pytest.raises(InterfaceChanged, match="share a unit"):
        glsl_resources.resources(records, "")
    # Samplers and images have their own units.
    records = glsl_resources.declarations(
        "layout(binding = 4) uniform sampler2D tex;\n"
        "layout(r32f, binding = 4) uniform image2D img;\n"
    )
    assert len(glsl_resources.resources(records, "")["resources"]) == 2


def test_texels_depend_on_ordinal_and_slice_and_fill_every_texel():
    [cube] = glsl_resources.declarations("layout(binding = 0) uniform samplerCube c;")
    data = glsl_resources.texels(cube, 0)
    assert len(data) == 4 * 4 * 6 * 4 * 4
    face = len(data) // 6
    assert data[:face] != data[face : 2 * face]
    assert glsl_resources.texels(cube, 1) != data
    [image] = glsl_resources.declarations(
        "layout(r32ui, binding = 0) uniform uimageBuffer b;"
    )
    assert len(glsl_resources.buffer_texels(image, 0)) == 64 * 4


def _named(data, code="f"):
    return struct.unpack(f"<{len(data) // 4}{code}", data)


@pytest.mark.parametrize("dimension", ["1D", "2D", "2DArray", "3D", "Cube"])
def test_a_smaller_level_differs_at_every_coordinate(dimension):
    [record] = glsl_resources.declarations(
        f"layout(binding = 0) uniform sampler{dimension} t;"
    )
    assert glsl_resources.levels(dimension, False) == 2
    assert glsl_resources.levels(dimension, True) == 1
    sizes = [glsl_resources.extents(dimension, level) for level in (0, 1)]
    levels = [_named(glsl_resources.texels(record, 3, level)) for level in (0, 1)]
    layers = 2 if dimension == "2DArray" else 1
    assert sizes[1] == (
        *(extent // 2 for extent in sizes[0][: len(sizes[0]) - layers + 1]),
        *sizes[0][len(sizes[0]) - layers + 1 :],
    )
    for place in itertools.product(*map(range, sizes[0])):
        at = [0, 0]
        for level, size in enumerate(sizes):
            for axis in reversed(range(len(size))):
                halved = level and sizes[0][axis] != size[axis]
                at[level] = at[level] * size[axis] + (place[axis] >> halved)
        for component in range(4):
            assert levels[0][4 * at[0] + component] != levels[1][4 * at[1] + component]


def test_shadow_samplers_hold_one_depth_per_texel():
    [record] = glsl_resources.declarations(
        "layout(binding = 2) uniform samplerCubeArrayShadow s;"
    )
    assert (record["format"], record["dimension"]) == (
        glsl_resources.DEPTH,
        "CubeArray",
    )
    depths = _named(glsl_resources.texels(record, 0))
    assert len(depths) == 4 * 4 * 12
    assert len(set(depths)) > 32 and all(0 <= depth < 1 for depth in depths)


def test_interface_lists_resources_and_orders_atomic_shaders(tmp_path):
    path = tmp_path / "probe.comp"
    path.write_text(_shader())
    found = interface(path, "glsl", 1)
    assert found["bindings"] == (0, 1)
    assert [record["kind"] for record in found["resources"]] == ["sampler"]
    assert "ordered" not in found
    path.write_text(_shader(_COUNTED, _COUNT, "uint", "uin"))
    found = interface(path, "glsl", 1)
    assert found["resources"][0]["kind"] == "counter" and found["ordered"]
    # A default-block uniform the host does not set is still refused.
    path.write_text(_shader(_SAMPLED + "\nuniform float scale;"))
    with pytest.raises(InterfaceChanged, match="uniforms the host does not provide"):
        interface(path, "glsl", 1)
    path.write_text(_shader(body="outp[i] = fin[i];", declarations=""))
    assert "resources" not in interface(path, "glsl", 1)


_NATIVE = os.environ.get("CROSSTL_CONFORMANCE_NATIVE") == "1"
_TWO = (
    "layout(binding = 3) uniform sampler2D a;\nlayout(binding = 4) uniform sampler2D b;"
)
_TWO_SAMPLE = (
    "outp[i] = textureLod(a, vec2(fin[i], 0.5), 0.0).x "
    "- textureLod(b, vec2(fin[i], 0.5), 0.0).y;"
)


def _run(native, translated, name="", *, storage=None):
    from tools.coverage import execution
    from tools.coverage.model import Feature, Result

    runtime = RUNTIMES["opengl-llvmpipe"]
    provided = provision(runtime)
    if not provided.available:
        pytest.skip(provided.reason)
    feature = (
        Feature("glsl", "resource", storage, None)
        if storage
        else Feature("glsl", "construct", name, None)
    )
    [result], used = execution.run(
        [Result(feature, "output", "supported", sources=(native, translated))],
        runtimes=runtime.id,
    )
    assert used == [runtime.id]
    assert result.runtime == runtime.id, result.unrun or result.detail
    return result


@pytest.mark.skipif(
    not _NATIVE,
    reason="set CROSSTL_CONFORMANCE_NATIVE=1 to execute on native runtimes",
)
@pytest.mark.parametrize(
    "native, translated, expected",
    [
        (_shader(), _shader(), "supported"),
        (
            _shader(),
            _shader("layout(binding = 0) uniform sampler2D u0;"),
            "supported",
        ),
        (_shader(), _shader(body=_SAMPLE.replace(").x;", ").y;")), "wrong"),
        (
            _shader(_TWO, _TWO_SAMPLE),
            _shader(
                "layout(binding = 0) uniform sampler2D a;\n"
                "layout(binding = 1) uniform sampler2D b;",
                _TWO_SAMPLE,
            ),
            "supported",
        ),
        (
            _shader(_TWO, _TWO_SAMPLE),
            _shader(
                "layout(binding = 4) uniform sampler2D b;\n"
                "layout(binding = 3) uniform sampler2D a;",
                _TWO_SAMPLE,
            ),
            "wrong",
        ),
        (
            _shader(_TWO, _TWO_SAMPLE),
            _shader(_TWO, _TWO_SAMPLE.replace("textureLod(b,", "textureLod(a,")),
            "wrong",
        ),
        (
            _shader(_COUNTED, _COUNT, "uint", "uin"),
            _shader(_COUNTED, _COUNT, "uint", "uin"),
            "supported",
        ),
        (
            _shader(_COUNTED, _COUNT, "uint", "uin"),
            _shader(
                _COUNTED,
                _COUNT.replace("Increment(u0)", "Decrement(u0)"),
                "uint",
                "uin",
            ),
            "wrong",
        ),
        (
            _shader(
                "layout(r32ui, binding = 8) uniform uimage2D u0;",
                "outp[i] = imageAtomicAdd(u0, ivec2(uin[i] % 4u, 1), uin[i + 1u]);",
                "uint",
                "uin",
            ),
            _shader(
                "layout(r32ui, binding = 0) uniform uimage2D u0;",
                "outp[i] = imageAtomicAdd(u0, ivec2(uin[i] % 4u, 1), uin[i + 1u]);",
                "uint",
                "uin",
            ),
            "supported",
        ),
        (_shader(body=_LEVEL), _shader(body=_LEVEL), "supported"),
        (_shader(body=_LEVEL), _shader(), "wrong"),
        (_shader(body=_FETCH), _shader(body=_FETCH), "supported"),
        (
            _shader(body=_FETCH),
            _shader(body=_FETCH.replace("int((i / 4u) % 2u)", "0")),
            "wrong",
        ),
        (_shader(_SHADOW, _COMPARE), _shader(_SHADOW, _COMPARE), "supported"),
        (
            _shader(_SHADOW, _COMPARE),
            _shader(_SHADOW, _COMPARE.replace("0.4", "0.9")),
            "wrong",
        ),
    ],
    ids=[
        "same",
        "other-unit",
        "component",
        "two-textures",
        "swapped-textures",
        "one-texture-twice",
        "counter",
        "other-counter-operation",
        "image-atomic",
        "second-level",
        "other-level",
        "fetched-levels",
        "fetched-other-level",
        "shadow",
        "shadow-other-reference",
    ],
)
def test_coverage_compares_resource_reads_on_llvmpipe(native, translated, expected):
    result = _run(native, translated, "sampled-texture")
    assert result.outcome == expected, result


@pytest.mark.skipif(
    not _NATIVE,
    reason="set CROSSTL_CONFORMANCE_NATIVE=1 to execute on native runtimes",
)
@pytest.mark.parametrize("name, before, after", storage_controls.MUTATIONS)
def test_llvmpipe_compares_storage_writes(name, before, after):
    storage_controls.compare_writes(_run, name, before, after)
