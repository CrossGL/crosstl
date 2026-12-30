"""The images, samplers and texel buffers the Vulkan harness binds (:mod:`tests.conformance.vulkan_resources`).

The SPIR-V parsing and the texel encodings run everywhere. The lavapipe checks opt in with
CROSSTL_CONFORMANCE_NATIVE=1, as :mod:`tests.conformance.test_native_runtimes` does, and run on host Mesa or in the Mesa
container with glslang on the host: a translation that reads the resources the native probe reads is supported even
where it binds them elsewhere, and one that reads another texture, element or value is wrong.
"""

import os
import struct

import pytest

from . import glsl_resources, storage_controls, vulkan_resources
from .interface import InterfaceChanged, interface
from .runtimes import RUNTIMES, Provision, provision

_HEADER = """OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %B Block
OpMemberDecorate %B 0 Offset 0
OpDecorate %rt ArrayStride 4
OpDecorate %in DescriptorSet 0
OpDecorate %in Binding 0
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 1
"""
_TYPES = """%void = OpTypeVoid
%fn = OpTypeFunction %void
%float = OpTypeFloat 32
%int = OpTypeInt 32 1
%uint = OpTypeInt 32 0
%uint_2 = OpConstant %uint 2
%rt = OpTypeRuntimeArray %float
%B = OpTypeStruct %rt
%pB = OpTypePointer StorageBuffer %B
%in = OpVariable %pB StorageBuffer
%out = OpVariable %pB StorageBuffer
"""
_BODY = """%main = OpFunction %void None %fn
%entry = OpLabel
OpReturn
OpFunctionEnd
"""


def _module(decorations="", types=""):
    return _HEADER + decorations + _TYPES + types + _BODY


def _bound(name, binding, group=0):
    return f"OpDecorate %{name} DescriptorSet {group}\nOpDecorate %{name} Binding {binding}\n"


_SEPARATE = _module(
    _bound("texa", 3) + _bound("texb", 4) + _bound("smp", 5),
    """%img = OpTypeImage %float 2D 0 0 0 1 Unknown
%pimg = OpTypePointer UniformConstant %img
%texa = OpVariable %pimg UniformConstant
%texb = OpVariable %pimg UniformConstant
%s = OpTypeSampler
%ps = OpTypePointer UniformConstant %s
%smp = OpVariable %ps UniformConstant
""",
)


def test_buffer_slots_keep_sets_and_exclude_images_and_locals():
    extra = """
OpDecorate %in Binding 2
OpDecorate %in DescriptorSet 3
OpDecorate %out Binding 2
OpDecorate %out DescriptorSet 0
OpDecorate %old BufferBlock
OpDecorate %legacy Binding 7
OpDecorate %legacy DescriptorSet 0
OpDecorate %plain Binding 5
OpDecorate %plain DescriptorSet 0
OpDecorate %sampler Binding 0
OpDecorate %sampler DescriptorSet 0
%oldptr = OpTypePointer Uniform %old
%uboptr = OpTypePointer Uniform %B
%legacy = OpVariable %oldptr Uniform
%plain = OpVariable %uboptr Uniform
%sampler = OpVariable %sp UniformConstant
%local = OpVariable %fp Function
"""
    assert vulkan_resources.buffer_bindings(_TYPES + extra) == {
        (0, 2): "inout",
        (0, 5): "uniform",
        (0, 7): "inout",
        (3, 2): "inout",
    }


@pytest.mark.parametrize(
    "wrapper", ["OpTypeArray %block %one", "OpTypeRuntimeArray %block"]
)
@pytest.mark.parametrize(
    "decoration,mode", [("Block", "uniform"), ("BufferBlock", "inout")]
)
def test_descriptor_arrays_take_the_buffer_mode_from_the_element(
    wrapper, decoration, mode
):
    text = _bound("buffers", 6, 2) + f"""
OpDecorate %block {decoration}
%uint = OpTypeInt 32 0
%one = OpConstant %uint 1
%block = OpTypeStruct %uint
%array = {wrapper}
%pointer = OpTypePointer Uniform %array
%buffers = OpVariable %pointer Uniform
"""
    assert vulkan_resources.buffer_bindings(text) == {(2, 6): mode}


def test_a_missing_array_element_cannot_default_to_a_uniform_buffer():
    text = _bound("data", 0) + """
%array = OpTypeRuntimeArray
%ptr = OpTypePointer Uniform %array
%data = OpVariable %ptr Uniform
"""
    with pytest.raises(InterfaceChanged, match="no element type"):
        vulkan_resources.buffer_bindings(text)


def test_buffer_aliases_share_one_descriptor_and_keep_its_mode():
    shared = _HEADER.replace("Binding 1", "Binding 0")
    assert vulkan_resources.buffer_bindings(shared + _TYPES) == {(0, 0): "inout"}
    uniform = _TYPES.replace(
        "%out = OpVariable %pB StorageBuffer",
        "%ub = OpTypePointer Uniform %B\n%out = OpVariable %ub Uniform",
    )
    with pytest.raises(InterfaceChanged, match="Incompatible"):
        vulkan_resources.buffer_bindings(shared + uniform)
    with pytest.raises(InterfaceChanged, match="no descriptor"):
        vulkan_resources.buffer_bindings(_TYPES)


def test_declarations_classify_images_samplers_and_texel_buffers():
    text = _module(
        _bound("tex", 7, 1)
        + _bound("arr", 3)
        + _bound("run", 2, 2)
        + _bound("img", 4)
        + _bound("buf", 5)
        + _bound("wbuf", 6),
        """%i2 = OpTypeImage %float 2D 0 0 0 1 Unknown
%si = OpTypeSampledImage %i2
%cube = OpTypeImage %uint Cube 0 1 0 1 Unknown
%scube = OpTypeSampledImage %cube
%acube = OpTypeArray %scube %uint_2
%racube = OpTypeRuntimeArray %si
%storage = OpTypeImage %float 3D 0 0 0 2 R32f
%texel = OpTypeImage %int Buffer 0 0 0 1 Unknown
%wtexel = OpTypeImage %uint Buffer 0 0 0 2 R32ui
%p1 = OpTypePointer UniformConstant %si
%p2 = OpTypePointer UniformConstant %acube
%p3 = OpTypePointer UniformConstant %racube
%p4 = OpTypePointer UniformConstant %storage
%p5 = OpTypePointer UniformConstant %texel
%p6 = OpTypePointer UniformConstant %wtexel
%tex = OpVariable %p1 UniformConstant
%arr = OpVariable %p2 UniformConstant
%run = OpVariable %p3 UniformConstant
%img = OpVariable %p4 UniformConstant
%buf = OpVariable %p5 UniformConstant
%wbuf = OpVariable %p6 UniformConstant
""",
    )
    records = vulkan_resources.declarations(text)
    summary = [
        (
            r["name"],
            r["set"],
            r["binding"],
            r["type"],
            r["count"],
            r.get("dimension"),
            r.get("format"),
            r.get("ordinal"),
        )
        for r in records
    ]
    assert summary == [
        ("%arr", 0, 3, vulkan_resources.COMBINED, 2, "CubeArray", "rgba32ui", 0),
        ("%img", 0, 4, vulkan_resources.STORAGE_IMAGE, 1, "3D", "r32f", 0),
        ("%buf", 0, 5, vulkan_resources.UNIFORM_TEXEL, 1, "Buffer", "rgba32i", 2),
        ("%wbuf", 0, 6, vulkan_resources.STORAGE_TEXEL, 1, "Buffer", "r32ui", 1),
        ("%tex", 1, 7, vulkan_resources.COMBINED, 1, "2D", "rgba32f", 3),
        (
            "%run",
            2,
            2,
            vulkan_resources.COMBINED,
            vulkan_resources.RUNTIME_COUNT,
            "2D",
            "rgba32f",
            4,
        ),
    ]


def test_separate_images_and_samplers_take_their_own_bindings(tmp_path):
    records = vulkan_resources.declarations(_SEPARATE)
    assert [(r["binding"], r["type"], r.get("ordinal")) for r in records] == [
        (3, vulkan_resources.SAMPLED, 0),
        (4, vulkan_resources.SAMPLED, 1),
        (5, vulkan_resources.SAMPLER, None),
    ]
    path = tmp_path / "probe.spvasm"
    path.write_text(_SEPARATE)
    found = interface(path, "spirv", 1)
    assert found["bindings"] == (0, 1)
    assert [r["binding"] for r in found["resources"]] == [3, 4, 5]
    assert "ordered" not in found


@pytest.mark.parametrize(
    "image, message",
    [
        ("%float 2D 0 0 1 2 Rgba32f", "multisampled storage image"),
        ("%float Rect 0 0 0 1 Unknown", "no Rect image"),
        ("%float 3D 0 1 0 1 Unknown", "no 3DArray image"),
        ("%float 2D 0 0 0 2 R11fG11fB10f", "no R11fG11fB10f image"),
        ("%int 2D 0 0 0 2 Rgba32f", "reads int from Rgba32f"),
        ("%float 2D 0 0 0 0 Unknown", "neither sampled nor storage"),
    ],
)
def test_declarations_refuse_images_the_harness_cannot_create(image, message):
    text = _module(
        _bound("t", 2),
        f"%img = OpTypeImage {image}\n%p = OpTypePointer UniformConstant %img\n%t = OpVariable %p UniformConstant\n",
    )
    with pytest.raises(InterfaceChanged, match=message):
        vulkan_resources.declarations(text)


_DREF = """%f = OpFunction %void None %fn
%l = OpLabel
%i = OpLoad %img %texa
%c = OpLoad %s %smp
%pair = OpSampledImage %simg %i %c
%d = OpImageSampleDrefExplicitLod %float %pair %zero2 %zero Lod %zero
OpFunctionEnd
"""


def test_images_and_samplers_a_dref_instruction_reads_compare():
    # The other texture is sampled without a comparison, and the image type cannot tell them apart.
    records = vulkan_resources.declarations(_SEPARATE + _DREF)
    assert [
        (r["name"], r.get("compares", False), r.get("format")) for r in records
    ] == [
        ("%texa", True, glsl_resources.DEPTH),
        ("%texb", False, "rgba32f"),
        ("%smp", True, None),
    ]
    with pytest.raises(InterfaceChanged, match="cannot tell which sampler %pair"):
        vulkan_resources.declarations(
            _SEPARATE
            + _DREF.replace("OpSampledImage %simg", "OpFunctionParameter %simg")
        )


def test_single_store_keeps_texels_before_and_after_the_selected_layer():
    record = dict(
        type=vulkan_resources.STORAGE_IMAGE,
        count=1,
        dimension="2DArray",
        format="rgba32f",
        ordinal=0,
    )
    texel = struct.pack("<4f", -2.25, -2.25, -2.25, -2.25)
    before = vulkan_resources.element_bytes(record, 0)
    after = vulkan_resources.after_store([record], "2DArray", "rgba32f", 1, texel)
    width, height, _ = glsl_resources.extents("2DArray", 0)
    offset = width * height * len(texel)
    assert after != before
    assert after == before[:offset] + texel + before[offset + len(texel) :]
    for layer, value in ((-1, texel), (100, texel), (1, b"short")):
        with pytest.raises(ValueError, match="does not fit"):
            vulkan_resources.after_store([record], "2DArray", "rgba32f", layer, value)


@pytest.mark.parametrize("count", (1, 2))
def test_storage_update_uses_the_first_image_and_guards_both(count, tmp_path):
    record = dict(
        type=vulkan_resources.STORAGE_IMAGE,
        count=count,
        dimension="2D",
        format="r32f",
        ordinal=3,
        set=0,
        binding=4,
    )
    vulkan_resources.manifest([record], tmp_path)
    before = (tmp_path / "resource0.bin").read_bytes()
    expected = bytearray(before)
    (value,) = struct.unpack_from("<f", before)
    offset = len(before) // count * (count - 1)
    struct.pack_into("<f", expected, offset, value + 0.75)
    assert before != expected
    assert vulkan_resources.after_image_update([record], count, 0.75) == expected
    for changed in (
        [],
        [record, record],
        [dict(record, count=3 - count)],
        [dict(record, format="rgba32f")],
        [dict(record, dimension="2DArray")],
        [dict(record, type=vulkan_resources.SAMPLED)],
    ):
        with pytest.raises(InterfaceChanged):
            vulkan_resources.after_image_update(changed, count, 0.75)


def test_storage_update_binds_the_scalar_host_view_for_unformatted_float_images():
    record = dict(
        type=vulkan_resources.STORAGE_IMAGE,
        count=2,
        dimension="2D",
        ordinal=0,
        format="rgba32f",
        element="float",
        implicit_format=True,
    )
    explicit = dict(record, format="r32f", implicit_format=False)
    integer = dict(record, format="rgba32ui", element="uint")
    with pytest.raises(InterfaceChanged):
        vulkan_resources.after_image_update([integer], 2, 0.75)
    assert integer["format"] == "rgba32ui"
    assert vulkan_resources.after_image_update([record], 2, 0.75) == (
        vulkan_resources.after_image_update([explicit], 2, 0.75)
    )
    assert record["format"] == "r32f"


def test_storage_readback_requires_the_right_descriptor_and_format():
    record = dict(
        type=vulkan_resources.STORAGE_IMAGE,
        count=1,
        dimension="2D",
        format="rgba8",
        ordinal=0,
    )
    for records in (
        [],
        [record, record],
        [dict(record, count=2)],
        [dict(record, type=vulkan_resources.SAMPLED)],
        [dict(record, dimension="1D")],
        [dict(record, count=2, format="rgba32f")],
        [dict(record, format=None)],
        [dict(record, format="Unknown")],
        [dict(record, dimension="1D", format="rgba32f")],
        [dict(record, type=vulkan_resources.SAMPLED, format="rgba32f")],
    ):
        with pytest.raises(InterfaceChanged, match="Expected one") as error:
            vulkan_resources.after_store(records, "2D", "rgba8", 0, bytes([83]) * 4)
        assert not isinstance(error.value, vulkan_resources.StorageFormatChanged)


@pytest.mark.parametrize("fmt", ["Rgba32f", "R32ui", "Unknown"])
def test_only_an_explicit_image_format_conflicts_with_the_view(fmt):
    element = "%uint" if fmt == "R32ui" else "%float"
    text = _module(
        _bound("t", 2),
        f"%img = OpTypeImage {element} 2D 0 0 0 2 {fmt}\n"
        "%p = OpTypePointer UniformConstant %img\n%t = OpVariable %p UniformConstant\n",
    )
    records = vulkan_resources.declarations(text)
    with pytest.raises(InterfaceChanged, match="Expected one") as error:
        vulkan_resources.after_store(records, "2D", "rgba8", 0, bytes([83]) * 4)
    assert isinstance(error.value, vulkan_resources.StorageFormatChanged) == (
        fmt != "Unknown"
    )


def test_multisampled_images_are_cleared_and_have_one_level(tmp_path):
    text = _module(
        _bound("t", 2),
        "%img = OpTypeImage %uint 2D 0 1 1 1 Unknown\n%p = OpTypePointer UniformConstant %img\n"
        "%t = OpVariable %p UniformConstant\n",
    )
    [record] = vulkan_resources.declarations(text)
    assert record["dimension"] == "2DMSArray"
    manifest = vulkan_resources.manifest([record], tmp_path)
    assert manifest.read_text() == "0 2 2 1 107 1 5 4 4 1 2 1 4 0 -\n"


def test_multisampled_storage_images_only_compare_the_sample_count(tmp_path):
    text = _module(
        _bound("t", 8),
        "%img = OpTypeImage %float 2D 0 0 1 2 Rgba32f\n%p = OpTypePointer UniformConstant %img\n"
        "%t = OpVariable %p UniformConstant\n",
    ).replace(
        "OpReturn",
        "%tex = OpLoad %img %t\n%count = OpImageQuerySamples %uint %tex\nOpReturn",
    )
    [record] = vulkan_resources.declarations(text)
    assert (
        record["dimension"] == "2DMS"
        and record["type"] == vulkan_resources.STORAGE_IMAGE
    )
    manifest = vulkan_resources.manifest([record], tmp_path)
    assert manifest.read_text() == "0 8 3 1 109 1 1 4 4 1 1 1 4 0 -\n"
    for operation in (
        "%read = OpImageRead %v4 %tex %where Sample %index",
        "OpImageWrite %tex %where %value Sample %index",
        "%atomic = OpImageTexelPointer %ptr %t %where %index",
    ):
        with pytest.raises(InterfaceChanged, match="multisampled storage image"):
            vulkan_resources.declarations(
                text.replace("OpReturn", operation + "\nOpReturn")
            )


def test_declarations_refuse_unbound_and_unknown_resources():
    text = _module(
        "OpDecorate %t Binding 2\n",
        "%s = OpTypeSampler\n%p = OpTypePointer UniformConstant %s\n%t = OpVariable %p UniformConstant\n",
    )
    with pytest.raises(InterfaceChanged, match="no descriptor set and binding"):
        vulkan_resources.declarations(text)
    text = _module(
        _bound("t", 2),
        "%a = OpTypeAccelerationStructureKHR\n%p = OpTypePointer UniformConstant %a\n"
        "%t = OpVariable %p UniformConstant\n",
    )
    with pytest.raises(
        InterfaceChanged, match="binds no OpTypeAccelerationStructureKHR"
    ):
        vulkan_resources.declarations(text)


def test_element_bytes_store_the_texels_of_glsl_resources_in_the_vulkan_format():
    sampled = {
        "type": vulkan_resources.SAMPLED,
        "dimension": "2D",
        "element": "float",
        "format": "rgba32f",
    }
    assert vulkan_resources.element_bytes(sampled, 1) == glsl_resources.texels(
        sampled, 1
    ) + glsl_resources.texels(sampled, 1, 1)
    depth = dict(sampled, format=glsl_resources.DEPTH)
    assert len(vulkan_resources.element_bytes(depth, 0)) == (16 + 4) * 4
    narrow = dict(sampled, type=vulkan_resources.STORAGE_IMAGE, format="r32f")
    values = struct.unpack("<64f", glsl_resources.texels(narrow, 0))
    assert vulkan_resources.element_bytes(narrow, 0) == struct.pack(
        "<16f", *values[::4]
    )
    unorm = dict(narrow, format="rgba8")
    data = vulkan_resources.element_bytes(unorm, 0)
    assert len(data) == 16 * 4 and data != bytes(len(data))
    half = dict(narrow, dimension="Cube", format="rg16f")
    assert len(vulkan_resources.element_bytes(half, 0)) == 6 * 16 * 2 * 2
    texel = {
        "type": vulkan_resources.STORAGE_TEXEL,
        "dimension": "Buffer",
        "element": "uint",
        "format": "r32ui",
    }
    assert vulkan_resources.element_bytes(texel, 2) == glsl_resources.buffer_texels(
        texel, 2
    )
    with pytest.raises(
        InterfaceChanged, match="Vulkan harness creates no rgba16i buffer texture"
    ):
        vulkan_resources.element_bytes(dict(texel, element="int", format="rgba16i"), 0)


def test_manifest_lists_every_descriptor_with_its_texels(tmp_path):
    records = vulkan_resources.declarations(_SEPARATE)
    manifest = vulkan_resources.manifest(records, tmp_path)
    lines = manifest.read_text().splitlines()
    assert lines[0] == "0 3 2 1 109 1 1 4 4 1 1 2 1 0 resource0.bin"
    assert lines[1] == "0 4 2 1 109 1 1 4 4 1 1 2 1 0 resource1.bin"
    assert lines[2] == "0 5 0 1 0 0 0 1 1 1 1 1 1 0 -"
    assert (tmp_path / "resource0.bin").read_bytes() != (
        tmp_path / "resource1.bin"
    ).read_bytes()
    assert len((tmp_path / "resource1.bin").read_bytes()) == (16 + 4) * 16


def test_alternate_texture_payload_does_not_reorder_descriptors(tmp_path):
    records = vulkan_resources.declarations(_SEPARATE)
    original = vulkan_resources.manifest(records, tmp_path).read_bytes()
    paths = [tmp_path / f"resource{i}.bin" for i in (0, 1)]
    before = [p.read_bytes() for p in paths]
    vulkan_resources.seed_sampled_images(records, 5)
    assert vulkan_resources.manifest(records, tmp_path).read_bytes() == original
    assert "texel_seed" not in records[2]
    for i, path in enumerate(paths):
        assert records[i]["ordinal"] == i
        assert before[i] == vulkan_resources.element_bytes(records[i], i)
        assert path.read_bytes() == vulkan_resources.element_bytes(records[i], i + 5)
        assert path.read_bytes() != before[i]


@pytest.mark.parametrize("dimension", ["2D", "Buffer"])
def test_seed_changes_only_read_only_texels_in_a_mixed_manifest(tmp_path, dimension):
    declarations = _module(
        _bound("sample", 3) + _bound("storage", 4),
        f"""%tex = OpTypeImage %float {dimension} 0 0 0 1 Unknown
%combined = OpTypeSampledImage %tex
%pc = OpTypePointer UniformConstant %combined
%sample = OpVariable %pc UniformConstant
%img = OpTypeImage %float {dimension} 0 0 0 2 Rgba32f
%ps = OpTypePointer UniformConstant %img
%storage = OpVariable %ps UniformConstant
""",
    )
    records = vulkan_resources.declarations(declarations)
    original = vulkan_resources.manifest(records, tmp_path).read_bytes()
    sampled, stored = (tmp_path / f"resource{i}.bin" for i in (0, 1))
    before, untouched = sampled.read_bytes(), stored.read_bytes()
    vulkan_resources.seed_sampled_images(records, 5)
    assert vulkan_resources.manifest(records, tmp_path).read_bytes() == original
    assert sampled.read_bytes() == vulkan_resources.element_bytes(records[0], 5)
    assert sampled.read_bytes() != before
    assert stored.read_bytes() == untouched
    assert "texel_seed" not in records[1]
    with pytest.raises(InterfaceChanged):
        vulkan_resources.seed_sampled_images(records[1:], 5)


def test_a_multisampled_texture_blocks_all_seeding():
    records = [
        {"type": vulkan_resources.SAMPLED, "dimension": "2D"},
        {"type": vulkan_resources.COMBINED, "dimension": "2DMS"},
    ]
    with pytest.raises(InterfaceChanged):
        vulkan_resources.seed_sampled_images(records, 5)
    assert all("texel_seed" not in record for record in records)


@pytest.mark.parametrize("seed", [-1, True, 0.5])
def test_invalid_image_seeds_are_rejected(seed):
    records = vulkan_resources.declarations(_SEPARATE)
    with pytest.raises(InterfaceChanged):
        vulkan_resources.seed_sampled_images(records, seed)
    with pytest.raises(InterfaceChanged):
        vulkan_resources.seed_sampled_images(records[2:], 5)


@pytest.mark.parametrize("depth, array", [(0, 1), (1, 0), (1, 1)])
def test_widened_textures_keep_the_source_rows_and_mip_levels(tmp_path, depth, array):
    source = _SEPARATE.replace("2D 0 0", f"1D {depth} {array}")
    # Shift the first texture binding without changing the texture ordinals.
    translated = source.replace("1D", "2D").replace("Binding 3", "Binding 2")
    original = vulkan_resources.declarations(source)
    records = vulkan_resources.declarations(translated)
    vulkan_resources.bind_texture_rows(records, source)
    lines = vulkan_resources.manifest(records, tmp_path).read_text().splitlines()
    for index in (0, 1):
        # VkImageType 2D, VkImageViewType 2D or 2D_ARRAY, one row of 64 per layer and two levels.
        assert list(map(int, lines[index].split()[5:12])) == [
            1,
            5 if array else 1,
            64,
            1,
            1,
            2 if array else 1,
            2,
        ]
        assert (tmp_path / f"resource{index}.bin").read_bytes() == (
            vulkan_resources.element_bytes(original[index], index)
        )


@pytest.mark.parametrize("array", (0, 1))
def test_gles_widens_storage_images_without_changing_texels(tmp_path, array):
    source = _SEPARATE.replace("2D 0 0 0 1 Unknown", f"1D 0 {array} 0 2 Rgba32f")
    translated = source.replace("1D", "2D").replace("Binding 3", "Binding 2")
    original = vulkan_resources.declarations(source)
    records = vulkan_resources.declarations(translated)
    vulkan_resources.bind_texture_rows(records, source, target="gles")
    lines = vulkan_resources.manifest(records, tmp_path).read_text().splitlines()
    for index in (0, 1):
        # A 2D view, 64 texels per row, one row per layer and a single mip.
        assert list(map(int, lines[index].split()[5:12])) == [
            1,
            5 if array else 1,
            64,
            1,
            1,
            2 if array else 1,
            1,
        ]
        assert (tmp_path / f"resource{index}.bin").read_bytes() == (
            vulkan_resources.element_bytes(original[index], index)
        )


def test_gles_row_matching_preserves_storage_format_and_layers():
    source = _SEPARATE.replace("2D 0 0 0 1 Unknown", "1D 0 0 0 2 Rgba32f")
    for change in (
        source.replace("1D", "2D").replace("Rgba32f", "R32f"),
        source.replace("1D 0 0", "2D 0 1"),
        _SEPARATE,
    ):
        records = vulkan_resources.declarations(change)
        vulkan_resources.bind_texture_rows(records, source, target="gles")
        assert records == vulkan_resources.declarations(change)


def test_native_2d_images_and_unrelated_changes_keep_their_own_shape():
    records = vulkan_resources.declarations(_SEPARATE)
    for source in (
        _SEPARATE,
        _SEPARATE.replace("2D", "1D"),  # WGSL has regular 1D textures.
        _SEPARATE.replace("2D 0 0", "1D 0 1"),  # A lost layer count.
        _SEPARATE.replace("2D 0 0", "1D 1 0"),  # A lost depth format.
    ):
        vulkan_resources.bind_texture_rows(records, source)
        assert records == vulkan_resources.declarations(_SEPARATE)


def test_interface_takes_constants_from_another_set_and_refuses_storage_there(tmp_path):
    constants = _module(
        _bound("params", 3, 1)
        + "OpDecorate %P Block\nOpMemberDecorate %P 0 Offset 0\n",
        "%P = OpTypeStruct %float\n%pP = OpTypePointer Uniform %P\n%params = OpVariable %pP Uniform\n",
    )
    path = tmp_path / "probe.spvasm"
    path.write_text(constants)
    found = interface(path, "spirv", 1, True)
    assert found["constants"] == {"slot": 3, "kind": "uniform", "set": 1}
    # A uniform block in another set may reuse a storage buffer's binding number.
    path.write_text(constants.replace("Binding 3", "Binding 1"))
    assert interface(path, "spirv", 1, True)["constants"]["slot"] == 1
    path.write_text(_module().replace("%out DescriptorSet 0", "%out DescriptorSet 2"))
    with pytest.raises(InterfaceChanged, match=r"storage-buffer descriptor sets \[2\]"):
        interface(path, "spirv", 1)
    path.write_text(_SEPARATE.replace("%smp Binding 5", "%smp Binding 1"))
    with pytest.raises(InterfaceChanged, match="shares a binding"):
        interface(path, "spirv", 1)


@pytest.mark.parametrize(
    "declaration,value,word",
    [
        ("OpSpecConstant %int 3", -5, 0xFFFFFFFB),
        ("OpSpecConstant %float 1.5", -2.25, 0xC0100000),
        ("OpSpecConstantTrue %bool", False, 0),
        ("OpSpecConstantFalse %bool", True, 1),
    ],
)
def test_vulkan_specialization_is_an_optional_typed_word(
    tmp_path, declaration, value, word
):
    path = tmp_path / "probe.spvasm"
    path.write_text(
        _module(
            "OpDecorate %k SpecId 0\n",
            f"%bool = OpTypeBool\n%k = {declaration}\n",
        )
    )
    assert "specialization" not in interface(path, "spirv", 1)
    assert interface(path, "spirv", 1, spec_id_zero=value)["specialization"] == word


def test_vulkan_rejects_missing_ambiguous_or_incompatible_specializations(tmp_path):
    path = tmp_path / "probe.spvasm"
    module = _module("OpDecorate %k SpecId 0\n", "%k = OpSpecConstant %int 3\n")
    for source, value in (
        (_module(), 5),
        (module.replace("SpecId 0", "SpecId 1"), 5),
        (module.replace("SpecId 0", "SpecId 0\nOpDecorate %other SpecId 1"), 5),
        (module.replace("OpTypeInt 32 1", "OpTypeInt 64 1"), 5),
        (module, False),
        (module, 5.0),
        (module, 2**31),
        (module, -(2**31) - 1),
    ):
        path.write_text(source)
        with pytest.raises(InterfaceChanged, match="(?i)specialization"):
            interface(path, "spirv", 1, spec_id_zero=value)


def test_vkrun_checks_specialization_arguments_before_dispatch():
    import subprocess

    from .toolchains import vkrun

    tool = vkrun()
    if not tool.available:
        pytest.skip(tool.reason)
    for arguments in (
        [""],
        ["0000000G"],
        ["-0000001"],
        ["000000000"],
        ["00000000"] * 2,
    ):
        result = subprocess.run(
            [
                *tool.command,
                "unused.spv",
                "main",
                "1",
                "1",
                "1",
                *(f"spec0:{arg}" for arg in arguments),
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 1
        assert "invalid specialization word" in result.stdout


def test_interface_reads_the_workgroup_size_builtin_and_size_ids(tmp_path):
    path = tmp_path / "probe.spvasm"
    spec = _module(
        "OpDecorate %x SpecId 0\nOpDecorate %size BuiltIn WorkgroupSize\n",
        "%v3 = OpTypeVector %uint 3\n%uint_1 = OpConstant %uint 1\n%x = OpSpecConstant %uint 8\n"
        "%size = OpSpecConstantComposite %v3 %x %uint_1 %uint_1\n",
    )
    path.write_text(spec)
    assert interface(path, "spirv", 1)["group"] == (8, 1, 1)
    with pytest.raises(InterfaceChanged, match="fixed workgroup"):
        interface(path, "spirv", 1, spec_id_zero=4)
    identified = _module(
        types="%uint_4 = OpConstant %uint 4\n%uint_1 = OpConstant %uint 1\n"
    ).replace(
        "OpExecutionMode %main LocalSize 1 1 1",
        "OpExecutionModeId %main LocalSizeId %uint_4 %uint_1 %uint_1",
    )
    path.write_text(identified)
    assert interface(path, "spirv", 1)["group"] == (4, 1, 1)


_GROUP_X = _module(
    "OpDecorate %x SpecId 0\nOpDecorate %size BuiltIn WorkgroupSize\n",
    "%v3 = OpTypeVector %uint 3\n%one = OpConstant %uint 1\n%x = OpSpecConstant %uint 1\n"
    "%size = OpSpecConstantComposite %v3 %x %one %one\n",
)


def test_specialized_group_x_preserves_the_invocation_count(tmp_path):
    from .native import _groups

    path = tmp_path / "probe.spvasm"
    path.write_text(_GROUP_X)
    default = interface(path, "spirv", 1)
    assert "specialization" not in default
    assert _groups(dict(default, threads=64)) == 64
    for width in (1, 4, 128):
        abi = interface(path, "spirv", 1, spec_id_zero=width, specialize_group_x=True)
        assert abi["specialization"] == width and abi["group"] == (width, 1, 1)
        assert _groups(dict(abi, threads=128)) * width == 128


def test_group_x_override_requires_the_exact_axis_and_fixed_other_dimensions(tmp_path):
    path = tmp_path / "probe.spvasm"
    for before, after in (
        ("SpecId 0", "SpecId 1"),
        ("%x %one %one", "%one %x %one"),
        ("%x %one %one", "%x %one %x"),
        ("OpConstant %uint 1", "OpConstant %uint 2"),
        ("OpSpecConstant %uint 1", "OpSpecConstant %uint 8"),
        ("OpTypeInt 32 0", "OpTypeInt 32 1"),
        ("OpSpecConstantComposite", "OpConstantComposite"),
        ("OpDecorate %size BuiltIn WorkgroupSize", ""),
    ):
        assert before in _GROUP_X
        path.write_text(_GROUP_X.replace(before, after))
        with pytest.raises(InterfaceChanged):
            interface(path, "spirv", 1, spec_id_zero=4, specialize_group_x=True)
    path.write_text(_GROUP_X)
    for width in (None, False, 4.0, -1, 0, 129):
        with pytest.raises(InterfaceChanged):
            interface(path, "spirv", 1, spec_id_zero=width, specialize_group_x=True)


def test_incomplete_specialized_workgroups_are_never_dispatched(tmp_path):
    import numpy as np

    from . import runner
    from .cases import Case

    path = tmp_path / "probe.spvasm"
    path.write_text(_GROUP_X)
    case = Case(
        "size",
        "coverage",
        "size",
        "size",
        np.arange(64, dtype=np.float32),
        np.float32,
        src=path,
        lang="spirv",
        group=1,
        threads=64,
        out_count=64,
        spec_id_zero=3,
        specialize_group_x=True,
    )
    cell = runner.prepare(
        case,
        "spirv",
        "reference",
        "default",
        path,
        {"status": "reference"},
        environment="",
        profile="",
    )
    assert cell.outcome == "harness-error"
    assert "whole workgroups" in cell.base["message"]


def test_image_atomics_run_ordered(tmp_path):
    path = tmp_path / "probe.spvasm"
    path.write_text(
        _SEPARATE.replace(
            "OpReturn",
            "%tp = OpImageTexelPointer %pimg %texa %uint_2 %uint_2\nOpReturn",
        )
    )
    assert interface(path, "spirv", 1)["ordered"]


_GLSL = """#version 460
#extension GL_EXT_nonuniform_qualifier : require
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer B0 {{ {element} {input}[]; }};
layout(std430, binding = 1) buffer B1 {{ {element} outp[]; }};
{declarations}
void main() {{
    uint i = gl_GlobalInvocationID.x;
    {body}
}}
"""
_NATIVE = os.environ.get("CROSSTL_CONFORMANCE_NATIVE") == "1"
_TWO = "layout(binding = 3) uniform texture2D a;\nlayout(binding = 4) uniform texture2D b;\nlayout(binding = 5) uniform sampler s;"
_TWO_READ = "outp[i] = textureLod(sampler2D(a, s), vec2(fin[i], 0.5), 0.0).x + textureLod(sampler2D(b, s), vec2(fin[i], 0.25), 0.0).y;"
_RUNTIME = "layout(binding = 3) uniform sampler2D t[];"
_RUNTIME_READ = "outp[i] = textureLod(t[nonuniformEXT(int(abs(fin[i])) & 1)], vec2(fin[i], 0.5), 0.0).z;"
_STORAGE = "layout(r32f, binding = 2) uniform readonly image3D v;"
_STORAGE_READ = "outp[i] = imageLoad(v, ivec3(i % 4u, (i / 4u) % 4u, i / 16u)).x;"
_TEXELS = "layout(binding = 2) uniform itextureBuffer tb;\nlayout(r32i, binding = 3) uniform readonly iimageBuffer ib;"
_TEXELS_READ = "outp[i] = texelFetch(tb, int(i)).y + imageLoad(ib, int(i)).x + iin[i];"
_CUBE = "layout(set = 1, binding = 0) uniform usamplerCube c;"
_CUBE_READ = (
    "outp[i] = textureLod(c, vec3(1.0, float(uin[i] % 3u) - 1.0, 0.5), 0.0).w + uin[i];"
)


_LEVELS = "layout(binding = 3) uniform sampler3D t;"
_LEVELS_READ = "outp[i] = textureLod(t, vec3(fin[i], 0.5, 0.25), float(i % 2u)).x + float(textureQueryLevels(t));"
_SHADOW = (
    "#extension GL_EXT_texture_shadow_lod : require\n"
    "layout(binding = 3) uniform textureCube t;\nlayout(binding = 4) uniform samplerShadow s;"
)
_SHADOW_READ = (
    "outp[i] = textureLod(samplerCubeShadow(t, s), vec4(1.0, fin[i], 0.5, 0.4), 0.0);"
)
_SAMPLES = "layout(binding = 3) uniform sampler2DMSArray t;"
_SAMPLES_READ = "outp[i] = float(textureSamples(t)) + texelFetch(t, ivec3(i % 4u, 0, 1), 1).x + fin[i];"


def _glsl(declarations, body, element="float", input="fin"):
    return _GLSL.format(
        declarations=declarations, body=body, element=element, input=input
    )


def _run(native, translated, *, storage=None):
    from tools.coverage import execution, lowering
    from tools.coverage.model import Feature, Result

    runtime = RUNTIMES["vulkan-lavapipe"]
    provided = provision(runtime)
    if not provided.available:
        pytest.skip(provided.reason)
    if not lowering.can_lower("glsl"):
        pytest.skip("needs glslang and spirv-dis")

    def assemble(text):
        assembly, log = lowering.lower("glsl", text, keep_bindings=True)
        assert assembly, log
        return assembly

    sources = tuple(assemble(text) for text in (native, translated))
    feature = (
        Feature("spirv", "resource", storage, None)
        if storage
        else Feature("spirv", "construct", "vulkan-resources", None)
    )
    [result], used = execution.run(
        [Result(feature, "output", "supported", sources=sources)], runtimes=runtime.id
    )
    assert used == [runtime.id]
    assert result.runtime == runtime.id, result.unrun or result.detail
    return result


def test_resource_controls_reject_failed_compilation_and_unmeasured_results(
    monkeypatch,
):
    from tools.coverage import execution, lowering

    monkeypatch.setattr(
        __name__ + ".provision",
        lambda runtime: Provision(runtime.id, runtime.target, True),
    )
    monkeypatch.setattr(lowering, "can_lower", lambda _: True)
    monkeypatch.setattr(lowering, "lower", lambda *_a, **_kw: ("", "missing extension"))
    with pytest.raises(AssertionError, match="missing extension"):
        _run("reference", "translated")
    monkeypatch.setattr(lowering, "lower", lambda *_a, **_kw: ("assembly", ""))
    monkeypatch.setattr(execution, "run", lambda items, runtimes: (items, [runtimes]))
    with pytest.raises(AssertionError):
        _run("reference", "translated")


@pytest.mark.skipif(
    not _NATIVE, reason="set CROSSTL_CONFORMANCE_NATIVE=1 to execute on native runtimes"
)
@pytest.mark.parametrize(
    "native, translated, expected",
    [
        (
            _glsl(_TWO, _TWO_READ),
            _glsl(_TWO.replace("= 3", "= 6").replace("= 4", "= 7"), _TWO_READ),
            "supported",
        ),
        (
            _glsl(_TWO, _TWO_READ),
            _glsl(_TWO, _TWO_READ.replace("(b, s)", "(a, s)")),
            "wrong",
        ),
        (
            _glsl(_RUNTIME, _RUNTIME_READ),
            _glsl(_RUNTIME.replace("t[]", "t[2]"), _RUNTIME_READ),
            "supported",
        ),
        (
            _glsl(_RUNTIME, _RUNTIME_READ),
            _glsl(_RUNTIME, _RUNTIME_READ.replace("& 1", "& 1 ^ 1")),
            "wrong",
        ),
        (
            _glsl(_STORAGE, _STORAGE_READ),
            _glsl(
                _STORAGE.replace("binding = 2", "set = 3, binding = 0"), _STORAGE_READ
            ),
            "supported",
        ),
        (
            _glsl(_STORAGE, _STORAGE_READ),
            _glsl(_STORAGE, _STORAGE_READ.replace("i % 4u,", "(i + 1u) % 4u,")),
            "wrong",
        ),
        (
            _glsl(_TEXELS, _TEXELS_READ, "int", "iin"),
            _glsl(_TEXELS, _TEXELS_READ, "int", "iin"),
            "supported",
        ),
        (
            _glsl(_TEXELS, _TEXELS_READ, "int", "iin"),
            _glsl(_TEXELS, _TEXELS_READ.replace(").y", ").x"), "int", "iin"),
            "wrong",
        ),
        (
            _glsl(_CUBE, _CUBE_READ, "uint", "uin"),
            _glsl(_CUBE, _CUBE_READ, "uint", "uin"),
            "supported",
        ),
        (
            _glsl(_CUBE, _CUBE_READ, "uint", "uin"),
            _glsl(
                _CUBE, _CUBE_READ.replace("0.5), 0.0)", "-0.5), 0.0)"), "uint", "uin"
            ),
            "wrong",
        ),
        (_glsl(_LEVELS, _LEVELS_READ), _glsl(_LEVELS, _LEVELS_READ), "supported"),
        (
            _glsl(_LEVELS, _LEVELS_READ),
            _glsl(_LEVELS, _LEVELS_READ.replace("float(i % 2u)", "0.0")),
            "wrong",
        ),
        (_glsl(_SHADOW, _SHADOW_READ), _glsl(_SHADOW, _SHADOW_READ), "supported"),
        (
            _glsl(_SHADOW, _SHADOW_READ),
            _glsl(_SHADOW, _SHADOW_READ.replace("0.4", "0.9")),
            "wrong",
        ),
        (_glsl(_SAMPLES, _SAMPLES_READ), _glsl(_SAMPLES, _SAMPLES_READ), "supported"),
        (
            _glsl(_SAMPLES, _SAMPLES_READ),
            _glsl(_SAMPLES, _SAMPLES_READ.replace("textureSamples(t)", "1")),
            "wrong",
        ),
    ],
    ids=[
        "separate-rebound",
        "separate-other-texture",
        "runtime-array-sized",
        "runtime-array-other-element",
        "storage-image-other-set",
        "storage-image-other-texel",
        "texel-buffers",
        "texel-buffer-other-component",
        "cube-set-1",
        "cube-other-face",
        "levels",
        "levels-first-only",
        "cube-shadow",
        "cube-shadow-other-reference",
        "multisampled",
        "multisampled-other-count",
    ],
)
def test_coverage_compares_resource_reads_on_lavapipe(native, translated, expected):
    result = _run(native, translated)
    assert result.outcome == expected, result


@pytest.mark.skipif(
    not _NATIVE, reason="set CROSSTL_CONFORMANCE_NATIVE=1 to execute on native runtimes"
)
@pytest.mark.parametrize("name, before, after", storage_controls.MUTATIONS)
def test_lavapipe_compares_storage_writes(name, before, after):
    storage_controls.compare_writes(_run, name, before, after)


@pytest.mark.skipif(
    not _NATIVE, reason="set CROSSTL_CONFORMANCE_NATIVE=1 to execute on native runtimes"
)
def test_lavapipe_compares_storage_image_sample_counts():
    storage = "layout(rgba32f, binding = 8) uniform image2DMS samples;"
    count = "outp[i] = float(imageSamples(samples)) + fin[i];"
    native = _glsl(storage, count)
    same = _run(native, native)
    assert (same.outcome, same.runtime) == ("supported", "vulkan-lavapipe"), same
    other = _run(native, _glsl(storage, count.replace("+ fin[i]", "+ fin[i] + 1.0")))
    assert (other.outcome, other.runtime) == ("wrong", "vulkan-lavapipe"), other


@pytest.mark.skipif(
    not _NATIVE, reason="set CROSSTL_CONFORMANCE_NATIVE=1 to execute on native runtimes"
)
def test_wgsl_reads_the_same_row_and_layer_as_hlsl(tmp_path):
    import crosstl
    from tools.coverage import execution, lowering, validators
    from tools.coverage.model import PAIR, Feature, Result

    if not all(lowering.can_lower(target) for target in ("hlsl", "wgsl")):
        pytest.skip("needs DXC and naga")
    if not (validators.command("spirv-as") and validators.command("spirv-val")):
        pytest.skip("needs spirv-as and spirv-val")
    runtime = provision("vulkan-lavapipe")
    if not runtime.available:
        pytest.skip(runtime.reason)
    native = """RWStructuredBuffer<float> fin : register(u0);
RWStructuredBuffer<float> outp : register(u1);
Texture1DArray<float4> tex : register(t0);
SamplerState smp : register(s0);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    outp[i] = tex.SampleLevel(smp, float2(fin[i], 1.0), 0.0).x;
}
"""
    feature = Feature("hlsl", "function", "Texture1DArray.SampleLevel", None)
    path = tmp_path / "sample.hlsl"
    probes = []
    for source in (native, native.replace("fin[i], 1.0", "fin[i], 0.0")):
        path.write_text(source)
        wgsl = crosstl.translate(str(path), backend="wgsl", format_output=False)
        probes.append(
            Result(feature, PAIR, "supported", sources=(native, wgsl), into="wgsl")
        )
    (same, other_layer), used = execution.run(probes, runtimes="vulkan-lavapipe")
    assert used == ["vulkan-lavapipe"]
    assert (same.outcome, same.runtime) == ("supported", "vulkan-lavapipe")
    assert other_layer.outcome == "wrong" and execution.DIVERGED in other_layer.detail
