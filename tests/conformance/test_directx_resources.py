"""The resources besides its buffers that the D3D12 harness binds for an HLSL kernel (:mod:`.directx_resources`).

The interface reads them from the kernel, the request encodes them as the worker's extended views, and the worker's
portable request parser (``--validate``) accepts every request the harness writes and refuses malformed views.
"""

import os
import struct

import numpy as np
import pytest

from . import directx_resources, native
from .interface import InterfaceChanged, interface
from .process import run
from .runtimes import RUNTIMES, provision

SHADER = b"DXBC" + bytes(60)
_BUFFERS = (
    "RWStructuredBuffer<float> fin : register(u0);\n"
    "RWStructuredBuffer<float4> outp : register(u1);\n"
)
_ENTRY = (
    "[numthreads(1, 1, 1)]\nvoid main(uint3 id : SV_DispatchThreadID) {{\n    {}\n}}\n"
)


def _kernel(declarations, body="outp[id.x] = 0.0;"):
    return _BUFFERS + declarations + "\n" + _ENTRY.format(body)


def _interface(tmp_path, text, name="a.hlsl"):
    path = tmp_path / name
    path.write_text(text)
    return interface(path, "hlsl", 1)


def test_the_interface_reads_textures_samplers_and_other_buffers(tmp_path):
    found = _interface(
        tmp_path,
        _kernel(
            "Texture2D<float4> tex : register(t1);\n"
            "SamplerState smp : register(s0);\n"
            "Buffer<uint4> typed : register(t3);\n"
            "RWByteAddressBuffer raw : register(u8);\n"
            "AppendStructuredBuffer<float> queue : register(u9);\n"
            "RWTexture2D<float> img[2] : register(u3);\n"
        ),
    )
    assert found["bindings"] == (0, 1)
    assert [resource["name"] for resource in found["resources"]] == ["fin", "outp"]
    extras = {(record["name"], record["element"]): record for record in found["extras"]}
    assert [record["register"] for record in found["extras"]] == [
        "s0",
        "t1",
        "t3",
        "u3",
        "u4",
        "u8",
        "u9",
    ]
    # Each register class numbers its resources in register order, counting array elements.
    assert [record["ordinal"] for record in found["extras"]] == [0, 0, 1, 0, 1, 2, 3]
    texture = extras["tex", 0]
    assert (texture["kind"], texture["format"], texture["texel"]) == ("texture", 2, 16)
    assert (texture["dimension"], texture["extent"]) == (3, (4, 4, 1))
    assert extras["typed", 0]["kind"] == "typed" and extras["typed", 0]["format"] == 3
    assert extras["raw", 0]["kind"] == "raw"
    assert extras["queue", 0]["counter"] == "append"
    assert extras["queue", 0]["stride"] == 4
    assert extras["img", 1]["format"] == 41 and extras["img", 1]["register"] == "u4"
    assert extras["smp", 0] == dict(extras["smp", 0], kind="sampler", comparison=0)


def test_a_kernel_without_other_resources_keeps_its_interface(tmp_path):
    found = _interface(tmp_path, _kernel(""))
    assert "extras" not in found
    assert found["resources"][1] == {
        "register": "u1",
        "name": "outp",
        "kind": "structured",
        "stride": 16,
    }


def test_a_translation_that_renumbers_registers_reads_the_same_contents(tmp_path):
    """A probe at t1 and u8 and its translation at t0 and u2 get the same texels and words."""
    native_records = _interface(
        tmp_path,
        _kernel(
            "Texture2DArray<float4> tex : register(t1);\n"
            "SamplerState smp : register(s0);\n"
            "RWByteAddressBuffer obj : register(u8);\n"
        ),
        "native.hlsl",
    )["extras"]
    translated = _interface(
        tmp_path,
        _kernel(
            "Texture2DArray tex : register(t0);\n"
            "SamplerState smp : register(s0);\n"
            "RWByteAddressBuffer obj : register(u2);\n"
        ),
        "translated.hlsl",
    )["extras"]
    assert [
        directx_resources.contents(record)
        for record in native_records
        if record["kind"] != "sampler"
    ] == [
        directx_resources.contents(record)
        for record in translated
        if record["kind"] != "sampler"
    ]


def test_contents_fill_every_texel_and_differ_between_resources(tmp_path):
    found = _interface(
        tmp_path,
        _kernel(
            "TextureCubeArray<float4> cubes : register(t0);\n"
            "Texture3D<uint2> volume : register(t1);\n"
            "RWTexture1D<unorm float4> line : register(u2);\n"
            "ConsumeStructuredBuffer<float2> queue : register(u3);\n"
        ),
    )["extras"]
    cubes, volume, line, queue = found
    assert len(directx_resources.contents(cubes)) == 16 * (4 * 4 + 2 * 2) * 12
    assert len(directx_resources.contents(volume)) == 8 * (4 * 4 * 4 + 2 * 2 * 2)
    assert len(directx_resources.contents(line)) == 4 * 64
    words = struct.unpack("<128f", directx_resources.contents(queue))
    # Every element of a consume buffer is the same, so the order threads consume in does not matter.
    assert words[0::2] == (words[0],) * 64 and words[1::2] == (words[1],) * 64
    texels = struct.unpack("<960f", directx_resources.contents(cubes))
    assert all(texels) and len(set(texels)) > 200
    assert volume["ordinal"] == 1
    assert directx_resources.contents(volume) != directx_resources.contents(
        dict(volume, ordinal=0)
    )


def test_the_second_level_differs_at_every_coordinate(tmp_path):
    declared = {
        "Texture1D<uint4>": (1, 64),
        "Texture1DArray<uint4>": (2, 64),
        "Texture2D<uint4>": (1, 4, 4),
        "Texture2DArray<uint4>": (2, 4, 4),
        "TextureCubeArray<uint4>": (12, 4, 4),
    }
    for kind, (layers, *side) in declared.items():
        [record] = _interface(tmp_path, _kernel(f"{kind} tex : register(t1);\n"))[
            "extras"
        ]
        texels = np.frombuffer(directx_resources.contents(record), "<u4")
        # Direct3D orders the subresources by array slice, then by level.
        slices = texels.reshape(layers, -1, 4)
        full = slices[:, : np.prod(side)].reshape(layers, *side, 4)
        half = slices[:, np.prod(side) :].reshape(layers, *(n // 2 for n in side), 4)
        for axis in range(1, 1 + len(side)):
            half = half.repeat(2, axis)
        assert full.shape == half.shape and (full != half).all(), kind
    [record] = _interface(tmp_path, _kernel("RWTexture2D<uint4> img : register(u2);"))[
        "extras"
    ]
    assert record["levels"] == 1 and len(directx_resources.contents(record)) == 256


def test_a_comparison_sampler_makes_float_textures_single_channel(tmp_path):
    found = _interface(
        tmp_path,
        _kernel(
            "Texture2D<float4> tex : register(t0);\n"
            "SamplerComparisonState cmp : register(s1);\n"
        ),
    )["extras"]
    sampler, texture = found
    assert sampler["comparison"] == 1
    assert (texture["format"], texture["texel"], texture["components"]) == (41, 4, 1)


@pytest.mark.parametrize(
    ("declarations", "body", "message"),
    [
        ("Texture2DMS<float4> obj : register(t0);", "", "binds no Texture2DMS"),
        ("Texture2D<float4> tex[] : register(t0);", "", "unsized array"),
        ("SamplerState smp[2] : register(s0);", "", "sampler array"),
        ("Texture2D<half4> tex : register(t0);", "", "no format"),
        ("RWTexture2D<float3> img : register(u2);", "", "no format"),
        ("Texture2D<float4> tex : register(u2);", "", "Register class u"),
        (
            "RWStructuredBuffer<float> obj : register(u2);",
            "outp[id.x] = obj.IncrementCounter();",
            "counter values of obj",
        ),
        (
            "RWByteAddressBuffer obj : register(u2);",
            "uint r; obj.InterlockedAdd(0, 1, r); outp[id.x] = r;",
            "InterlockedAdd returns the original value of obj",
        ),
        (
            "RWTexture2D<uint> img : register(u2);",
            "uint r; InterlockedMax(img[uint2(0, 0)], 1, r); outp[id.x] = r;",
            "InterlockedMax returns the original value of img",
        ),
    ],
)
def test_resources_without_repeatable_contents_are_refused(
    tmp_path, declarations, body, message
):
    with pytest.raises(InterfaceChanged, match=message):
        _interface(tmp_path, _kernel(declarations, body or "outp[id.x] = 0.0;"))


def test_interlocked_operations_without_an_original_value_run(tmp_path):
    found = _interface(
        tmp_path,
        _kernel(
            "RWByteAddressBuffer obj : register(u2);",
            "obj.InterlockedAdd(0, 1); uint r; InterlockedAdd(outp[0].x, 1, r);",
        ),
    )
    assert [record["name"] for record in found["extras"]] == ["obj"]


_ALL = (
    "Texture1D<float4> a : register(t0);\n"
    "Texture1DArray<float4> b : register(t1);\n"
    "Texture2D<float4> c[2] : register(t2);\n"
    "Texture2DArray<int4> d : register(t4);\n"
    "Texture3D<float> e : register(t5);\n"
    "TextureCube<float4> f : register(t6);\n"
    "TextureCubeArray<float4> g : register(t7);\n"
    "Buffer<float4> h : register(t8);\n"
    "StructuredBuffer<float> i : register(t9);\n"
    "ByteAddressBuffer j : register(t10);\n"
    "RWTexture1DArray<uint> k : register(u2);\n"
    "RWTexture3D<float4> l : register(u3);\n"
    "RWBuffer<int2> m : register(u4);\n"
    "RWStructuredBuffer<float4> n : register(u5);\n"
    "AppendStructuredBuffer<float> o : register(u6);\n"
    "ConsumeStructuredBuffer<uint> p : register(u7);\n"
    "RWByteAddressBuffer q : register(u8);\n"
    "SamplerState r : register(s0);\n"
    "SamplerComparisonState s : register(s1);\n"
)


def _job(tmp_path, found):
    (tmp_path / "input.bin").write_bytes(bytes(256))
    (tmp_path / "output.bin").write_bytes(bytes(1024))
    return {
        "directory": str(tmp_path),
        "threads": 64,
        "group": [1, 1, 1],
        "runtime": "d3d12-warp",
        **found,
    }


def test_the_worker_accepts_every_resource_the_harness_binds(
    tmp_path, d3d12_request_parser
):
    found = _interface(tmp_path, _kernel(_ALL))
    payload, files, sizes = native.d3d12_request(_job(tmp_path, found), SHADER)
    assert files == ["input.bin", "output.bin"]
    # The two buffers, then one allocation per resource that is not a sampler, and a counter after each of the
    # three structured buffers that have one.
    assert len(sizes) == 2 + 18 + 3
    request = tmp_path / "request.bin"
    request.write_bytes(payload)
    checked = run([d3d12_request_parser, request, "--validate"])
    assert checked.status == "accepted", checked.log
    assert checked.log.strip() == f"{len(sizes)} allocations, 1 dispatches"


def _request(allocations, views):
    parts = [struct.pack("<II", native.D3D12_REQUEST, len(allocations))]
    for allocation in allocations:
        parts += [struct.pack("<Q", len(allocation)), allocation]
    parts += [
        struct.pack("<IQ", 1, len(SHADER)),
        SHADER,
        struct.pack("<4I", 1, 1, 1, len(views)),
    ]
    return b"".join(parts + views)


def _view(kind, slot, allocation, stride, length, *trailer):
    view = struct.pack("<4I2Q", kind, slot, allocation, stride, 0, length)
    return (
        view + struct.pack("<8I", *trailer, *(0,) * (8 - len(trailer)))
        if kind & 8
        else view
    )


@pytest.mark.parametrize(
    "texture,dimension,layers", [("Texture2DMS", 8, 1), ("Texture2DMSArray", 9, 2)]
)
def test_query_views_need_no_texel_upload(
    tmp_path, d3d12_request_parser, texture, dimension, layers
):
    path = tmp_path / "query.hlsl"
    path.write_text(
        _kernel(
            f"{texture}<float4> obj : register(t4);",
            "outp[id.x] = float4(obj.GetSamplePosition(id.x), 0, 1);",
        )
    )
    query = (texture, "GetSamplePosition", "t4")
    found = interface(path, "hlsl", 1, d3d12_sample_query=query)
    allocations, views = directx_resources.views(found["extras"], 2)
    assert not allocations
    assert views == [_view(9, 4, 0, 0, 0, 28, 4, dimension, 7, 3, layers, 0, 1)]
    request = tmp_path / "query.bin"
    request.write_bytes(
        _request(
            [bytes(16), bytes(64)],
            [_view(2, 0, 0, 4, 16), _view(2, 1, 1, 16, 64), *views],
        )
    )
    checked = run([d3d12_request_parser, request, "--validate"])
    assert checked.status == "accepted", checked.log


@pytest.mark.parametrize(
    "texture,dimension,layers", [("Texture2DMS", 10, 1), ("Texture2DMSArray", 11, 4)]
)
def test_load_views_request_the_draw_without_a_fake_upload(
    tmp_path, d3d12_request_parser, texture, dimension, layers
):
    path = tmp_path / "load.hlsl"
    path.write_text(_kernel(f"{texture}<float4> obj : register(t2);"))
    found = interface(path, "hlsl", 1, d3d12_sample_query=(texture, "Load", "t2"))
    allocations, views = directx_resources.views(found["extras"], 2)
    assert not allocations
    assert views == [_view(9, 2, 0, 0, 0, 10, 8, dimension, 4, 4, layers, 0, 1)]
    request = tmp_path / "load.bin"
    request.write_bytes(
        _request(
            [bytes(16), bytes(64)],
            [_view(2, 0, 0, 4, 16), _view(2, 1, 1, 16, 64), *views],
        )
    )
    checked = run([d3d12_request_parser, request, "--validate"])
    assert checked.status == "accepted", checked.log


@pytest.mark.parametrize("method", ["GetDimensions", "GetSamplePosition", "Load"])
@pytest.mark.parametrize("array", [False, True])
def test_multisample_uavs_keep_distinct_descriptors(
    tmp_path, d3d12_request_parser, method, array
):
    texture = "RWTexture2DMSArray" if array else "RWTexture2DMS"
    path = tmp_path / "read.hlsl"
    path.write_text(_kernel(f"{texture}<float4> obj : register(u8);"))
    found = interface(path, "hlsl", 1, d3d12_sample_query=(texture, method, "u8"))
    allocations, views = directx_resources.views(found["extras"], 2)
    assert not allocations
    if method == "Load":
        layout = (10, 8, 15 if array else 14, 4, 4, 4 if array else 1)
    else:
        layout = (28, 4, 13 if array else 12, 7, 3, 2 if array else 1)
    assert views == [_view(10, 8, 0, 0, 0, *layout, 0, 1)]
    request = tmp_path / "uav.bin"
    request.write_bytes(
        _request(
            [bytes(16), bytes(64)],
            [
                _view(2, 0, 0, 4, 16),
                _view(2, 1, 1, 16, 64),
                *views,
            ],
        )
    )
    checked = run([d3d12_request_parser, request, "--validate"])
    assert checked.status == "accepted", checked.log
    for wrong in (
        ("Texture2DMS", method, "t2"),
        (texture, method, "u7"),
        (texture, "Store", "u8"),
    ):
        with pytest.raises(InterfaceChanged):
            interface(path, "hlsl", 1, d3d12_sample_query=wrong)


@pytest.mark.parametrize(
    "declaration",
    [
        "RWTexture2DMS<float4> obj : register(u4);",
        "Texture2DMSArray<float4> obj : register(t4);",
        "Texture2DMS<float4, 2> obj : register(t4);",
        "Texture2DMS<float4> obj[2] : register(t4);",
        "Texture2DMS<float4> obj : register(t5);",
        "Texture2DMS<float4> obj : register(t4);\nTexture2D<float4> other : register(t5);",
    ],
)
def test_a_query_requires_the_exact_read_only_view(tmp_path, declaration):
    path = tmp_path / "wrong.hlsl"
    path.write_text(_kernel(declaration))
    with pytest.raises(InterfaceChanged, match="Expected one Texture2DMS"):
        interface(
            path, "hlsl", 1, d3d12_sample_query=("Texture2DMS", "GetDimensions", "t4")
        )


@pytest.mark.parametrize(
    ("views", "message"),
    [
        # A multisample SRV query rejects UAV access, alternate shapes or mips and texel data.
        ([_view(10, 4, 0, 0, 0, 28, 4, 8, 7, 3, 1, 0, 1)], "invalid multisample"),
        ([_view(9, 4, 0, 0, 0, 28, 4, 9, 7, 3, 1, 0, 1)], "invalid multisample"),
        ([_view(9, 4, 0, 0, 0, 28, 4, 8, 7, 3, 1, 0, 2)], "invalid multisample"),
        ([_view(9, 4, 0, 0, 84, 28, 4, 8, 7, 3, 1, 0, 1)], "invalid multisample"),
        # A rendered view cannot alias an upload, use query formats, expose a UAV or add mips.
        ([_view(9, 4, 0, 0, 8, 10, 8, 10, 4, 4, 1, 0, 1)], "invalid multisample"),
        ([_view(9, 4, 0, 0, 0, 28, 4, 10, 4, 4, 1, 0, 1)], "invalid multisample"),
        ([_view(10, 4, 0, 0, 0, 10, 8, 10, 4, 4, 1, 0, 1)], "invalid multisample"),
        ([_view(9, 4, 0, 0, 0, 10, 8, 11, 4, 4, 4, 0, 2)], "invalid multisample"),
        ([_view(9, 4, 0, 0, 0, 10, 8, 11, 4, 4, 2, 0, 1)], "invalid multisample"),
        # A multisample UAV requires the UAV kind and its exact shape. A counter is invalid.
        ([_view(9, 8, 0, 0, 0, 28, 4, 12, 7, 3, 1, 0, 1)], "invalid multisample"),
        ([_view(10, 8, 0, 0, 0, 28, 4, 13, 7, 3, 1, 0, 1)], "invalid multisample"),
        ([_view(10, 8, 0, 0, 0, 10, 8, 14, 4, 4, 1, 1, 1)], "invalid multisample"),
        ([_view(10, 8, 0, 0, 0, 10, 8, 15, 4, 4, 4, 0, 2)], "invalid multisample"),
        # A cube texture has no unordered-access view.
        ([_view(2 | 8, 0, 0, 0, 16 * 96, 2, 16, 6, 4, 4, 6)], "invalid texture view"),
        ([_view(1 | 8, 0, 0, 0, 16 * 15, 2, 16, 3, 4, 4, 1)], "length does not match"),
        ([_view(1 | 8, 0, 0, 0, 16 * 16, 2, 16, 3, 4, 4, 2)], "invalid texture view"),
        ([_view(3 | 8, 0, 1, 0, 0, 0)], "invalid sampler"),
        ([_view(3, 0, 0, 0, 0)], "invalid sampler"),
        ([_view(2 | 4 | 8, 0, 0, 0, 256, 0, 0, 0, 0, 0, 0, 2)], "invalid UAV counter"),
        ([_view(1 | 8, 0, 0, 0, 256, 2, 12)], "invalid typed-buffer view"),
        ([_view(1 | 16, 1, 0, 4, 256)], "continued descriptor range"),
        (
            [_view(1 | 8, 0, 0, 0, 256, 0, 0, 0, 0, 0, 0, 0, 7)],
            "invalid view extension",
        ),
        # Two levels of a 4 x 4 texture hold 20 texels, and it has no more than three.
        (
            [_view(1 | 8, 0, 0, 0, 256, 2, 16, 3, 4, 4, 1, 0, 2)],
            "length does not match",
        ),
        (
            [_view(1 | 8, 0, 0, 0, 352, 2, 16, 3, 4, 4, 1, 0, 4)],
            "invalid texture mip levels",
        ),
        (
            [_view(2 | 8, 0, 0, 0, 320, 2, 16, 3, 4, 4, 1, 0, 2)],
            "invalid texture mip levels",
        ),
    ],
)
def test_the_worker_refuses_malformed_resource_views(
    tmp_path, views, message, d3d12_request_parser
):
    request = tmp_path / "request.bin"
    request.write_bytes(_request([bytes(4096), bytes(16)], views))
    checked = run([d3d12_request_parser, request, "--validate"])
    assert checked.status != "accepted"
    assert message in checked.log


_LEVELS_READ = "outp[id.x] = tex.SampleLevel(smp, float2(fin[id.x], 0.5), 1.0);"


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="set CROSSTL_CONFORMANCE_NATIVE=1 to execute on native runtimes",
)
@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (_LEVELS_READ, "supported"),
        (_LEVELS_READ.replace("1.0)", "0.0)"), "wrong"),
        (
            "outp[id.x] = tex.Load(int3(int(frac(fin[id.x]) * 2.0), 1, 1));",
            "supported",
        ),
    ],
    ids=["same", "other-level", "load"],
)
def test_coverage_compares_the_levels_of_textures_on_warp(body, expected):
    from tools.coverage import execution
    from tools.coverage.model import Feature, Result

    runtime = RUNTIMES["d3d12-warp"]
    provided = provision(runtime)
    if not provided.available:
        pytest.skip(provided.reason)
    textures = (
        "Texture2D<float4> tex : register(t0);\nSamplerState smp : register(s0);\n"
    )
    sources = (_kernel(textures, _LEVELS_READ), _kernel(textures, body))
    [result], used = execution.run(
        [
            Result(
                Feature("hlsl", "construct", "sampled-texture", None),
                "output",
                "supported",
                sources=sources,
            )
        ],
        runtimes=runtime.id,
    )
    assert used == [runtime.id]
    assert result.outcome == expected, result
