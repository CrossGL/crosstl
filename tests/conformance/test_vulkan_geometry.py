"""Exercise the geometry probe stage, including independent adjacency vertices."""

import os
import struct

import pytest

from . import native, process, runtimes, vulkan_draw, vulkan_geometry
from .test_vulkan_draw import _module


@pytest.mark.parametrize(
    "change",
    [
        {"route": "triangle-strip"},
        {"route": "vertex"},
        {"route": ""},
        {"geometry": None},
        {"geometry": ""},
        {"geometry": 7},
        {"capture": "read.geom", "route": "vertex"},
        {"point": True},
        {"depth": True},
        {"colors": 2},
        {"sample_reader": "read.frag"},
        {"draw_parameters": True},
        {"geometry_shader": True},
    ],
)
def test_other_draw_modes_cannot_use_a_geometry_probe(change):
    with pytest.raises(ValueError):
        native.execute_vulkan_draw(
            dict(colors=1, route="lines", geometry="g.spv") | change
        )


@pytest.mark.parametrize("topology", vulkan_geometry.TOPOLOGIES)
def test_missing_geometry_support_never_falls_back_to_a_triangle(
    tmp_path, monkeypatch, topology
):
    def unsupported(command, **kwargs):
        assert command[1:5] == [
            "--geometry-" + topology,
            "v.spv",
            "f.spv",
            "custom_geometry",
        ]
        assert command[6:] == ["g.spv", "--vulkan-memory-model"]
        return process.CommandResult(
            tuple(command),
            "rejected",
            3,
            "unavailable the device has no geometry shader support",
        )

    monkeypatch.setattr(native, "run", unsupported)
    with pytest.raises(native.RuntimeUnavailable, match="no geometry shader support"):
        native.execute_vulkan_draw(
            dict(
                directory=tmp_path,
                vertex="v.spv",
                binary="f.spv",
                entry="custom_geometry",
                colors=1,
                route=topology,
                geometry="g.spv",
                vulkan_memory_model=True,
            )
        )


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="set CROSSTL_CONFORMANCE_NATIVE=1 for a Vulkan draw",
)
@pytest.mark.parametrize(
    "topology, indices, change",
    [
        ("points", (0, 0), ""),
        ("lines", (0, 1), ""),
        ("triangles", (0, 1, 2), ""),
        ("lines-adjacency", (1, 2, 3), ""),
        ("triangles-adjacency", (0, 2, 5), ""),
        ("lines-adjacency", (1, 2, 0), "wrong endpoint"),
        ("triangles-adjacency", (0, 2, 4), "wrong corner"),
        ("points", (0, 0), "scale"),
        ("points", (0, 0), "subpixel"),
        ("points", (0, 0), "depth"),
        ("points", (0, 0), "missing"),
    ],
)
def test_observe_position_of_each_emitted_point(tmp_path, topology, indices, change):
    adjust = {
        "scale": "gl_Position *= 2.0;",
        "subpixel": "gl_Position.x += 0.125 * gl_Position.w;",
        "depth": "gl_Position.z += 0.25 * gl_Position.w;",
    }.get(change, "")
    expression = " + ".join(f"position[{i}]" for i in indices)
    source = f"""#version 450
layout({topology.replace('-', '_')}) in;
layout(points, max_vertices = 1) out;
layout(location = 0) in vec4 position[];
void main() {{
    gl_Position = {expression};
    {adjust}
    {"EmitVertex();" if change != "missing" else ""}
    EndPrimitive();
}}
"""
    image = _readback(tmp_path, topology, source)
    expected = struct.pack("<64f", *vulkan_geometry.expected())
    assert (image == expected) == (not change)


def _readback(tmp_path, topology, source):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    geometry = _module(tmp_path, "probe.geom", source)
    vertex = _module(tmp_path, "probe.vert", vulkan_geometry.vertex(topology))
    fragment = _module(tmp_path, "probe.frag", vulkan_geometry.FRAGMENT)
    job = vulkan_draw.stage(
        tmp_path / "draw",
        runtime,
        vertex,
        fragment,
        "main",
        1,
        route=topology,
        geometry=geometry,
    )
    [record] = runtimes.execute(device, [job], tmp_path)
    assert record["status"] == "executed", record
    assert record["runtime"] == runtime.id and runtime.expect in record["device"]
    return (job.parent / "pixels.bin").read_bytes()


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="set CROSSTL_CONFORMANCE_NATIVE=1 for a Vulkan draw",
)
@pytest.mark.parametrize(
    "count, scale, emit, first_alpha",
    [
        (2, "gl_InvocationID + 1", "true", -6.0),
        (2, "2 - gl_InvocationID", "true", -5.5),
        (2, "1", "true", -12.0),
        (2, "2", "true", -2.75),
        (4, "(gl_InvocationID % 2) + 1", "true", -2.0),
        (2, "4", "true", -0.5625),
        (2, "gl_InvocationID + 1", "gl_InvocationID == 1", -6.5),
        (2, "gl_InvocationID + 1", "gl_InvocationID == 0", -13.0),
        (2, "gl_InvocationID + 1", "false", -14.0),
    ],
)
def test_overlapping_geometry_invocations_are_ordered(
    tmp_path, count, scale, emit, first_alpha
):
    source = f"""#version 450
layout(points, invocations = {count}) in;
layout(points, max_vertices = 1) out;
layout(location = 0) in vec4 position[];
void main() {{
    gl_Position = position[0] * float({scale});
    if ({emit}) EmitVertex();
    EndPrimitive();
}}
"""
    image = _readback(tmp_path, "invocations", source)
    expected = struct.pack("<64f", *vulkan_geometry.expected("invocations"))
    # At (0, 2) the two correct W values are 1 and 2. Check the actual
    # order-sensitive signal independently of the full image oracle.
    assert struct.unpack_from("<f", image, (8 * 4 + 3) * 4) == (first_alpha,)
    assert (image == expected) == (
        count == 2 and scale == "gl_InvocationID + 1" and emit == "true"
    )
