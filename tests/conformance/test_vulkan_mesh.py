"""Observe mesh shader workgroups with no task or vertex shader."""

import os
import struct

import pytest

from . import native, process, runtimes, vulkan_draw, vulkan_mesh
from .test_vulkan_draw import _module


@pytest.mark.parametrize(
    "change",
    [
        {"route": "triangles"},
        {"route": ""},
        {"route": "layer"},
        {"route": "viewport-index"},
        {"route": []},
        {"mesh": None},
        {"mesh": ""},
        {"mesh": ["mesh"]},
        {"vertex": "vertex"},
        {"evaluation": ["control", "evaluation", "reader"]},
        {"colors": 2},
        {"point": True},
        {"depth": True},
        {"sample_reader": "samples"},
        {"geometry": "geometry"},
        {"capture": "capture"},
        {"draw_parameters": True},
    ],
)
def test_mesh_draw_requires_one_pure_mesh_pipeline(change):
    with pytest.raises(ValueError):
        native.execute_vulkan_draw(dict(colors=1, mesh="m.spv", route="mesh") | change)


def test_an_absent_mesh_command_never_uses_an_ordinary_draw(tmp_path, monkeypatch):
    def unavailable(command, **kwargs):
        assert command[1:5] == ["--draw-mesh-triangle", "m.spv", "f.spv", "MSMain"]
        assert command[6:] == ["--vulkan-memory-model", "--geometry-shader"]
        return process.CommandResult(
            tuple(command),
            "rejected",
            3,
            "unavailable mesh draws require Vulkan 1.2 and VK_EXT_mesh_shader",
        )

    monkeypatch.setattr(native, "run", unavailable)
    with pytest.raises(native.RuntimeUnavailable, match="VK_EXT_mesh_shader"):
        native.execute_vulkan_draw(
            dict(
                directory=tmp_path,
                mesh="m.spv",
                binary="f.spv",
                entry="MSMain",
                colors=1,
                route="mesh",
                vulkan_memory_model=True,
                geometry_shader=True,
            )
        )


@pytest.mark.parametrize(
    "route,size,mode",
    [
        ("mesh-layer", 256, "--draw-mesh-layers"),
        ("mesh-layer", 516, "--draw-mesh-layers"),
        ("mesh-viewport-index", 512, "--draw-mesh-viewports"),
        ("mesh-workgroup-id", 252, "--draw-mesh-groups"),
    ],
)
def test_mesh_readback_requires_all_and_only_the_routed_planes(
    tmp_path, monkeypatch, route, size, mode
):
    def wrong_planes(job, args):
        assert args[1] == mode
        (tmp_path / "pixels.bin").write_bytes(bytes(size))

    monkeypatch.setattr(native, "_run_vulkan", wrong_planes)
    with pytest.raises(RuntimeError, match="incomplete Vulkan color"):
        native.execute_vulkan_draw(
            dict(
                directory=tmp_path,
                mesh="m.spv",
                binary="f.spv",
                entry="MSMain",
                colors=1,
                route=route,
            )
        )


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize(
    "name,change",
    [
        ("mesh", ""),
        ("mesh-per-primitive-output", ""),
        ("mesh-primitive-id", ""),
        ("mesh-layer", ""),
        ("mesh-layer", "swapped"),
        ("mesh-viewport-index", ""),
        ("mesh-viewport-index", "swapped"),
        ("mesh", "winding"),
        ("mesh", "missing"),
        ("mesh", "guard"),
        ("mesh-per-primitive-output", "color"),
        ("mesh-primitive-id", "id"),
    ],
)
def test_mesh_triangle_observes_only_three_front_pixels(tmp_path, name, change):
    pixels = _draw(tmp_path, name, change)
    expected = vulkan_mesh.expected(name)
    assert (pixels == struct.pack(f"<{len(expected)}f", *expected)) == (not change)
    if change == "swapped":
        # Require the real alternate destination, not merely any mismatch.
        if name == "mesh-layer":
            assert pixels == struct.pack("<128f", *expected[64:], *expected[:64])
        else:
            written = [
                (i, p)
                for i, p in enumerate(struct.iter_unpack("<4f", pixels))
                if p != (-11, -12, -13, -14)
            ]
            assert written == [
                (4, (0.5, 1.5, 0, 1)),
                (5, (1.5, 1.5, 0, 1)),
                (8, (0.5, 2.5, 0, 1)),
            ]
    if change == "guard":
        assert struct.unpack_from("<4f", pixels, 4 * 16) != (-11, -12, -13, -14)


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize(
    "component,lit",
    [
        ("gl_WorkGroupID.x", (6, 7)),
        ("gl_WorkGroupID.y", ()),
        ("gl_WorkGroupID.z", ()),
        ("0u", ()),
        ("1u", (5, 6, 7, 9)),
    ],
)
def test_mesh_workgroup_requires_two_different_draw_counts(tmp_path, component, lit):
    name = "mesh-workgroup-id"
    pixels = _draw(tmp_path, name, "", x=f"float({component})")
    assert len(pixels) == 256
    for i, actual in enumerate(struct.iter_unpack("<4f", pixels)):
        expected = (
            (i % 4 + 0.5, i // 4 + 0.5, 0, 1) if i in lit else (-11, -12, -13, -14)
        )
        assert actual == expected
    assert (pixels == struct.pack("<64f", *vulkan_mesh.expected(name))) == (
        component == "gl_WorkGroupID.x"
    )


def _draw(tmp_path, name, change, x="1"):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    declaration = write = ""
    if name == "mesh-per-primitive-output":
        declaration = "layout(location=0) perprimitiveEXT out vec4 value[];"
        write = f"value[0] = vec4(1,{1 if change=='color' else 0},0,1);"
    elif name == "mesh-primitive-id":
        write = f"gl_MeshPrimitivesEXT[0].gl_PrimitiveID = {5 if change=='id' else 7};"
    elif name in ("mesh-layer", "mesh-viewport-index"):
        field = "gl_Layer" if name == "mesh-layer" else "gl_ViewportIndex"
        write = f"gl_MeshPrimitivesEXT[0].{field} = {0 if change == 'swapped' else 1};"
    indices = "0,2,1" if change == "winding" else "0,1,2"
    body = f"""
    SetMeshOutputsEXT(3,1);
    gl_MeshVerticesEXT[0].gl_Position = vec4({-1 if change=='guard' else 0},0,0,1);
    gl_MeshVerticesEXT[1].gl_Position = vec4({x},0,0,1);
    gl_MeshVerticesEXT[2].gl_Position = vec4(0,1,0,1);
    gl_PrimitiveTriangleIndicesEXT[0] = uvec3({indices});
    {write}
"""
    mesh = _module(
        tmp_path,
        "probe.mesh",
        f"""#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x=1) in;
layout(triangles, max_vertices=3, max_primitives=1) out;
{declaration}
void main() {{
    {"SetMeshOutputsEXT(0,0);" if change=='missing' else body}
}}
""",
        environment="vulkan1.2",
    )
    fragment = _module(
        tmp_path, "read.frag", vulkan_mesh.reader(name), environment="vulkan1.2"
    )
    job = vulkan_draw.stage(
        tmp_path / "draw",
        runtime,
        None,
        fragment,
        "main",
        1,
        route=vulkan_mesh.route(name),
        mesh=mesh,
        geometry_shader=name == "mesh-primitive-id",
    )
    [result] = runtimes.execute(device, [job], tmp_path)
    assert result["status"] == "executed", result
    assert result["runtime"] == runtime.id and runtime.expect in result["device"]
    return (job.parent / "pixels.bin").read_bytes()
