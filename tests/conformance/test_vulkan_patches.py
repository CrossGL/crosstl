"""Read every pre-raster position of a triangle-domain evaluation shader."""

import os
import struct

import pytest

from . import native, process, runtimes, vulkan_draw, vulkan_patches
from .test_vulkan_draw import _module


@pytest.mark.parametrize(
    "change",
    [
        {"route": "quads"},
        {"route": "vertex"},
        {"route": "layer"},
        {"evaluation": "abc"},
        {"evaluation": ["control", "evaluation"]},
        {"evaluation": ["control", "evaluation", ""]},
        {"colors": 2},
        {"point": True},
        {"depth": True},
        {"sample_reader": "samples"},
        {"geometry_shader": True},
        {"geometry": "geometry"},
        {"capture": "capture"},
        {"draw_parameters": True},
    ],
)
def test_patch_draw_requires_all_three_stages_and_one_color(change):
    with pytest.raises(ValueError):
        native.execute_vulkan_draw(
            dict(
                colors=1,
                evaluation=["control", "evaluation", "reader"],
                route="triangles",
            )
            | change
        )


def test_a_missing_tessellation_feature_never_falls_back_to_a_triangle(
    tmp_path, monkeypatch
):
    def unavailable(command, **kwargs):
        assert command[1:5] == ["--evaluate-triangles", "v.spv", "f.spv", "domain"]
        assert command[6:] == ["c.spv", "e.spv", "g.spv", "--vulkan-memory-model"]
        return process.CommandResult(
            tuple(command),
            "rejected",
            3,
            "unavailable the device has no tessellation shader support",
        )

    monkeypatch.setattr(native, "run", unavailable)
    with pytest.raises(native.RuntimeUnavailable, match="tessellation shader"):
        native.execute_vulkan_draw(
            dict(
                directory=tmp_path,
                vertex="v.spv",
                binary="f.spv",
                entry="domain",
                colors=1,
                route="triangles",
                evaluation=["c.spv", "e.spv", "g.spv"],
                vulkan_memory_model=True,
            )
        )


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize(
    "case,change",
    [
        ("triangle", ""),
        ("clockwise", ""),
        ("levels", ""),
        ("hull", ""),
        ("triangle", "corner"),
        ("clockwise", "winding"),
        ("levels", "factor"),
        ("levels", "swap"),
        ("triangle", "guard"),
    ],
)
def test_each_patch_has_one_observable_triangle(tmp_path, case, change):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    levels = case == "levels"
    clockwise = case == "clockwise"
    order = "cw" if clockwise and change != "winding" else "ccw"
    layout = "triangles" if case == "hull" else f"triangles, equal_spacing, {order}"
    x, y = (
        ("gl_TessLevelOuter[0]", "gl_TessLevelInner[0]")
        if levels
        else ("gl_TessCoord.x", "gl_TessCoord.y")
    )
    if change == "factor":
        x = "gl_TessLevelOuter[1]"
    if change == "swap":
        x, y = y, x
    vertex = _module(tmp_path, "position.vert", vulkan_patches.VERTEX)
    control = _module(
        tmp_path, "patch.tesc", vulkan_patches.control(hull_modes=case == "hull")
    )
    evaluation = _module(
        tmp_path,
        "probe.tese",
        f"""#version 450
layout({layout}) in;
layout(location = 0) in vec4 position[];
void main() {{
    gl_Position = position[{1 if change == "corner" else 0}] * {x}
                + position[1] * {y} + position[2] * gl_TessCoord.z;
}}
""",
    )
    reader = vulkan_patches.reader(4)
    if change == "guard":
        reader = reader.replace("float(i)", "float(i + 1)")
    geometry = _module(tmp_path, "capture.geom", reader)
    fragment = _module(tmp_path, "read.frag", vulkan_draw.CAPTURE_FRAGMENT)
    job = vulkan_draw.stage(
        tmp_path / "draw",
        runtime,
        vertex,
        fragment,
        "main",
        1,
        evaluation=(control, evaluation, geometry),
        route="triangles",
    )
    [result] = runtimes.execute(device, [job], tmp_path)
    assert result["status"] == "executed", result
    assert result["runtime"] == runtime.id and runtime.expect in result["device"]
    pixels = (job.parent / "pixels.bin").read_bytes()
    oracle = vulkan_patches.expected(levels=levels, clockwise=clockwise)
    assert (pixels == struct.pack("<64f", *oracle)) == (not change)
