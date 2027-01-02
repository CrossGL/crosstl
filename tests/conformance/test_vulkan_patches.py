"""Read pre-raster positions from the three Vulkan tessellation domains."""

import os
import struct

import pytest

from . import native, process, runtimes, vulkan_draw, vulkan_patches
from .test_vulkan_draw import _module


@pytest.mark.parametrize(
    "change",
    [
        {"route": "patches"},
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


@pytest.mark.parametrize(
    "route", ["triangles", "quads", "isolines", "control", "control-32"]
)
def test_a_missing_tessellation_feature_never_falls_back_to_a_triangle(
    tmp_path, monkeypatch, route
):
    def unavailable(command, **kwargs):
        mode = "--control-triangles" if route == "control" else "--evaluate-" + route
        if route == "control-32":
            mode = "--control-32"
        assert command[1:5] == [mode, "v.spv", "f.spv", "domain"]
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
                route=route,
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
    pixels = _capture(
        tmp_path, runtime, device, "triangles", vertex, control, evaluation, reader
    )
    oracle = vulkan_patches.expected(levels=levels, clockwise=clockwise)
    assert (pixels == struct.pack("<64f", *oracle)) == (not change)


def _capture(
    tmp_path,
    runtime,
    device,
    domain,
    vertex,
    control,
    evaluation,
    reader,
    *,
    entry="main",
):
    geometry = _module(tmp_path, "capture.geom", reader)
    fragment = _module(tmp_path, "read.frag", vulkan_draw.CAPTURE_FRAGMENT)
    job = vulkan_draw.stage(
        tmp_path / "draw",
        runtime,
        vertex,
        fragment,
        entry,
        1,
        evaluation=(control, evaluation, geometry),
        route=domain,
    )
    [result] = runtimes.execute(device, [job], tmp_path)
    assert result["status"] == "executed", result
    assert result["runtime"] == runtime.id and runtime.expect in result["device"]
    return (job.parent / "pixels.bin").read_bytes()


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize("domain", ["quads", "isolines"])
@pytest.mark.parametrize("change", ["", "corner", "coordinates", "component", "guard"])
def test_two_primitives_per_patch(tmp_path, domain, change):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    vertex = _module(tmp_path, "position.vert", vulkan_patches.VERTEX)
    control = _module(tmp_path, "patch.tesc", vulkan_patches.control(domain=domain))
    first = 1 if change == "corner" else 0
    last = 3 if domain == "quads" else 1
    x, y = ("y", "x") if change == "coordinates" else ("x", "y")
    modify = "gl_Position.w += 1.0;" if change == "component" else ""
    evaluation = _module(
        tmp_path,
        "probe.tese",
        f"""#version 450
layout({domain}, equal_spacing, ccw) in;
layout(location = 0) in vec4 position[];
void main() {{
    gl_Position = position[{first}] * gl_TessCoord.{x} + position[{last}] * gl_TessCoord.{y};
    {modify}
}}
""",
    )
    reader = vulkan_patches.reader(4, domain=domain)
    if change == "guard":
        reader = reader.replace("float(slot)", "float((slot + 1) % 4)")
    pixels = _capture(
        tmp_path, runtime, device, domain, vertex, control, evaluation, reader
    )
    oracle = vulkan_patches.expected(domain=domain)
    assert (pixels == struct.pack("<64f", *oracle)) == (not change)


def test_points_require_the_matching_triangular_patch():
    with pytest.raises(ValueError, match="point fixture"):
        vulkan_patches.reader(4, domain="isolines", points=True)
    with pytest.raises(ValueError, match="point fixture"):
        vulkan_patches.expected(levels=True, points=True)


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize(
    "change", ["", "duplicate", "component", "coordinate", "guard"]
)
def test_each_patch_has_three_distinct_points(tmp_path, change):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    vertex = _module(tmp_path, "position.vert", vulkan_patches.VERTEX)
    control = _module(tmp_path, "patch.tesc", vulkan_patches.control())
    last = 0 if change == "duplicate" else 2
    axis = "x" if change == "coordinate" else "y"
    modify = "gl_Position.w -= 1.0;" if change == "component" else ""
    evaluation = _module(
        tmp_path,
        "probe.tese",
        f"""#version 450
layout(triangles, equal_spacing, ccw, point_mode) in;
layout(location = 0) in vec4 position[];
void main() {{
    gl_Position = position[0] * gl_TessCoord.x + position[1] * gl_TessCoord.{axis}
                + position[{last}] * gl_TessCoord.z;
    {modify}
}}
""",
    )
    reader = vulkan_patches.reader(4, points=True)
    if change == "guard":
        reader = reader.replace("float(slot)", "float(slot + 1)")
    pixels = _capture(
        tmp_path, runtime, device, "triangles", vertex, control, evaluation, reader
    )
    assert (pixels == struct.pack("<64f", *vulkan_patches.expected(points=True))) == (
        not change
    )


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize(
    "change", ["", "vertices", "patch", "scale", "extra", "inner", "outer", "guard"]
)
def test_control_stores_and_patch_values_are_observable(tmp_path, change):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    vertices = change == "vertices"
    patch = change in ("patch", "extra")
    scale = "float(gl_PatchVerticesIn)" if vertices else "2.0"
    declaration = "layout(location = 1) patch out vec4 extra;" if patch else ""
    extra = "extra = supplied[0];" if patch else ""
    source = f"""#version 450
layout(vertices = 3) out;
layout(location = 0) in vec4 supplied[];
layout(location = 0) out vec4 position[];
{declaration}
void main() {{
    position[gl_InvocationID] = supplied[gl_InvocationID] * {scale};
    if (gl_InvocationID == 0) {{
        {extra}
        gl_TessLevelOuter[0] = 1.0;
        gl_TessLevelOuter[1] = 1.0;
        gl_TessLevelOuter[2] = 1.0;
        gl_TessLevelInner[0] = 1.0;
    }}
}}
"""
    if change == "scale":
        source = source.replace("* 2.0", "* 3.0")
    if change == "extra":
        source = source.replace("supplied[0]", "supplied[1]")
    if change == "inner":
        source = source.replace("Inner[0] = 1.0", "Inner[0] = 0.5")
    if change == "outer":
        source = source.replace("Outer[2] = 1.0", "Outer[2] = 0.5")
    reader = vulkan_patches.reader(4)
    if change == "guard":
        reader = reader.replace("float(i)", "float(i + 1)")
    pixels = _capture(
        tmp_path,
        runtime,
        device,
        "control",
        _module(tmp_path, "probe.vert", vulkan_patches.VERTEX),
        _module(tmp_path, "probe.tesc", source, entry="hull"),
        _module(tmp_path, "probe.tese", vulkan_patches.evaluation(patch_output=patch)),
        reader,
        entry="hull",
    )
    oracle = vulkan_patches.control_expected(patch_vertices=vertices)
    matches = pixels == struct.pack("<64f", *oracle)
    assert matches == (change in ("", "vertices", "patch"))


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize("case", ["first", "upper", "three"])
def test_full_input_patch_still_emits_three_points(tmp_path, case):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    offset = 29 if case == "upper" else 0
    scale = "3.0" if case == "three" else "float(gl_PatchVerticesIn)"
    control = f"""#version 450
layout(vertices = 3) out;
layout(location = 0) in vec4 supplied[];
layout(location = 0) out vec4 position[];
void main() {{
    position[gl_InvocationID] = supplied[gl_InvocationID + {offset}] * {scale};
    if (gl_InvocationID == 0) {{
        gl_TessLevelOuter[0] = 1.0;
        gl_TessLevelOuter[1] = 1.0;
        gl_TessLevelOuter[2] = 1.0;
        gl_TessLevelInner[0] = 1.0;
    }}
}}
"""
    pixels = _capture(
        tmp_path,
        runtime,
        device,
        "control-32",
        _module(tmp_path, "points.vert", vulkan_patches.VERTEX),
        _module(tmp_path, "probe.tesc", control),
        _module(tmp_path, "reader.tese", vulkan_patches.evaluation(patch_output=False)),
        vulkan_patches.reader(4),
    )
    expected = vulkan_patches.control_expected(patch_vertices=True, input_points=32)
    assert (pixels == struct.pack("<64f", *expected)) == (case == "first")
    # Also check the last three distinct vertices of every patch and the
    # exact frame produced by clamping the input count to the output count.
    observed = []
    for start in (1, 33, 65, 97):
        for slot in (1, 0, 2):
            i = start + slot + offset
            observed.extend(
                (3 if case == "three" else 32) * x
                for x in (i, i * i, 13 - 2 * i, 1 + i**3)
            )
        observed.extend((-11, -12, -13, -14))
    assert pixels == struct.pack("<64f", *observed)
