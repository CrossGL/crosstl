"""Observe fragment output, winding, discarded pixels and attachment order on lavapipe."""

import os
import struct

import pytest

from . import native, process, runtimes, toolchains, vulkan_draw


@pytest.mark.parametrize("colors", [0, 3, True, "1"])
def test_draw_rejects_an_invalid_attachment_count(colors):
    with pytest.raises(ValueError, match="color attachments"):
        native.execute_vulkan_draw({"colors": colors})


@pytest.mark.parametrize("colors, depth", [(2, True), (1, 1), (1, "true")])
def test_depth_readback_requires_one_color_and_a_boolean_selector(colors, depth):
    with pytest.raises(ValueError, match="Depth readback"):
        native.execute_vulkan_draw({"colors": colors, "depth": depth})


@pytest.mark.parametrize(
    "depth, length",
    [(False, None), (False, 255), (False, 257), (True, 256), (True, 319), (True, 321)],
)
def test_draw_requires_a_fresh_complete_image(tmp_path, monkeypatch, depth, length):
    pixels = tmp_path / "pixels.bin"
    pixels.write_bytes(bytes(320 if depth else 256))

    def incomplete(job, args):
        assert args[1] == ("--draw-depth" if depth else "--draw")
        assert not pixels.exists()
        if length is not None:
            pixels.write_bytes(bytes(length))

    monkeypatch.setattr(native, "_run_vulkan", incomplete)
    with pytest.raises(RuntimeError, match="incomplete Vulkan color"):
        native.execute_vulkan_draw(
            dict(
                directory=tmp_path,
                vertex="v.spv",
                binary="f.spv",
                entry="main",
                colors=1,
                depth=depth,
            )
        )


def test_vulkan_graphics_pipeline_rejection_is_a_driver_failure(tmp_path, monkeypatch):
    def reject(command, **kwargs):
        assert command[1] == "--draw-mrt"
        return process.CommandResult(
            tuple(command), "rejected", 2, "error vkCreateGraphicsPipelines failed (-1)"
        )

    monkeypatch.setattr(native, "run", reject)
    with pytest.raises(native.DriverRejected, match="vkCreateGraphicsPipelines"):
        native.execute_vulkan_draw(
            dict(
                directory=tmp_path,
                vertex="v.spv",
                binary="f.spv",
                entry="main",
                colors=2,
            )
        )


def _module(root, name, source, *, environment="vulkan1.1", entry="main"):
    path = root / name
    path.write_text(source)
    binary = root / (name + ".spv")
    flags = ["--source-entrypoint", "main", "-e", entry] if entry != "main" else []
    for tool, args in (
        ("glslangValidator", ["-V", *flags, path, "-o", binary]),
        ("spirv-val", [binary]),
    ):
        compiler = toolchains.tool(tool)
        if not compiler.available:
            pytest.skip(compiler.reason)
        result = process.run([*compiler.command, "--target-env", environment, *args])
        assert result.status == "accepted", result.log
    return binary


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="set CROSSTL_CONFORMANCE_NATIVE=1 for a Vulkan draw",
)
@pytest.mark.parametrize(
    "colors, mode", [(1, ""), (2, ""), (1, "depth"), (1, "greater"), (1, "stencil")]
)
def test_lavapipe_draw_reads_every_pixel(tmp_path, colors, mode):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    stencil = mode == "stencil"
    depth = mode in ("depth", "greater")
    greater = mode == "greater"
    vertex = _module(
        tmp_path, "tiles.vert", vulkan_draw.vertex(conservative_depth=greater)
    )
    source = """#version 450
#ifdef STENCIL
#extension GL_ARB_shader_stencil_export : require
#endif
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
#ifdef GREATER
layout(depth_greater) out float gl_FragDepth;
#endif
#ifdef EXTRA
layout(location = 1) out vec4 extra;
#endif
void main() {
    if (uv.x < 0.25 && uv.y > 0.75) discard;
    color = vec4(uv, gl_FragCoord.z, gl_FrontFacing ? 1.0 : 0.0);
#ifdef EXTRA
    extra = vec4(gl_FragCoord.xy, uv.yx);
#endif
#ifdef DEPTH
    gl_FragDepth = uv.x * 0.5 + 0.25;
#endif
#ifdef STENCIL
    if (uv.x < 0.25 && uv.y < 0.5) discard;
    gl_FragStencilRefARB = int(gl_FragCoord.x) + int(gl_FragCoord.y) * 4;
#endif
}
"""
    if colors == 2:
        source = source.replace("#version 450", "#version 450\n#define EXTRA")
    if depth:
        source = source.replace("#version 450", "#version 450\n#define DEPTH")
    if greater:
        source = source.replace("#version 450", "#version 450\n#define GREATER")
    if stencil:
        source = source.replace("#version 450", "#version 450\n#define STENCIL")
    fragment = _module(tmp_path, "colors.frag", source)
    job = vulkan_draw.stage(
        tmp_path / "draw",
        runtime,
        vertex,
        fragment,
        "main",
        colors,
        depth=depth,
        route="stencil-export" if stencil else "",
    )
    [result] = runtimes.execute(device, [job], tmp_path)
    assert result["status"] == "executed", result
    assert result["runtime"] == runtime.id and runtime.expect in result["device"]
    pixels = (job.parent / "pixels.bin").read_bytes()
    expected = bytearray()
    for attachment in range(colors):
        for y in range(4):
            for x in range(4):
                u, v = (x + 0.5) / 4, (y + 0.5) / 4
                if (x, y) == (0, 3) or (stencil and (y in (0, 3) or (x, y) == (0, 1))):
                    rgba = [-11 - attachment * 10 - channel for channel in range(4)]
                elif attachment:
                    rgba = (x + 0.5, y + 0.5, v, u)
                else:
                    rgba = (u, v, 0.25 if greater else 0.375, float(x < 2))
                expected.extend(struct.pack("<4f", *rgba))
    if depth:
        # Discard keeps the depth clear at (0, 3), even though the other
        # pixels replace the original rasterized depth.
        depths = [0.3125, 0.4375, 0.5625, 0.6875] * 4
        depths[12] = 1.0
        expected.extend(struct.pack("<16f", *depths))
    if stencil:
        # The scissor protects the border. Discard must also leave both
        # attachments untouched at (0,1), next to three covered neighbors.
        expected.extend([0xA5] * 5 + [5, 6, 7, 8, 9, 10, 11] + [0xA5] * 4)
    assert pixels == expected


@pytest.mark.parametrize(
    "memory_model, geometry, expected",
    [
        (True, False, ["--vulkan-memory-model"]),
        (False, True, ["--geometry-shader"]),
        (True, True, ["--vulkan-memory-model", "--geometry-shader"]),
    ],
)
def test_vulkan_draw_forwards_feature_requirements_to_the_device(
    tmp_path, monkeypatch, memory_model, geometry, expected
):
    feature = "geometry shader support" if geometry else "Vulkan memory model"

    def unsupported(command, **kwargs):
        assert list(command[6:]) == expected
        return process.CommandResult(
            tuple(command),
            "rejected",
            3,
            f"unavailable the device has no {feature}",
        )

    monkeypatch.setattr(native, "run", unsupported)
    with pytest.raises(native.RuntimeUnavailable, match=f"no {feature}"):
        native.execute_vulkan_draw(
            dict(
                directory=tmp_path,
                vertex="v.spv",
                binary="f.spv",
                entry="main",
                colors=1,
                vulkan_memory_model=memory_model,
                geometry_shader=geometry,
            )
        )


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize("mode", ["flat", "noperspective"])
def test_interpolation_changes_every_pixel_compared_with_smooth(tmp_path, mode):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    vertex = _module(
        tmp_path, "tiles.vert", vulkan_draw.vertex(variable_w=mode == "noperspective")
    )
    jobs = []
    for qualifier in (mode, "smooth"):
        fragment = _module(
            tmp_path,
            qualifier + ".frag",
            f"""#version 450
layout(location = 0) {qualifier} in vec2 uv;
layout(location = 0) out vec4 color;
void main() {{ color = vec4(uv, 0.0, 1.0); }}
""",
        )
        jobs.append(
            vulkan_draw.stage(
                tmp_path / qualifier, runtime, vertex, fragment, "main", 1
            )
        )
    records = runtimes.execute(device, jobs, tmp_path)
    assert all(record["status"] == "executed" for record in records)
    actual, smooth = (
        list(struct.iter_unpack("<4f", (job.parent / "pixels.bin").read_bytes()))
        for job in jobs
    )
    assert len(actual) == len(smooth) == 16
    assert all(a != b for a, b in zip(actual, smooth))
    if mode == "flat":
        # Four provoking vertices, with no sample exactly on an edge.
        uv = [(0, 0), (0, 1), (0.5, 0), (1, 0)]
        assert actual == [
            (*uv[i], 0, 1) for i in (0, 0, 2, 2, 0, 1, 2, 3, 0, 1, 2, 3, 1, 1, 3, 3)
        ]
    else:
        assert actual == [
            ((x + 0.5) / 4, (y + 0.5) / 4, 0, 1) for y in range(4) for x in range(4)
        ]


@pytest.mark.parametrize(
    "colors, depth, point", [(2, False, True), (1, True, True), (1, False, 1)]
)
def test_point_draw_requires_one_color_and_no_depth(colors, depth, point):
    with pytest.raises(ValueError, match="point draw"):
        native.execute_vulkan_draw({"colors": colors, "depth": depth, "point": point})


def test_missing_helper_query_feature_does_not_fall_back_to_a_plain_draw(
    tmp_path, monkeypatch
):
    def unsupported(command, **kwargs):
        assert command[1] == "--draw-helper"
        return process.CommandResult(
            tuple(command),
            "rejected",
            3,
            "unavailable the device cannot query fragment helper invocations through Vulkan 1.3",
        )

    monkeypatch.setattr(native, "run", unsupported)
    with pytest.raises(native.RuntimeUnavailable, match="helper invocations"):
        native.execute_vulkan_draw(
            dict(
                directory=tmp_path,
                vertex="v.spv",
                binary="f.spv",
                entry="main",
                colors=1,
                route="helper-invocation",
            )
        )


def test_unsupported_point_size_cannot_fall_back_to_a_triangle(tmp_path, monkeypatch):
    def unsupported(command, **kwargs):
        assert command[1] == "--draw-point"
        return process.CommandResult(
            tuple(command),
            "rejected",
            3,
            "unavailable the device cannot rasterize a four-pixel point",
        )

    monkeypatch.setattr(native, "run", unsupported)
    with pytest.raises(native.RuntimeUnavailable, match="four-pixel point"):
        native.execute_vulkan_draw(
            dict(
                directory=tmp_path,
                vertex="v.spv",
                binary="f.spv",
                entry="main",
                colors=1,
                point=True,
            )
        )


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_lavapipe_draw_reads_point_coordinates(tmp_path):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    vertex = _module(tmp_path, "point.vert", vulkan_draw.point_vertex(location=5))
    fragment = _module(
        tmp_path,
        "point.frag",
        """#version 450
layout(location = 5) in vec2 uv;
layout(location = 0) out vec4 color;
void main() { color = vec4(gl_PointCoord, uv); }
""",
    )
    job = vulkan_draw.stage(
        tmp_path / "draw", runtime, vertex, fragment, "main", 1, point=True
    )
    [record] = runtimes.execute(device, [job], tmp_path)
    assert record["status"] == "executed", record
    assert record["runtime"] == runtime.id and runtime.expect in record["device"]
    data = (job.parent / "pixels.bin").read_bytes()
    assert list(struct.iter_unpack("<4f", data)) == [
        (u, v, 0.625, 0.25)
        for v in (0.125, 0.375, 0.625, 0.875)
        for u in (0.125, 0.375, 0.625, 0.875)
    ]


@pytest.mark.parametrize(
    "colors, depth, point, reader",
    [
        (2, False, False, "r"),
        (1, True, False, "r"),
        (1, False, True, "r"),
        (1, False, False, ""),
        (1, False, False, True),
    ],
)
def test_multisample_draw_requires_one_color_and_a_reader(colors, depth, point, reader):
    with pytest.raises(ValueError, match="multisample draw"):
        native.execute_vulkan_draw(
            dict(colors=colors, depth=depth, point=point, sample_reader=reader)
        )


@pytest.mark.parametrize("standard, reader", [(True, None), (1, "r.spv")])
def test_standard_sample_locations_need_a_multisample_reader(standard, reader):
    with pytest.raises(ValueError, match="Standard sample"):
        native.execute_vulkan_draw(
            dict(colors=1, standard_samples=standard, sample_reader=reader)
        )


@pytest.mark.parametrize(
    "standard, mode, requirement",
    [
        (False, "--draw-samples", "individual color samples"),
        (True, "--draw-standard-samples", "standard sample locations"),
    ],
)
def test_missing_sample_support_cannot_fall_back_to_a_resolve(
    tmp_path, monkeypatch, standard, mode, requirement
):
    def unsupported(command, **kwargs):
        assert command[1] == mode
        assert list(command[6:]) == ["r.spv", "--vulkan-memory-model"]
        return process.CommandResult(
            tuple(command),
            "rejected",
            3,
            f"unavailable the device lacks {requirement}",
        )

    monkeypatch.setattr(native, "run", unsupported)
    with pytest.raises(native.RuntimeUnavailable, match=requirement):
        native.execute_vulkan_draw(
            dict(
                directory=tmp_path,
                vertex="v.spv",
                binary="f.spv",
                entry="main",
                colors=1,
                sample_reader="r.spv",
                standard_samples=standard,
                vulkan_memory_model=True,
            )
        )


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize("mask", [15, 10])
def test_lavapipe_draw_keeps_each_sample(tmp_path, mask):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    vertex = _module(tmp_path, "samples.vert", vulkan_draw.vertex(multisample=True))
    reader = _module(tmp_path, "reader.frag", vulkan_draw.SAMPLE_READER)
    fragment = _module(
        tmp_path,
        "samples.frag",
        f"""#version 450
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
void main() {{
    color = vec4(uv, float(gl_SampleID), float(gl_SampleMaskIn[0]));
    gl_SampleMask[0] = {mask};
}}
""",
    )
    job = vulkan_draw.stage(
        tmp_path / "draw", runtime, vertex, fragment, "main", 1, sample_reader=reader
    )
    [record] = runtimes.execute(device, [job], tmp_path)
    assert record["status"] == "executed", record
    assert record["runtime"] == runtime.id and runtime.expect in record["device"]
    data = (job.parent / "pixels.bin").read_bytes()
    expected = []
    for index in range(4):
        bit = 1 << index
        for _ in range(4):
            for x in range(4):
                uv = (0.625, 0.25) if x < 2 else (0.125, 0.875)
                expected.append(
                    (*uv, index, bit) if mask & bit else (-51, -52, -53, -54)
                )
    assert list(struct.iter_unpack("<4f", data)) == expected


@pytest.mark.parametrize(
    "changes",
    [
        {"colors": 2},
        {"point": True},
        {"depth": True},
        {"sample_reader": "reader.spv"},
        {"route": "viewport"},
        {"route": False},
    ],
)
@pytest.mark.parametrize(
    "route",
    ["layer", "viewport-index", "view-index", "stencil-export", "helper-invocation"],
)
def test_unsupported_routing_combinations_never_reach_the_device(changes, route):
    with pytest.raises(ValueError, match="layer or viewport"):
        native.execute_vulkan_draw(dict(colors=1, route=route) | changes)


@pytest.mark.parametrize(
    "route, mode",
    [
        ("layer", "--draw-layers"),
        ("viewport-index", "--draw-viewports"),
        ("view-index", "--draw-views"),
        ("stencil-export", "--draw-stencil"),
    ],
)
def test_missing_vertex_routing_support_cannot_fall_back_to_zero(
    tmp_path, monkeypatch, route, mode
):
    def unsupported(command, **kwargs):
        assert command[1] == mode
        return process.CommandResult(
            tuple(command),
            "rejected",
            3,
            "unavailable the device cannot route vertices",
        )

    monkeypatch.setattr(native, "run", unsupported)
    with pytest.raises(native.RuntimeUnavailable, match="cannot route vertices"):
        native.execute_vulkan_draw(
            dict(
                directory=tmp_path,
                vertex="v.spv",
                binary="f.spv",
                entry="main",
                colors=1,
                route=route,
            )
        )


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize(
    "route, builtin, layers",
    [
        ("layer", "gl_Layer", 2),
        ("viewport-index", "gl_ViewportIndex", 1),
        ("view-index", "gl_ViewID_OVR", 3),
    ],
)
def test_lavapipe_draw_routes_both_halves(tmp_path, route, builtin, layers):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    multiview = route == "view-index"
    extension = "#extension GL_OVR_multiview2 : require" if multiview else ""
    vertex = _module(
        tmp_path,
        "route.vert",
        vulkan_draw.vertex(location=5, route="" if multiview else route),
    )
    fragment = _module(
        tmp_path,
        "route.frag",
        f"""#version 450
{extension}
layout(location = 5) in vec2 uv;
layout(location = 0) out vec4 color;
void main() {{
    color = vec4(uv, float({builtin}), gl_FragCoord.x);
}}
""",
    )
    job = vulkan_draw.stage(
        tmp_path / "draw",
        runtime,
        vertex,
        fragment,
        "main",
        1,
        route=route,
        geometry_shader=route == "layer",
    )
    [record] = runtimes.execute(device, [job], tmp_path)
    assert record["status"] == "executed", record
    assert record["runtime"] == runtime.id and runtime.expect in record["device"]
    data = (job.parent / "pixels.bin").read_bytes()
    expected = []
    for plane in range(layers):
        for y in range(4):
            for x in range(4):
                side = plane if multiview else x // 2
                if (multiview and y == 3) or (layers == 2 and plane != side):
                    expected.append((-11, -12, -13, -14))
                else:
                    expected.append(((x + 0.5) / 4, (y + 0.5) / 4, side, x + 0.5))
    assert list(struct.iter_unpack("<4f", data)) == expected


@pytest.mark.parametrize(
    "other",
    [
        dict(route="layer"),
        dict(variable_w=True),
        dict(multisample=True),
        dict(conservative_depth=True),
    ],
)
def test_centroid_geometry_cannot_replace_other_vertex_fixtures(other):
    with pytest.raises(ValueError, match="centroid"):
        vulkan_draw.vertex(centroid=True, **other)


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_centroid_positions_on_lavapipe_differ_from_all_eight_pixel_centers(tmp_path):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    vertex = _module(tmp_path, "edges.vert", vulkan_draw.vertex(centroid=True))
    reader = _module(tmp_path, "reader.frag", vulkan_draw.SAMPLE_READER)
    fragment = _module(
        tmp_path,
        "edges.frag",
        """#version 450
layout(location = 0) centroid in vec2 uv;
layout(location = 0) out vec4 color;
void main() {
    vec2 center = (floor(gl_FragCoord.xy) + 0.5) * 0.25;
    color = vec4(uv, center);
}
""",
    )
    job = vulkan_draw.stage(
        tmp_path / "draw",
        runtime,
        vertex,
        fragment,
        "main",
        1,
        sample_reader=reader,
        standard_samples=True,
    )
    [record] = runtimes.execute(device, [job], tmp_path)
    assert record["status"] == "executed", record
    assert record["runtime"] == runtime.id and runtime.expect in record["device"]
    data = (job.parent / "pixels.bin").read_bytes()
    expected = [(-51, -52, -53, -54)] * 64
    for y in range(4):
        expected[19 + 4 * y] = (0.96875, (y + 0.375) / 4, 0.875, (y + 0.5) / 4)
        expected[32 + 4 * y] = (0.03125, (y + 0.625) / 4, 0.125, (y + 0.5) / 4)
    assert list(struct.iter_unpack("<4f", data)) == expected


@pytest.mark.parametrize(
    "changes",
    [
        {"route": ""},
        {"route": "layer"},
        {"capture": ""},
        {"capture": None},
        {"capture": True},
        {"geometry_shader": True},
        {"sample_reader": "extract.spv"},
        {"point": True},
        {"depth": True},
        {"colors": 2},
        {"draw_parameters": 1},
        {"route": "base-vertex"},
        {"route": "base-instance"},
        {"route": "draw-index"},
        {"route": ["vertex"]},
        {"route": "clip-distance", "draw_parameters": True},
        {"route": "point-size", "depth": True},
        {"route": "cull-distance", "capture": None},
        {"capture": None, "draw_parameters": True},
    ],
)
def test_capture_rejects_other_draw_modes(changes):
    job = dict(colors=1, route="vertex", capture="reader.spv")
    with pytest.raises(ValueError, match="vertex|Vertex"):
        native.execute_vulkan_draw(job | changes)


@pytest.mark.parametrize(
    "route, mode",
    [
        ("vertex", "--capture-vertices"),
        ("instance", "--capture-instances"),
        ("base-vertex", "--capture-base-vertex"),
        ("base-instance", "--capture-base-instance"),
        ("draw-index", "--capture-draw-index"),
    ],
)
def test_vertex_capture_requires_the_requested_features(
    tmp_path, monkeypatch, route, mode
):
    required = (
        "four indirect draws" if route == "draw-index" else "shader draw parameters"
    )

    def unsupported(command, **kwargs):
        assert command[1:5] == [mode, "v.spv", "f.spv", "custom_vertex"]
        assert command[6:] == ["g.spv", "--vulkan-memory-model", "--draw-parameters"]
        return process.CommandResult(
            tuple(command),
            "rejected",
            3,
            f"unavailable the device lacks {required}",
        )

    monkeypatch.setattr(native, "run", unsupported)
    with pytest.raises(native.RuntimeUnavailable, match=required):
        native.execute_vulkan_draw(
            dict(
                directory=tmp_path,
                vertex="v.spv",
                binary="f.spv",
                entry="custom_vertex",
                colors=1,
                route=route,
                capture="g.spv",
                vulkan_memory_model=True,
                draw_parameters=True,
            )
        )


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize(
    "route",
    [
        "vertex",
        "instance",
        "base-vertex",
        "base-instance",
        "draw-index",
        "point-size",
        "clip-distance",
        "cull-distance",
    ],
)
def test_lavapipe_captures_vertex_positions(tmp_path, route):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    # Read all the corresponding inputs. Only the requested one may vary.
    parameters = route in ("base-vertex", "base-instance", "draw-index")
    extra = {
        "point-size": "gl_PointSize = position.z + 1.0;",
        "clip-distance": "gl_ClipDistance[0] = position.x;",
        "cull-distance": "gl_CullDistance[0] = position.x;",
    }.get(route, "")
    indices = (
        "float(gl_BaseVertex), float(gl_BaseInstance), float(gl_DrawID), 0.0"
        if parameters
        else "float(gl_VertexIndex), float(gl_InstanceIndex), 0.0, 0.0"
    )
    vertex = _module(
        tmp_path,
        "position.vert",
        f"""#version 460
layout(location = 0) in vec4 position;
void main() {{
    gl_Position = position * 2.0 + vec4({"0.0" if extra else indices});
    {extra}
}}
""",
    )
    geometry = _module(
        tmp_path,
        "read.geom",
        vulkan_draw.capture_geometry(block_members=4, extra=route if extra else ""),
    )
    fragment = _module(
        tmp_path,
        "read.frag",
        vulkan_draw.CAPTURE_EXTRA_FRAGMENT if extra else vulkan_draw.CAPTURE_FRAGMENT,
    )
    job = vulkan_draw.stage(
        tmp_path / "draw",
        runtime,
        vertex,
        fragment,
        "main",
        1,
        route=route,
        capture=geometry,
        draw_parameters=parameters,
    )
    [record] = runtimes.execute(device, [job], tmp_path)
    assert record["status"] == "executed", record
    assert record["runtime"] == runtime.id and runtime.expect in record["device"]
    data = (job.parent / "pixels.bin").read_bytes()
    expected = [(-11, -12, -13, -14)] * 16
    if extra:
        values = (
            [1.5, 1.75, 1.25, 2]
            if route == "point-size"
            else [-0.75, 0.125, 0.5, -0.25]
        )
        expected[8:12] = [(v, -3, -5, -7) for v in values]
    expected[4:8] = {
        "position": [
            (-1.5, 0.5, 1, 2),
            (0.25, -0.75, 1.5, 3),
            (1, 1.75, 0.5, 4),
            (-0.5, -1.25, 2, 1.5),
        ],
        "vertex": [
            (-1.5, 0.5, 1, 2),
            (1.25, -0.75, 1.5, 3),
            (3, 1.75, 0.5, 4),
            (2.5, -1.25, 2, 1.5),
        ],
        "instance": [
            (-1.5, 0.5, 1, 2),
            (0.25, 0.25, 1.5, 3),
            (1, 3.75, 0.5, 4),
            (-0.5, 1.75, 2, 1.5),
        ],
        "base-vertex": [
            (-1.5, 0.5, 1, 2),
            (1.25, -0.75, 1.5, 3),
            (2, 1.75, 0.5, 4),
            (2.5, -1.25, 2, 1.5),
        ],
        "base-instance": [
            (-1.5, 0.5, 1, 2),
            (0.25, 0.25, 1.5, 3),
            (1, 2.75, 0.5, 4),
            (-0.5, 1.75, 2, 1.5),
        ],
        "draw-index": [
            (-0.5, -1.25, 2, 1.5),
            (1, 1.75, 1.5, 4),
            (0.25, -0.75, 3.5, 3),
            (-1.5, 0.5, 4, 2),
        ],
    }["position" if extra else route]
    assert list(struct.iter_unpack("<4f", data)) == expected
