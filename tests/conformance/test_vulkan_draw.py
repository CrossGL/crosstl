"""Observe fragment output, winding, discarded pixels and attachment order on lavapipe."""

import os
import struct

import pytest

from . import native, process, runtimes, toolchains, vulkan_draw


@pytest.mark.parametrize("colors", [0, 3, True, "1"])
def test_draw_rejects_an_invalid_attachment_count(colors):
    with pytest.raises(ValueError, match="color attachments"):
        native.execute_vulkan_draw({"colors": colors})


@pytest.mark.parametrize("length", [None, 255, 257])
def test_draw_requires_a_fresh_complete_image(tmp_path, monkeypatch, length):
    pixels = tmp_path / "pixels.bin"
    pixels.write_bytes(bytes(256))

    def incomplete(job, args):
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


def _module(root, name, source):
    path = root / name
    path.write_text(source)
    binary = root / (name + ".spv")
    for tool, args in (
        ("glslangValidator", ["-V", path, "-o", binary]),
        ("spirv-val", [binary]),
    ):
        compiler = toolchains.tool(tool)
        if not compiler.available:
            pytest.skip(compiler.reason)
        result = process.run([*compiler.command, "--target-env", "vulkan1.1", *args])
        assert result.status == "accepted", result.log
    return binary


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="set CROSSTL_CONFORMANCE_NATIVE=1 for a Vulkan draw",
)
@pytest.mark.parametrize("colors", [1, 2])
def test_lavapipe_draw_reads_every_pixel(tmp_path, colors):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    vertex = _module(tmp_path, "tiles.vert", vulkan_draw.vertex())
    source = """#version 450
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
#ifdef EXTRA
layout(location = 1) out vec4 extra;
#endif
void main() {
    if (uv.x < 0.25 && uv.y > 0.75) discard;
    color = vec4(uv, gl_FragCoord.z, gl_FrontFacing ? 1.0 : 0.0);
#ifdef EXTRA
    extra = vec4(gl_FragCoord.xy, uv.yx);
#endif
}
"""
    if colors == 2:
        source = source.replace("#version 450", "#version 450\n#define EXTRA")
    fragment = _module(tmp_path, "colors.frag", source)
    job = vulkan_draw.stage(
        tmp_path / "draw", runtime, vertex, fragment, "main", colors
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
                if (x, y) == (0, 3):
                    rgba = [-11 - attachment * 10 - channel for channel in range(4)]
                elif attachment:
                    rgba = (x + 0.5, y + 0.5, v, u)
                else:
                    rgba = (u, v, 0.375, float(x < 2))
                expected.extend(struct.pack("<4f", *rgba))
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
