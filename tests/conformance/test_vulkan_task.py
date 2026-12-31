"""Observe each emitted task payload with an independent mesh reader."""

import os
import struct

import pytest

from . import native, process, runtimes, vulkan_draw, vulkan_mesh, vulkan_task
from .test_vulkan_draw import _module


@pytest.mark.parametrize(
    "route",
    ["task", "task-workgroup-id", "task-payload-array", "task-local-invocation-index"],
)
def test_task_needs_a_mesh_reader_and_a_producer(route):
    for change in ({"mesh": None}, {"task": ""}, {"geometry_shader": True}):
        with pytest.raises(ValueError, match="task fixture"):
            native.execute_vulkan_draw(
                dict(route=route, colors=1, task="task", mesh="mesh") | change
            )


def test_task_capability_failure_never_becomes_a_mesh_result(tmp_path, monkeypatch):
    def unavailable(command, **kwargs):
        assert command[1:5] == ["--draw-task-groups", "m", "f", "issue"]
        assert command[6:] == ["t", "--vulkan-memory-model"]
        return process.CommandResult(
            tuple(command), "rejected", 3, "unavailable no task shader"
        )

    monkeypatch.setattr(native, "run", unavailable)
    with pytest.raises(native.RuntimeUnavailable, match="task shader"):
        native.execute_vulkan_draw(
            dict(
                directory=tmp_path,
                colors=1,
                binary="f",
                entry="issue",
                mesh="m",
                route="task-workgroup-id",
                task="t",
                vulkan_memory_model=True,
            )
        )


def test_incomplete_task_frame_is_not_a_readback(tmp_path, monkeypatch):
    def partial(job, command):
        assert command[1] == "--draw-task"
        (tmp_path / "pixels.bin").write_bytes(bytes(252))

    monkeypatch.setattr(native, "_run_vulkan", partial)
    with pytest.raises(RuntimeError, match="incomplete Vulkan color"):
        native.execute_vulkan_draw(
            dict(
                directory=tmp_path,
                colors=1,
                mesh="m",
                task="t",
                route="task",
                binary="f",
                entry="issue",
            )
        )


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize(
    "route,expression,groups,match",
    [
        ("task", "1u", 1, True),
        ("task", "0u", 1, False),
        ("task", "2u", 1, False),
        ("task", "1u", 0, False),
        ("task-workgroup-id", "gl_WorkGroupID.x", 1, True),
        ("task-workgroup-id", "gl_WorkGroupID.y", 1, False),
        ("task-workgroup-id", "1u", 1, False),
        ("task-workgroup-id", "gl_WorkGroupID.x", 0, False),
    ],
)
def test_task_payload_controls_a_whole_row(tmp_path, route, expression, groups, match):
    task = vulkan_mesh.TASK.replace("gl_WorkGroupID.x", expression).replace(
        "EmitMeshTasksEXT(1,", f"EmitMeshTasksEXT({groups},"
    )
    pixels = _render(tmp_path, route, task)
    for i, pixel in enumerate(struct.iter_unpack("<4f", pixels)):
        y, x = divmod(i, 4)
        if expression == "gl_WorkGroupID.x":
            values = {0, 1} if x >= 2 else {0}
        else:
            value = {"0u": 0, "1u": 1, "2u": 2, "gl_WorkGroupID.y": 0}[expression]
            values = {value}
        lit = groups and y in values
        assert pixel == ((y, 7, x + 0.5, y + 0.5) if lit else (-11, -12, -13, -14))
    assert (pixels == struct.pack("<64f", *vulkan_task.expected(route))) == match


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize("first, second", [(1, 2), (0, 2), (1, 0), (2, 1)])
def test_task_array_observes_both_elements_and_guards(tmp_path, first, second):
    source = f"""#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 1) in;
struct Payload {{ uint values[2]; }};
taskPayloadSharedEXT Payload sent;
void main() {{
    sent.values[0] = {first}u;
    sent.values[1] = {second}u;
    EmitMeshTasksEXT(1u, 1u, 1u);
}}
"""
    name = "task-payload-array"
    pixels = _render(tmp_path, name, source)
    for i, pixel in enumerate(struct.iter_unpack("<4f", pixels)):
        y, x = divmod(i, 4)
        expected = (
            (first, second, x + 0.5, y + 0.5) if y == first else (-11, -12, -13, -14)
        )
        assert pixel == expected
    assert (pixels == struct.pack("<64f", *vulkan_task.expected(name))) == (
        (first, second) == (1, 2)
    )


def _render(tmp_path, route, task):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    reader = (
        vulkan_task.ARRAY_MESH
        if route in ("task-payload-array", "task-local-invocation-index")
        else vulkan_task.MESH
    )
    mesh = _module(tmp_path, "reader.mesh", reader, environment="vulkan1.2")
    fragment = _module(
        tmp_path, "read.frag", vulkan_task.FRAGMENT, environment="vulkan1.2"
    )
    probe = _module(
        tmp_path, "probe.task", task, environment="vulkan1.2", entry="issue"
    )
    job = vulkan_draw.stage(
        tmp_path / "draw",
        runtime,
        None,
        fragment,
        "issue",
        1,
        route=route,
        mesh=mesh,
        task=probe,
    )
    [result] = runtimes.execute(device, [job], tmp_path)
    assert result["status"] == "executed", result
    assert result["runtime"] == runtime.id and runtime.expect in result["device"]
    return (job.parent / "pixels.bin").read_bytes()
