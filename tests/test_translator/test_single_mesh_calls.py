"""Mesh and task shaders that set their output counts, or launch mesh groups, on several paths.

GLSL and SPIR-V take a call on each path. DXC's validator accepts one ``SetMeshOutputCounts`` that every write of the
outputs follows, and one ``DispatchMesh`` that every invocation reaches.
"""

import shutil
import subprocess

import pytest

import crosstl

MESH = """#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 4) in;
layout(triangles, max_vertices = 4, max_primitives = 2) out;
layout(binding = 0) uniform Settings { uint count; uint mode; };
layout(location = 0) out vec3 color[];
void main() {
    BODY
    if (gl_LocalInvocationIndex < 3u) {
        gl_MeshVerticesEXT[gl_LocalInvocationIndex].gl_Position = vec4(1.0);
    }
    gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2);
}
"""
TASK = """#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = SIZE) in;
layout(binding = 0) uniform Settings { uint count; uint mode; };
struct Payload { vec4 at[4]; };
taskPayloadSharedEXT Payload payload;
shared uint total;
void main() {
    BODY
}
"""


def _translate(tmp_path, source, target, stage):
    path = tmp_path / f"shader.{stage}"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if target == "directx" and shutil.which("dxc"):
        profile, entry = {"mesh": ("ms_6_6", "MSMain"), "task": ("as_6_6", "ASMain")}[
            stage
        ]
        output = tmp_path / "out.hlsl"
        command = ["dxc", "-T", profile, "-E", entry, str(output)]
        command += ["-Fo", str(tmp_path / "out.dxil")]
    elif target == "slang" and shutil.which("slangc"):
        output = tmp_path / "out.slang"
        command = ["slangc", str(output), "-target", "spirv"]
        command += ["-o", str(tmp_path / "out.spv")]
    else:
        return " ".join(code.split())
    output.write_text(code, encoding="utf-8")
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr + code
    return " ".join(code.split())


@pytest.mark.parametrize("target", ["directx", "slang"])
@pytest.mark.parametrize(
    "body, counts",
    [
        pytest.param(
            """if (mode == 0u) { SetMeshOutputsEXT(0, 0); return; }
    uint used = min(count, 3u);
    SetMeshOutputsEXT(used, used / 3u);""",
            "uint vertex_count = (sets_counts ? 0 : used); uint primitive_count = (sets_counts ? 0 : (used / 3u)); "
            "GroupMemoryBarrier(); SetMeshOutputCounts(vertex_count, primitive_count);",
            id="early-exit",
        ),
        pytest.param(
            """if (mode == 0u) { SetMeshOutputsEXT(3, 1); color[0] = vec3(1.0); }
    else { SetMeshOutputsEXT(4, 1); color[0] = vec3(0.5); }""",
            "uint vertex_count = (sets_counts ? 3 : 4); uint primitive_count = 1;",
            id="two-branches",
        ),
        pytest.param(
            """SetMeshOutputsEXT(3, 1);
    SetMeshOutputsEXT(3, 1);""",
            "SetMeshOutputCounts(3, 1);",
            id="same-counts-again",
        ),
        pytest.param(
            """if (count == 0u) { SetMeshOutputsEXT(0, 0); return; }
    else if (count == 1u) { SetMeshOutputsEXT(0, 0); return; }
    uint sum = 0u;
    for (uint k = 0u; k < count; ++k) sum += k & 1u;
    if (mode == 2u) { SetMeshOutputsEXT(3, 1); color[0] = vec3(1.0); }
    else { SetMeshOutputsEXT(min(sum, 3u), 1); color[0] = vec3(0.5); }""",
            "SetMeshOutputCounts(",
            id="chain",
        ),
    ],
)
def test_one_call_sets_the_counts_of_every_path(tmp_path, target, body, counts):
    code = _translate(tmp_path, MESH.replace("BODY", body), target, "mesh")
    assert code.count("SetMeshOutputCounts(") == 1
    if target == "directx":
        assert counts in code


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(
            "for (uint k = 0u; k < 2u; ++k) { SetMeshOutputsEXT(3, 1); }", id="loop"
        ),
        pytest.param(
            "SetMeshOutputsEXT(3, 1);\n    SetMeshOutputsEXT(4, 1);", id="other-counts"
        ),
        pytest.param(
            "if (mode == 0u) { SetMeshOutputsEXT(3, 1); }\n    SetMeshOutputsEXT(4, 1);",
            id="second-call-behind-a-branch",
        ),
    ],
)
def test_counts_without_one_place_are_refused(tmp_path, body):
    with pytest.raises(ValueError, match="SetMeshOutputCounts"):
        _translate(tmp_path, MESH.replace("BODY", body), "directx", "mesh")


def _task(body, size=4):
    return TASK.replace("BODY", body).replace("SIZE", str(size))


@pytest.mark.parametrize("target", ["directx", "slang"])
@pytest.mark.parametrize(
    "body, clears",
    [
        pytest.param(
            """if (mode == 0u) { EmitMeshTasksEXT(0, 0, 0); return; }
    payload.at[gl_LocalInvocationIndex] = vec4(count);
    EmitMeshTasksEXT(count, 1, 1);""",
            False,
            id="early-exit",
        ),
        pytest.param(
            """if (mode == 0u) { payload.at[0] = vec4(1.0); EmitMeshTasksEXT(1, 2, 3); }
    else { uint used = count * 2u; payload.at[0] = vec4(used); EmitMeshTasksEXT(used, 1, 1); }""",
            False,
            id="two-branches",
        ),
        pytest.param(
            """payload.at[gl_LocalInvocationIndex] = vec4(count);
    if (gl_LocalInvocationIndex == 0u) { EmitMeshTasksEXT(count, 1, 1); }""",
            True,
            id="first-invocation",
        ),
        pytest.param(
            """if (gl_LocalInvocationIndex == 0u) total = 0u;
    barrier();
    if (gl_LocalInvocationIndex < count) { payload.at[atomicAdd(total, 1u)] = vec4(1.0); }
    barrier();
    if (total == 0u) return;
    EmitMeshTasksEXT(total, 1, 1);""",
            True,
            id="none-on-one-path",
        ),
    ],
)
def test_one_call_launches_the_mesh_groups_of_every_path(
    tmp_path, target, body, clears
):
    code = _translate(tmp_path, _task(body), target, "task")
    assert "groupshared uint3 mesh_groups;" in code
    launch = "DispatchMesh(mesh_groups.x, mesh_groups.y, mesh_groups.z, payload);"
    assert code.count("DispatchMesh(") == 1
    assert f"GroupMemoryBarrierWithGroupSync(); {launch}" in code
    # A path that launches nothing needs the counts to be zero first.
    clear = "mesh_groups = uint3(0u, 0u, 0u); } GroupMemoryBarrierWithGroupSync();"
    assert (clear in code) is clears


def test_a_workgroup_of_one_invocation_needs_no_shared_memory(tmp_path):
    body = "if (count == 0u) return;\n    EmitMeshTasksEXT(count, 1, 1);"
    code = _translate(tmp_path, _task(body, size=1), "directx", "task")
    assert "uint3 mesh_groups = uint3(0u, 0u, 0u);" in code
    assert "GroupMemoryBarrier" not in code


def test_a_launch_without_a_payload(tmp_path):
    source = _task("if (count == 0u) return;\n    EmitMeshTasksEXT(count, 1, 1);")
    source = source.replace("taskPayloadSharedEXT Payload payload;", "")
    code = _translate(tmp_path, source, "directx", "task")
    assert "DispatchMesh(mesh_groups.x, mesh_groups.y, mesh_groups.z, " in code


def test_every_thread_reaches_the_barrier_of_metal(tmp_path):
    body = "if (gl_LocalInvocationIndex == 0u) { EmitMeshTasksEXT(count, 1, 1); }"
    code = _translate(tmp_path, _task(body), "metal", "task")
    assert (
        "threadgroup_barrier(mem_flags::mem_threadgroup); _crossglMeshPayload = payload; "
        "_crossglMeshGrid.set_threadgroups_per_grid(uint3(mesh_groups.x, mesh_groups.y, mesh_groups.z)); }"
        in code
    )
    # Every path that launches reaches a barrier of its own here.
    body = "if (mode == 0u) { EmitMeshTasksEXT(0, 0, 0); return; }\n    EmitMeshTasksEXT(count, 1, 1);"
    assert "mesh_groups" not in _translate(tmp_path, _task(body), "metal", "task")


def test_a_launch_that_every_invocation_reaches_stays(tmp_path):
    body = "payload.at[0] = vec4(1.0);\n    EmitMeshTasksEXT(count, 1, 1);"
    code = _translate(tmp_path, _task(body), "directx", "task")
    assert "DispatchMesh(count, 1, 1, payload);" in code
    assert "mesh_groups" not in code


def test_a_launch_behind_a_return_in_a_loop_is_refused(tmp_path):
    body = """for (uint k = 0u; k < count; ++k) {
        if (k == mode) { EmitMeshTasksEXT(k, 1, 1); return; }
    }
    EmitMeshTasksEXT(1, 1, 1);"""
    with pytest.raises(ValueError, match="DispatchMesh"):
        _translate(tmp_path, _task(body), "directx", "task")


def test_a_task_shader_reads_the_workgroup_count_from_the_host(tmp_path):
    body = "EmitMeshTasksEXT(gl_NumWorkGroups.x, gl_NumWorkGroups.y, 1);"
    code = _translate(tmp_path, _task(body), "directx", "task")
    assert "cbuffer CrossGLDispatchInfo : register(b1) {" in code
    launch = "DispatchMesh(crossglNumWorkGroups.x, crossglNumWorkGroups.y, 1, payload);"
    assert launch in code
    wgsl = _translate(tmp_path, _task(body), "wgsl", "task")
    assert "@builtin(num_workgroups) numWorkGroups: vec3<u32>" in wgsl
    # A mesh shader's groups may be launched by a task shader, whose counts the host does not know.
    mesh = MESH.replace("BODY", "SetMeshOutputsEXT(gl_NumWorkGroups.x, 1);")
    with pytest.raises(ValueError, match="gl_NumWorkGroups"):
        _translate(tmp_path, mesh, "directx", "mesh")


@pytest.mark.parametrize("size", ["(4, 1, 1)", ""])
def test_a_size_of_the_host_leaves_the_dispatch_to_the_whole_group(tmp_path, size):
    path = tmp_path / "shader.cgl"
    path.write_text(f"""shader S {{
    struct Payload {{ uint value; }};
    groupshared Payload payload;
    task {{
        @ host_workgroup_size{size}
        void main(uint g @gl_LocalInvocationIndex) {{
            if (g == 2u) {{ DispatchMesh(1, 1, 1, payload); return; }}
            DispatchMesh(0, 0, 0, payload);
        }}
    }}
}}""")
    code = crosstl.translate(str(path), backend="directx", format_output=False)
    assert "groupshared uint3 mesh_groups;" in code
    assert code.index("GroupMemoryBarrierWithGroupSync();") < code.index("DispatchMesh")
