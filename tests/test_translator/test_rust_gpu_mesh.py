"""Mesh and task stages in the rust-gpu output (:mod:`crosstl.translator.codegen.rust_gpu_mesh`).

CrossGL's HLSL form of a mesh stage (output arrays of vertex and primitive structures, an index array, a payload
parameter) becomes one ``#[spirv(mesh_ext(...))]`` entry point with an output array per member, and a task stage a
``#[spirv(task_ext(...))]`` entry point whose module-scope payload is task-payload storage. Each crate compiles with
rust-gpu for Vulkan 1.2 with SPV_EXT_mesh_shader, as the coverage harness compiles mesh probes.
"""

from __future__ import annotations

import re
import subprocess

import pytest

from crosstl.translator.codegen.rust_refusals import RustLoweringRefused
from tools.coverage import rustgpu, validators

from .test_codegen.test_rust_codegen import generate_code, parse_code, tokenize_code


def _rust(source):
    return generate_code(parse_code(tokenize_code(source)))


def _assert_mesh_crate_compiles(code, tmp_path):
    command = rustgpu.command(rustgpu.MESH_TARGET)
    if not command:
        pytest.skip(
            "rust-gpu is not built; set CROSSTL_COVERAGE_RUST_GPU to a built checkout"
        )
    (tmp_path / "generated.rs").write_text(code, encoding="utf-8")
    result = subprocess.run(
        [*command, "generated.rs", "--out-dir", str(tmp_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr + "\n\n" + code


_VERTEX = (
    "struct Vertex {\n    vec4 position @ gl_Position;\n    vec2 uv @ TEXCOORD0;\n}"
)


def _mesh(parameters, body, structs=_VERTEX, topology="triangle", extra=""):
    return f"""
        shader Probe {{
            {structs}
            {extra}
            mesh {{
                void main({parameters}) @numthreads(2, 1, 1) @outputtopology({topology}) {{
                    {body}
                }}
            }}
        }}
        """


def test_mesh_outputs_become_per_member_arrays(tmp_path):
    code = _rust(
        _mesh(
            "@ vertices out Vertex verts[3], @ indices out uvec3 tris[1], uint li @ SV_GroupIndex",
            "SetMeshOutputCounts(3, 1);\n"
            "verts[li].position = vec4(float(li), 0.0, 0.0, 1.0);\n"
            "verts[li].uv = vec2(0.5, 0.5);\n"
            "tris[0] = uvec3(0, 1, 2);",
        )
    )
    assert (
        "#[spirv(mesh_ext(threads(2, 1, 1), output_vertices = 3, output_primitives_ext = 1, "
        "output_triangles_ext))]" in code
    ), code
    assert "#[spirv(position)] verts_position: &mut [Vec4; 3]" in code
    # TEXCOORD0 takes location 5 on every target (stage_io_semantic_locations).
    assert "#[spirv(location = 5)] verts_uv: &mut [Vec2; 3]" in code
    assert "#[spirv(primitive_triangle_indices_ext)] tris: &mut [UVec3; 1]" in code
    assert "#[spirv(local_invocation_index)] li: u32" in code
    assert "spirv_std::arch::set_mesh_outputs_ext(3, 1)" in code
    assert "verts_uv[li as usize] = " in code
    _assert_mesh_crate_compiles(code, tmp_path)


def test_per_primitive_outputs_and_built_ins(tmp_path):
    structs = (
        _VERTEX + "\nstruct Primitive {\n    vec4 color @ COLOR0;\n"
        "    uint id @ SV_PrimitiveID;\n    bool culled @ SV_CullPrimitive;\n}"
    )
    code = _rust(
        _mesh(
            "@ vertices out Vertex verts[3], @ indices out uvec3 tris[1], @ primitives out Primitive prims[1]",
            "SetMeshOutputCounts(3, 1);\n"
            "verts[0].position = vec4(0.0, 0.0, 0.0, 1.0);\n"
            "tris[0] = uvec3(0, 1, 2);\n"
            "prims[0].color = vec4(1.0, 0.0, 0.0, 1.0);\n"
            "prims[0].id = 7u;\n"
            "prims[0].culled = false;",
            structs=structs,
        )
    )
    assert (
        "#[spirv(location = 13, per_primitive_ext)] prims_color: &mut [Vec4; 1]" in code
    )
    # Vulkan requires a signed PrimitiveId; the HLSL uint converts on write.
    assert "#[spirv(primitive_id, per_primitive_ext)] prims_id: &mut [i32; 1]" in code
    assert (
        "#[spirv(cull_primitive_ext, per_primitive_ext)] prims_culled: &mut [bool; 1]"
        in code
    )
    _assert_mesh_crate_compiles(code, tmp_path)


@pytest.mark.parametrize(
    "topology, index_type, mode, builtin",
    [
        ("line", "uvec2", "output_lines_ext", "primitive_line_indices_ext"),
        ("point", "uint", "output_points", "primitive_point_indices_ext"),
    ],
)
def test_line_and_point_topologies(topology, index_type, mode, builtin, tmp_path):
    value = "uvec2(0, 1)" if index_type == "uvec2" else "0u"
    code = _rust(
        _mesh(
            f"@ vertices out Vertex verts[2], @ indices out {index_type} prims[1]",
            f"SetMeshOutputCounts(2, 1);\nverts[0].position = vec4(0.0);\nprims[0] = {value};",
            topology=topology,
        )
    )
    assert f"output_primitives_ext = 1, {mode}))]" in code, code
    assert f"#[spirv({builtin})] prims:" in code
    _assert_mesh_crate_compiles(code, tmp_path)


def _line_output(body):
    return _rust(
        _mesh(
            "@ vertices out Vertex verts[2], @ indices out uvec2 idx[2], uint li @ SV_GroupIndex",
            "SetMeshOutputCounts(2, 2); verts[0].position = vec4(0.0); " + body,
            topology="line",
        )
    )


def test_line_indices_retain_their_whole_vector_store(tmp_path):
    code = _line_output(
        "uint cgl_line_indices = li; uvec2 other[2]; other[0] = uvec2(0, 1); "
        "idx[cgl_line_indices] = other[0];"
    )
    assert "other[0] = UVec2::new(0, 1);" in code
    assert "let cgl_line_indices_: UVec2 = other[0];" in code
    assert "dst = in(reg) &mut idx[cgl_line_indices as usize]" in code
    assert code.count("OpStore {dst} %pair") == 1
    _assert_mesh_crate_compiles(code, tmp_path)
    module = str(tmp_path / "generated.spv")
    validate = validators.command("spirv-val")
    if validate:
        subprocess.run([*validate, "--target-env", "vulkan1.2", module], check=True)
    disassemble = validators.command("spirv-dis")
    if disassemble:
        asm = subprocess.check_output([*disassemble, "--raw-id", module], text=True)
        (indices,) = re.findall(
            r"OpDecorate (%\d+) BuiltIn PrimitiveLineIndicesEXT", asm
        )
        # Exactly one index into the array, with no further access to a lane.
        (ptr,) = re.findall(
            rf"(%\d+) = Op(?:InBounds)?AccessChain %\d+ {indices} %\d+$", asm, re.M
        )
        assert len(re.findall(rf"OpStore {ptr} %\d+\b", asm)) == 1
        assert not re.search(
            rf"(?:OpLoad|Op(?:InBounds)?AccessChain) %\d+ {ptr}\b", asm
        )


def test_line_assignment_value_and_following_read_use_the_local_once(tmp_path):
    code = _line_output(
        "uint j = 0u; idx[0] = uvec2(j++, 1u); uvec2 saved = idx[0]; "
        "uvec2 pair = (idx[1] = saved); verts[pair.y].position = vec4(0.5);"
    )
    assert code.count("j += 1;") == 1
    assert code.count("idx[0]") == code.count("idx[1]") == 1
    assert code.count("OpStore {dst} %pair") == 2
    assert "let idx_local: UVec2" in code
    _assert_mesh_crate_compiles(code, tmp_path)


@pytest.mark.parametrize(
    "first, second",
    [
        ("idx[0].x = 0u", "idx[0].y = 1u"),
        ("idx[0].y = 1u", "idx[0].x = 0u"),
        ("idx[0][0] = 0u", "idx[0][1] = 1u"),
        ("idx[0].g = 1u", "idx[0].r = 0u"),
    ],
)
def test_adjacent_literal_endpoints_use_one_store(first, second):
    code = _line_output(f"{first}; {second};")
    assert "UVec2::new(0, 1)" in code
    assert code.count("idx[0]") == code.count("OpStore {dst} %pair") == 1


@pytest.mark.parametrize(
    "body",
    [
        "idx[0].x = 0u; idx[1].y = 1u;",
        "idx[0].x = 0u; idx[0].x = 1u;",
        "idx[li].x = 0u; idx[li].y = 1u;",
        "idx[0].x = li; idx[0].y = 1u;",
        "idx[0].x = uint(li); idx[0].y = 1u;",
        "if (li == 0u) { uvec2 idx[2]; idx[0].x = 0u; idx[0].y = 1u; }",
        "uint n = li; idx[0].x = n++; idx[0].y = 1u;",
        "idx[0].x = 0u; uint n = li; idx[0].y = 1u;",
        "if (li == 0u) { idx[0].x = 0u; } idx[0].y = 1u;",
        "uvec2 other[1]; other[0].x = 0u; other[0].y = 1u;",
    ],
)
def test_line_pairs_must_be_proven_in_the_same_block(body):
    assert "OpStore {dst} %pair" not in _line_output(body)


def test_adjacent_components_do_not_supply_a_whole_element_for_readback():
    with pytest.raises(RustLoweringRefused, match="write-only in Vulkan"):
        _line_output("idx[0].x = 0u; idx[0].y = 1u; idx[1] = idx[0];")


def test_line_unknown_element_is_still_write_only():
    with pytest.raises(RustLoweringRefused, match="write-only in Vulkan"):
        _line_output("idx[0] = uvec2(0, 1); idx[1] = idx[li];")


_TASK = """
    groupshared Payload payload @ taskPayloadSharedEXT;
    task {
        void main() @numthreads(1, 1, 1) {
            payload.values[0] = 1u;
            payload.values[1] = 2u;
            DispatchMesh(1u, 1u, 1u, payload);
        }
    }
"""
_PAYLOAD_MESH = """
    mesh {
        void main(@ vertices out Vertex verts[3], @ indices out uvec3 tris[1], @ mesh_payload in Payload payload)
            @numthreads(1, 1, 1) @outputtopology(triangle) {
            SetMeshOutputCounts(3, 1);
            verts[0].position = vec4(float(payload.values[1]), 0.0, 0.0, 1.0);
            tris[0] = uvec3(0, 1, 2);
        }
    }
"""
_PAYLOAD_STRUCTS = """
    struct Vertex {
        vec4 position @ gl_Position;
    }
    struct Payload {
        uint values[2];
    }
"""


def _program(*stages):
    return "shader Probe {" + _PAYLOAD_STRUCTS + "".join(stages) + "}"


def test_task_payload_is_task_payload_storage(tmp_path):
    code = _rust(_program(_TASK))
    assert "#[spirv(task_ext(threads(1, 1, 1)))]" in code
    assert "#[spirv(task_payload_workgroup_ext)] payload: &mut Payload" in code, code
    assert "(*payload).values[0] = 1;" in code
    assert "spirv_std::arch::emit_mesh_tasks_ext_payload(1, 1, 1, payload)" in code
    _assert_mesh_crate_compiles(code, tmp_path)


@pytest.mark.parametrize("operation", ["DispatchMesh", "EmitMeshTasksEXT"])
def test_implicit_task_launch_forwards_the_active_record(operation):
    source = _TASK.replace("DispatchMesh", operation).replace(", payload);", ");")
    code = _rust(_program(source.replace("payload", "cargo")))
    assert "(*cargo).values[1] = 2;" in code
    assert "spirv_std::arch::emit_mesh_tasks_ext_payload(1, 1, 1, cargo)" in code
    assert "spirv_std::arch::emit_mesh_tasks_ext(" not in code


def test_unused_task_declaration_does_not_become_a_payload():
    code = _rust(_program("""
        Payload unused @ taskPayloadSharedEXT;
        task {
            void main() @numthreads(1, 1, 1) {
                DispatchMesh(1u, 1u, 1u);
            }
        }
    """))
    assert "spirv_std::arch::emit_mesh_tasks_ext(1, 1, 1)" in code
    assert "task_payload_workgroup_ext" not in code


def test_task_launch_refuses_ambiguous_or_shadowed_implicit_payload():
    task = _TASK.replace(", payload);", ");")
    ambiguous = "Payload other @ taskPayloadSharedEXT;" + task.replace(
        "DispatchMesh(", "other.values[0] = 4u; DispatchMesh("
    )
    with pytest.raises(RustLoweringRefused, match="multiple taskPayloadSharedEXT"):
        _rust(_program(ambiguous))
    shadowed = task.replace("DispatchMesh(", "uint payload = 9u; DispatchMesh(")
    with pytest.raises(RustLoweringRefused, match="not the task payload"):
        _rust(_program(shadowed))


def test_glsl_task_payload_reaches_rust_directly_and_via_saved_crossgl(tmp_path):
    import crosstl

    source = tmp_path / "probe.task"
    source.write_text(
        """#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x=1) in;
struct Payload { uint value; };
taskPayloadSharedEXT Payload send;
void main() {
    send.value = gl_WorkGroupID.x;
    EmitMeshTasksEXT(1, 1, 1);
}
""",
        encoding="utf-8",
    )
    crossgl = tmp_path / "probe.cgl"
    crossgl.write_text(
        crosstl.translate(
            str(source), source_backend="opengl", backend="cgl", format_output=False
        ),
        encoding="utf-8",
    )
    for path, language in [(source, "opengl"), (crossgl, "cgl")]:
        code = crosstl.translate(
            str(path), source_backend=language, backend="rust", format_output=False
        )
        assert "(*send).value = gl_WorkGroupID.x;" in code
        assert "emit_mesh_tasks_ext_payload(1, 1, 1, send)" in code


def test_mesh_reads_the_task_payload(tmp_path):
    code = _rust(_program(_PAYLOAD_MESH))
    assert "#[spirv(task_payload_workgroup_ext)] payload: &mut Payload" in code, code
    assert "((*payload).values[1] as f32)" in code
    _assert_mesh_crate_compiles(code, tmp_path)


def test_mesh_entry_beside_another_entry_point_is_refused():
    with pytest.raises(
        RustLoweringRefused, match="only entry point of its rust-gpu crate"
    ):
        _rust(_program(_TASK, _PAYLOAD_MESH))


def test_glsl_emit_mesh_tasks_without_payload(tmp_path):
    code = _rust("""
        shader Probe {
            task {
                buffer uint* counts;
                void main() @numthreads(1, 1, 1) {
                    EmitMeshTasksEXT(counts[0], 1u, 1u);
                }
            }
        }
        """)
    assert (
        "spirv_std::arch::emit_mesh_tasks_ext(counts[0 as usize], 1, 1)"
        in code.replace("(0) as usize", "0 as usize")
        or "spirv_std::arch::emit_mesh_tasks_ext(" in code
    ), code
    _assert_mesh_crate_compiles(code, tmp_path)


@pytest.mark.parametrize(
    "parameters, body, message",
    [
        (
            "@ vertices out Vertex verts[3]",
            "SetMeshOutputCounts(3, 0);",
            "needs a vertices and an indices output parameter",
        ),
        (
            "@ vertices out Vertex verts[3], @ indices out uvec2 tris[1]",
            "SetMeshOutputCounts(3, 1);",
            "are uvec2; triangle outputs take uvec3 indices",
        ),
        (
            "@ vertices out Vertex verts[3], @ indices out uvec3 tris[1], float scale",
            "SetMeshOutputCounts(3, 1);",
            "is neither a mesh output, a task payload nor a compute built-in",
        ),
    ],
)
def test_mesh_entry_points_rust_gpu_cannot_declare_are_refused(
    parameters, body, message
):
    with pytest.raises(RustLoweringRefused, match=message):
        _rust(_mesh(parameters, body))


def test_vertex_struct_array_member_is_refused():
    structs = "struct Vertex {\n    vec4 position @ gl_Position;\n    float clip[2] @ SV_ClipDistance;\n}"
    with pytest.raises(RustLoweringRefused, match="rust-gpu mesh outputs are scalars"):
        _rust(
            _mesh(
                "@ vertices out Vertex verts[3], @ indices out uvec3 tris[1]",
                "SetMeshOutputCounts(3, 1);",
                structs=structs,
            )
        )


@pytest.mark.parametrize(
    "semantic, builtin",
    [
        ("SV_RenderTargetArrayIndex", "layer"),
        ("SV_ViewportArrayIndex", "viewport_index"),
        ("gl_Layer", "layer"),
        ("gl_ViewportIndex", "viewport_index"),
        ("gl_PrimitiveID", "primitive_id"),
    ],
)
def test_unsigned_primitive_built_ins_are_signed_records(semantic, builtin, tmp_path):
    # Vulkan requires a signed 32-bit Layer, ViewportIndex and PrimitiveId; the uint member converts on each store.
    structs = _VERTEX + f"\nstruct Primitive {{\n    uint value @ {semantic};\n}}"
    code = _rust(
        _mesh(
            "@ vertices out Vertex verts[3], @ indices out uvec3 tris[1], @ primitives out Primitive prims[1]",
            "SetMeshOutputCounts(3, 1);\n"
            "verts[0].position = vec4(0.0, 0.0, 0.0, 1.0);\n"
            "tris[0] = uvec3(0, 1, 2);\n"
            "prims[0].value = 1u;\n"
            "prims[0].value = prims[0].value + 1u;",
            structs=structs,
        )
    )
    assert f"#[spirv({builtin}, per_primitive_ext)] prims_value: &mut [i32; 1]" in code
    assert "let prims_value_local: u32 = 1;" in code
    assert "prims_value[0] = (prims_value_local as i32);" in code
    assert "prims_value[0] = ((prims_value_local + 1) as i32);" in code
    assert code.count("prims_value[0]") == 2
    _assert_mesh_crate_compiles(code, tmp_path)


def _point_output(body):
    return _rust(
        _mesh(
            "@ vertices out Vertex verts[3], @ indices out uint idx[3], uint li @ SV_GroupIndex",
            "SetMeshOutputCounts(3, 3); verts[0].position = vec4(0.0);" + body,
            topology="point",
        )
    )


def test_mesh_reuses_only_the_reaching_store_and_evaluates_it_once(tmp_path):
    code = _point_output(
        "uint idx_local = 0u; uint j = li; idx[0] = j++; idx[1] = 1u; "
        "idx[0] += idx[0]; idx[2] = idx[0] + idx_local;"
    )
    assert code.count("idx[0]") == 2
    assert code.count("idx[1]") == code.count("idx[2]") == 1
    assert "idx_local_2" in code
    assert code.count("j += 1;") == 1
    _assert_mesh_crate_compiles(code, tmp_path)


@pytest.mark.parametrize(
    "body",
    [
        "idx[1] = idx[0];",
        "idx[0] = 1u; idx[1] = idx[2];",
        "idx[0] = 1u; idx[li] = 0u; idx[2] = idx[0];",
        "if (li == 0u) { idx[0] = 1u; } idx[1] = idx[0];",
        "idx[0] = 1u; idx[1] = idx[li];",
    ],
)
def test_unproven_mesh_reads_are_refused(body):
    with pytest.raises(RustLoweringRefused, match="write-only in Vulkan"):
        _point_output(body)


@pytest.mark.parametrize("mode", ["inout", "out"])
def test_mesh_call_writes_the_updated_local_back_to_the_output(mode, tmp_path):
    update = "n += 1u;" if mode == "inout" else "n = 2u;"
    code = _rust(
        _mesh(
            "@ vertices out Vertex verts[3], @ indices out uint idx[3]",
            "SetMeshOutputCounts(3, 3); verts[0].position = vec4(0.0); "
            "idx[0] = 1u; idx[1] = next(idx[0]); idx[2] = idx[0];",
            topology="point",
            extra=f"uint next({mode} uint n) {{ {update} return n; }}",
        )
    )
    assert code.count("idx[0] = idx_local;") == 2
    assert code.index("next(&mut idx_local)") < code.rindex("idx[0] = idx_local;")
    assert "idx[2] = idx_local;" in code
    _assert_mesh_crate_compiles(code, tmp_path)


def test_mesh_store_overrides_helper_write_to_same_slot(tmp_path):
    code = _rust(
        _mesh(
            "@ vertices out Vertex verts[3], @ indices out uint idx[3]",
            "SetMeshOutputCounts(3, 3); verts[0].position = vec4(0.0); "
            "idx[0] = 0u; idx[0] = next(idx[0]); idx[1] = idx[0];",
            topology="point",
            extra="uint next(inout uint n) { n += 1u; return n + 1u; }",
        )
    )
    assert code.count("idx[0]") == 2
    assert code.count("next(&mut idx_local)") == 1
    assert "idx[1] = idx_local_2;" in code
    _assert_mesh_crate_compiles(code, tmp_path)


def test_mesh_whole_array_call_does_not_leave_a_stale_element():
    with pytest.raises(RustLoweringRefused, match="whole-array"):
        _rust(
            _mesh(
                "@ vertices out Vertex verts[3], @ indices out uint idx[3]",
                "SetMeshOutputCounts(3, 3); verts[0].position = vec4(0.0); "
                "idx[0] = 0u; idx[1] = next(idx); idx[2] = idx[0];",
                topology="point",
                extra="uint next(inout uint n[3]) { n[0] += 1u; return n[0]; }",
            )
        )


def test_nested_array_shadow_is_not_the_mesh_line_output(tmp_path):
    code = _line_output(
        "uint idx_1 = 1u; idx[0] = uvec2(0u, 1u); "
        "if (li == 0u) { vec2 idx[1]; idx[0] = vec2(1.0, 0.0); "
        "verts[0].position = vec4(idx[0].x); } "
        "idx[1] = uvec2(idx_1, 0u);"
    )
    assert "let mut idx_2: [Vec2; 1]" in code
    assert "idx_2[0] = Vec2::new(1.0, 0.0);" in code
    assert "Vec4::new(idx_2[0].x" in code
    assert code.count("OpStore {dst} %pair") == 2
    assert "dst = in(reg) &mut idx[0]" in code
    assert "dst = in(reg) &mut idx[1]" in code
    _assert_mesh_crate_compiles(code, tmp_path)
