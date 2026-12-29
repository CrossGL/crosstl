"""A bounded lane store must reconverge before a Rust task emits mesh workgroups."""

import pytest

import crosstl

from .test_rust_gpu_mesh import _assert_mesh_crate_compiles

_STAGE = """#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 2) in;
struct Payload { uint ids[2]; };
taskPayloadSharedEXT Payload payload;
void main() {
    payload.ids[gl_LocalInvocationIndex] = 5u;
    EmitMeshTasksEXT(1, 1, 1);
}
"""

_CGL = """shader Main {
    struct Payload { uint ids[2]; };
    Payload payload @taskPayloadSharedEXT;
    task {
        layout(local_size_y = 2) in;
        uint lane @input @gl_LocalInvocationIndex;
        void main() {
            payload.ids[lane] = 5u;
            DispatchMesh(1, 1, 1);
        }
    }
}
"""


def _translate(path, language, target="rust"):
    return crosstl.translate(
        str(path), source_backend=language, backend=target, format_output=False
    )


def _branch(code, index):
    assert f"if ({index} == 0)" in code
    assert "(*payload).ids[0] = 5;" in code
    assert "(*payload).ids[1] = 5;" in code
    assert code.count("emit_mesh_tasks_ext_payload(") == 1
    assert "}\n    unsafe { spirv_std::arch::emit_mesh_tasks_ext_payload(" in code
    assert "unchecked" not in code and "as usize" not in code


def test_glsl_and_saved_crossgl_write_one_slot_before_launch(tmp_path):
    shader = tmp_path / "probe.task"
    shader.write_text(_STAGE, encoding="utf-8")
    saved = tmp_path / "probe.cgl"
    saved.write_text(_translate(shader, "opengl", "cgl"), encoding="utf-8")
    for path, language in ((shader, "opengl"), (saved, "cgl")):
        _branch(_translate(path, language), "gl_LocalInvocationIndex")


def test_task_lane_identity_comes_from_the_builtin_not_its_name(tmp_path):
    saved = tmp_path / "probe.cgl"
    saved.write_text(_CGL, encoding="utf-8")
    code = _translate(saved, "cgl")
    _branch(code, "lane")
    assert "#[spirv(task_ext(threads(1, 2, 1)))]" in code
    _assert_mesh_crate_compiles(code, tmp_path)


@pytest.mark.parametrize(
    "before, after",
    [
        ("local_size_y = 2", "local_size_y = 1"),
        ("local_size_y = 2", "local_size_y = 2, local_size_z = 2"),
        ("local_size_y = 2", "local_size_y = 2, local_size_y_id = 4"),
        ("ids[2]", "ids[3]"),
        ("ids[lane]", "ids[lane + 0u]"),
        ("ids[lane]", "ids[gl_WorkGroupID.x]"),
        ("payload.ids[lane]", "uint slot = lane; payload.ids[slot]"),
        ("payload.ids[lane]", "uint lane = 1u; payload.ids[lane]"),
        ("ids[lane] = 5u", "ids[lane] = lane"),
        ("ids[lane] = 5u", "ids[lane] += 5u"),
    ],
)
def test_other_payload_stores_keep_checked_indexing(tmp_path, before, after):
    assert before in _CGL
    path = tmp_path / "probe.cgl"
    path.write_text(_CGL.replace(before, after), encoding="utf-8")
    code = _translate(path, "cgl")
    assert "as usize]" in code and "if (" not in code
    assert "emit_mesh_tasks_ext_payload(" in code
