"""Implicit access to a shifted buffer carries the current pointer through a helper call."""

import shutil

import pytest

import crosstl
from crosstl.translator import parse
from crosstl.translator.semantics import memory_pointers
from tests.test_translator.test_memory_pointers import _run, _translate, _vulkan_runtime
from tools.coverage import execution, lowering

_CAPTURED = """shader Probe {
    compute {
        layout(local_size_x=1, local_size_y=1, local_size_z=1) in;
        buffer int* source;
        buffer int* dest;
        int fetch(uint i) { return source[i]; }
        void store(uint i) { dest[i] = fetch(i); }
        void main() {
            store(0u);
            source += 2;
            dest += 1;
            store(0u);
        }
    }
}
"""


@pytest.mark.parametrize(
    "target", ["opencl", "opengl", "directx", "vulkan", "slang", "wgsl", "rust", "mojo"]
)
def test_nested_helpers_receive_both_moved_offsets(tmp_path, target):
    path = tmp_path / "offsets.cgl"
    path.write_text(_CAPTURED)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if target == "vulkan":
        # The indirect read needs an index too, even though store does not name source.
        assert code.count("OpFunctionParameter") == 5
        assert code.count("OpFunctionCall") == 3
    else:
        assert "source_passed +" in code
        assert "dest_passed +" in code
        literal = "0" if target in ("rust", "mojo") else "0u"
        assert code.count(f"store({literal}, dest_moved, source_moved") == 2


def test_capture_does_not_rename_a_shadow_or_collide_with_a_local():
    program = parse(
        _CAPTURED.replace(
            "return source[i];",
            "int source_passed = 1; { int source = 3; source_passed += source; } return source[i] + source_passed;",
        )
    )
    memory_pointers._point_moved_buffers(program)
    stage = next(iter(program.stages.values()))
    fetch, store = stage.local_functions
    assert [p.name for p in fetch.parameters] == ["i", "source_passed_1"]
    assert len(store.parameters) == 3
    a, b, result = fetch.body.statements
    assert a.name == "source_passed"
    assert b.statements[0].name == "source"
    assert b.statements[1].expression.value.name == "source"
    assert result.value.left.array_expr.name == "source_passed_1"


def test_parameter_shadowing_a_moved_global_is_not_a_capture():
    program = parse(
        _CAPTURED.replace(
            "uint i) { return source[i];", "uint source) { return int(source);"
        )
    )
    memory_pointers._point_moved_buffers(program)
    fetch, store = next(iter(program.stages.values())).local_functions
    assert [p.name for p in fetch.parameters] == ["source"]
    assert [p.name for p in store.parameters] == ["i", "dest_passed"]


def _execute(tmp_path, code, buffers):
    if not shutil.which("spirv-as") or not lowering.can_lower("slang"):
        pytest.skip("slangc or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    assembly = execution.as_spirv("slang", code)
    assert assembly
    return _run(tmp_path, env, assembly, buffers)


@pytest.mark.parametrize(
    "advance, expected", [(False, [-7, 19, -1]), (True, [12, 31, -1])]
)
def test_moved_captures_execute_with_distinct_input_and_output_offsets(
    tmp_path, advance, expected
):
    source = _CAPTURED
    if advance:
        source = source.replace("source += 2;", "source += 1;").replace(
            "return source[i];", "source += 1; return source[i];"
        )
    code = _translate(tmp_path, source)
    values = [-7, 12, 19, 31]
    assert _execute(tmp_path, code, [("i", values), ("i", [-1] * 3)]) == [
        values,
        expected,
    ]


def test_a_helper_keeps_the_old_destination_when_it_moves_a_capture(tmp_path):
    source = """shader Probe {
        compute {
            layout(local_size_x=1, local_size_y=1, local_size_z=1) in;
            buffer int* dest;
            void place(int x) {
                device int* old = dest;
                dest += 1;
                old[0] = x;
                dest[0] = x + 1;
            }
            void main() { place(3); dest += 1; place(7); }
        }
    }
    """
    code = _translate(tmp_path, source)
    assert "inout int dest_passed" in code
    assert "int old = dest_passed;" in code
    assert _execute(tmp_path, code, [("i", [-1] * 5)]) == [[3, 4, 7, 8, -1]]


def test_an_uncalled_helper_does_not_need_offsets():
    program = parse(_CAPTURED.replace("store(0u);", "dest[0] = source[0];"))
    memory_pointers._point_moved_buffers(program)
    for helper in next(iter(program.stages.values())).local_functions:
        assert [p.name for p in helper.parameters] == ["i"]


def test_buffer_builtins_access_the_current_element(tmp_path):
    source = _CAPTURED.replace(
        "return source[i];", "return buffer_load(source, i);"
    ).replace("dest[i] = fetch(i);", "buffer_store(dest, i, fetch(i));")
    code = _translate(tmp_path, source)
    assert "buffer_load(" not in code and "buffer_store(" not in code
    values = [-7, 12, 19, 31]
    assert _execute(tmp_path, code, [("i", values), ("i", [-1] * 3)]) == [
        values,
        [-7, 19, -1],
    ]
