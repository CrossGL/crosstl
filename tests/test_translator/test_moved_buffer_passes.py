"""Moved entry buffers and pointer parameters share a walk of their function."""

import shutil

import pytest

from crosstl.translator import ast, parse
from crosstl.translator.semantics import memory_pointers
from tests.test_translator.test_memory_pointers import (
    _compile,
    _lines,
    _run,
    _translate,
    _vulkan_runtime,
)
from tools.coverage import execution, lowering

MOVED = """shader Probe {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* a;
        buffer float* b;
        buffer float* c;
        buffer float* a_moved;
        void main() {
            int b_moved = 1;
            a += 1;
            b += 2;
            c += 3;
            buffer_store(c, 0, buffer_load(a, 0) + buffer_load(b, 0) + a_moved[0] + b_moved);
        }
    }
}
"""


def _count_passes(monkeypatch, body):
    calls = []
    index = memory_pointers._index_buffer_calls

    def counted(node, names):
        if node is body:
            calls.append(node)
        return index(node, names)

    monkeypatch.setattr(memory_pointers, "_index_buffer_calls", counted)
    return calls


def test_moved_buffers_keep_distinct_names_and_reverse_declaration_order(monkeypatch):
    program = parse(MOVED)
    body = next(iter(program.stages.values())).entry_point.body
    calls = _count_passes(monkeypatch, body)
    memory_pointers._point_moved_buffers(program)
    assert [(s.name, s.initial_value.name) for s in body.statements[:3]] == [
        ("c_moved", "c"),
        ("b_moved_1", "b"),
        ("a_moved_1", "a"),
    ]
    assert len(calls) == 1


def test_moved_buffer_names_do_not_rewrite_each_others_initializers():
    program = parse(MOVED.replace("a += 1;", "a += 1; a_moved += 1;"))
    body = next(iter(program.stages.values())).entry_point.body
    memory_pointers._point_moved_buffers(program)
    assert [(s.name, s.initial_value.name) for s in body.statements[:4]] == [
        ("a_moved_moved", "a_moved"),
        ("c_moved", "c"),
        ("b_moved_1", "b"),
        ("a_moved_1", "a"),
    ]


def test_a_buffer_spelling_in_two_stages_keeps_sequential_initializers():
    program = parse(
        MOVED.replace(
            "shader Probe {",
            "shader Probe { vertex { buffer float* a; void main() {} }",
        )
    )
    vertex, compute = program.stages.values()
    memory_pointers._point_moved_buffers(program)
    assert not vertex.entry_point.body.statements
    statements = compute.entry_point.body.statements
    assert [(s.name, s.initial_value.name) for s in statements[:4]] == [
        ("c_moved", "c"),
        ("b_moved_1", "b"),
        ("a_moved_2", "a"),
        ("a_moved_1", "a_moved_2"),
    ]


def test_nested_buffer_calls_on_distinct_pointer_parameters(monkeypatch):
    program = parse("""shader S {
        void store(float* a, float* b, float* c) {
            buffer_store(c, 0, buffer_load(a, 0) + buffer_load(b, 0));
        }
    }""")
    helper = program.functions[0]
    calls = _count_passes(monkeypatch, helper.body)
    memory_pointers._index_pointer_parameters(program)
    expressions = list(memory_pointers.function_body_nodes(helper))
    assert sorted(
        node.array_expr.name
        for node in expressions
        if isinstance(node, ast.ArrayAccessNode)
    ) == ["a", "b", "c"]
    assert len(calls) == 1


def test_moving_multiple_buffers_keeps_reads_and_writes_separate(tmp_path):
    code = _translate(tmp_path, MOVED)
    assert (
        "c[uint(c_moved)] = a[uint(a_moved_1)] + b[uint(b_moved_1)] + a_moved[0] + b_moved;"
        in _lines(code)
    )
    _compile(tmp_path, code)


def test_displaced_buffer_operands_execute(tmp_path):
    if not shutil.which("spirv-as") or not lowering.can_lower("slang"):
        pytest.skip("slangc or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    assembly = execution.as_spirv("slang", _translate(tmp_path, MOVED))
    assert assembly
    buffers = [
        ("f", [1.0, 2.0, 3.0]),
        ("f", [0.0, 10.0, 20.0]),
        ("f", [-1.0] * 5),
        ("f", [100.0]),
    ]
    result = _run(tmp_path, env, assembly, buffers)
    assert result == [
        buffers[0][1],
        buffers[1][1],
        [-1.0, -1.0, -1.0, 123.0, -1.0],
        [100.0],
    ]
