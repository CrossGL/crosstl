"""One-use pointer assignments can carry Metal argument tables and local renames."""

import gc
import weakref
from copy import copy

import pytest

from crosstl.translator import parse
from crosstl.translator.codegen import metal_program_entries as entries
from crosstl.translator.codegen.metal_argument_tables import (
    metal_argument_tables,
    metal_entry_argument_table,
)
from crosstl.translator.codegen.metal_codegen import MetalCodeGen

_FIRST = """
shader S {
    int add(int x) {
        int t = data[0];
        ptr<int> p = &t;
        int v = p[0];
        { int data = x; v += data; }
        return v;
    }
    compute {
        layout(binding = 0) buffer int* data;
        void main() { data[0] = add(5); }
    }
"""
_SECOND = """
    compute {
        layout(binding = 0) buffer int* other;
        void main() { other[0] = 1; }
    }
"""


def _unmodified(program):
    for node in program.walk():
        assert getattr(node, "name", None) != "data_"
        assert metal_argument_tables(node) is None
        assert metal_entry_argument_table(node) is None


def _track_pointer_copies(monkeypatch):
    copies = []
    assign = entries.assign_generic_pointer_spaces

    def record(program, *args, **kwargs):
        _unmodified(program)
        result = assign(program, *args, **kwargs)
        assert result is not program
        copies.append(weakref.ref(result))
        return result

    monkeypatch.setattr(entries, "assign_generic_pointer_spaces", record)
    return copies


@pytest.mark.parametrize("second", ["", _SECOND], ids=["single", "both"])
def test_a_private_pointer_copy_is_enough(monkeypatch, second):
    copies = _track_pointer_copies(monkeypatch)
    program = parse(_FIRST + second + "}")
    generator = MetalCodeGen()
    rename = entries.rename_metal_shadowing_declarations

    def check(ast, *args, **kwargs):
        assert ast is copies[-1]()
        result = rename(ast, *args, **kwargs)
        assert result is ast
        return result

    monkeypatch.setattr(entries, "rename_metal_shadowing_declarations", check)
    metal = generator.generate(program)
    assert "thread int* p = &t;" in metal
    assert "int data_ = x;" in metal and "v += data_;" in metal
    assert "data[0] = add(5, data);" in metal
    assert metal.count("[[buffer(0)]]") == (2 if second else 1)
    assert generator.generate(program) == metal
    _unmodified(program)
    gc.collect()
    assert len(copies) == 2
    assert all(ref() is None for ref in copies)


def test_the_renderer_can_use_the_same_assigned_program_twice():
    class Twice(MetalCodeGen):
        def render_program(self, ast, target_stage=None):
            first = super().render_program(ast, target_stage)
            _unmodified(ast)
            assert super().render_program(ast, target_stage) == first
            return first

    program = parse(_FIRST + _SECOND + "}")
    assert Twice().generate(program) == MetalCodeGen().generate(program)


def test_a_replacement_root_keeps_shared_nodes_unchanged(monkeypatch):
    borrowed = []

    def replace(ast, _codegen):
        borrowed.append(ast)
        return copy(ast)

    program = parse(_FIRST + _SECOND + "}")
    expected = MetalCodeGen().generate(program)
    monkeypatch.setattr(entries, "lower_metal_post_tessellation", replace)
    assert MetalCodeGen().generate(program) == expected
    (source,) = borrowed
    _unmodified(source)


def test_custom_rewrite_can_keep_its_input():
    class Recorder(MetalCodeGen):
        def rewrite_rendered_program(self, ast, target_stage):
            self.saved = ast
            return super().rewrite_rendered_program(ast, target_stage)

    generator = Recorder()
    program = parse(_FIRST + _SECOND + "}")
    assert generator.generate(program) == MetalCodeGen().generate(program)
    assert generator.saved is not program
    _unmodified(generator.saved)


def test_retry_uses_a_fresh_pointer_copy(monkeypatch):
    program = parse("""
        shader S {
            struct V { vec4 p; };
            StructuredBuffer<int> data @binding(0);
            StructuredBuffer<V> items[] @binding(2);
            int add(int x) {
                int t = x + data[0];
                ptr<int> p = &t;
                int v = p[0];
                { int data = 0; v += data; }
                return v;
            }
            fragment {
                vec4 main(@flat int i @location(0)) @location(0) {
                    return items[add(i)][3].p;
                }
            }
        }
        """)
    copies = _track_pointer_copies(monkeypatch)
    generator = MetalCodeGen()
    metal = generator.generate(program)
    assert generator.indirect_resource_arrays == {"items"}
    assert "int data_ = 0;" in metal and "v += data_;" in metal
    assert "const device items_slot* items [[buffer(2)]]" in metal
    assert "return items[add(i, data)].elements[3].p;" in metal
    _unmodified(program)
    gc.collect()
    assert len(copies) == 2
    assert all(ref() is None for ref in copies)
