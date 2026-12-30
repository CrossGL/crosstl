"""Whole-function checks keep all declarations when reading a body once."""

from crosstl.translator import parse
from crosstl.translator.semantics import (
    memory_pointers,
    pointer_addresses,
    reference_targets,
)


def _walks(monkeypatch, module):
    walked = []
    visit = module.function_body_nodes

    def record(function):
        walked.append(function.name)
        return visit(function)

    monkeypatch.setattr(module, "function_body_nodes", record)
    return walked


def test_address_check_accounts_for_later_shadowing_before_choosing_a_cast(monkeypatch):
    program = parse("""shader Example {
        void run(uint* p, uint* q) {
            uint x = uint(p);
            if (x > 0u) { uint p = x; }
            uint y = uint(q);
        }
    }""")
    walked = _walks(monkeypatch, pointer_addresses)
    conversion = pointer_addresses.address_conversion(program, "opengl", "cuda")
    assert conversion.arguments[0].name == "q"
    assert walked == ["run"]


def test_moved_buffers_exclude_globals_shadowed_in_nested_blocks(monkeypatch):
    program = parse("""shader Example {
        RWStructuredBuffer<uint> data;
        RWStructuredBuffer<uint> other;
        @compute void run() {
            data++;
            other++;
            if (true) { uint data = 1u; }
        }
    }""")
    walked = _walks(monkeypatch, memory_pointers)
    moved = memory_pointers._moved_buffers(program, program.functions[0])
    assert [buffer.name for buffer, _ in moved] == ["other"]
    assert walked == ["run"]


def test_only_calls_to_pointer_reference_helpers_can_supply_a_missing_root(monkeypatch):
    program = parse("""shader Example {
        void fill(uint* src, uint* p) { p = src; }
        void go(uint* data) { uint* q; fill(data, q); }
    }""")
    walked = _walks(monkeypatch, reference_targets)
    local = program.functions[1].body.statements[0]
    reference_targets.aim_references(program)
    assert local.initial_value is None
    assert walked == []
    program.functions[0].parameters[1].qualifiers = ["inout"]
    reference_targets.aim_references(program)
    assert local.initial_value.name == "data"
    assert walked == ["fill", "go"]


def test_address_checks_share_module_names_between_functions(monkeypatch):
    program = parse("""shader Example {
        RWStructuredBuffer<uint> data;
        uint index;
        void value(uint data) { uint x = uint(data) + uint(index); }
        void difference(uint* p) { uint d = uint(data - p); }
        void address() { uint y = uint(data); }
    }""")
    names = pointer_addresses._global_names

    class SharedNames:
        def __init__(self, group):
            self.group = group

        def __contains__(self, name):
            return name in self.group

        def __iter__(self):
            raise AssertionError("A function rescanned the module names")

    def shared(shader):
        return tuple(SharedNames(group) for group in names(shader))

    monkeypatch.setattr(pointer_addresses, "_global_names", shared)
    cast = pointer_addresses.address_conversion(program, "opengl", "cuda")
    assert cast is program.functions[-1].body.statements[0].initial_value
