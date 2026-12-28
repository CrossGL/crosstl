"""Reachability of the warp and mesh helpers selected for inlining."""

import pytest

from crosstl.translator import ast as A
from crosstl.translator import parse
from crosstl.translator.semantics import warp_helpers
from crosstl.translator.semantics.hub_types import call_name


def _exchange(node):
    return isinstance(node, A.FunctionCallNode) and call_name(node) == "exchange"


def test_callers_of_a_warp_overload_include_cycles_but_not_the_unrelated_overload():
    program = parse("""shader K {
            void first() { second(); }
            void second() { first(); leaf(); }
            void leaf() { exchange(); }
            void leaf(int n) {}
            void marker() {}
        }""")
    first, second, leaf, _, marker = program.functions
    # The general walk sees the expression in the attribute. The inliner cannot rewrite it.
    marker.attributes = [
        A.AttributeNode("tag", [A.FunctionCallNode(A.IdentifierNode("exchange"), [])])
    ]
    inliner = warp_helpers.HelperInliner(program, _exchange, pytest.fail, set())
    reached, names = inliner.warp_functions(inliner.helpers(program.functions))
    assert reached == {id(first), id(second), id(leaf)}
    assert names == {"first", "second", "leaf"}


def test_a_mesh_output_identifier_selects_its_writer_and_caller():
    program = parse("""shader K {
            void draw() { place(); }
            void place() { vertices[0] = 1; }
            void unrelated() {}
        }""")

    def output(node):
        return isinstance(node, A.IdentifierNode) and node.name == "vertices"

    inliner = warp_helpers.HelperInliner(program, output, pytest.fail, set())
    _, names = inliner.warp_functions(inliner.helpers(program.functions))
    assert names == {"draw", "place"}


def test_one_root_scan_keeps_all_overloads_reached_by_another_entry(monkeypatch):
    program = parse("""shader K {
            void live() { read(); }
            void read() { tail(); }
            void read(int n) { alternate(); }
            void tail() { live(); }
            void alternate() {}
            void dead() { orphan(); }
            void orphan() { dead(); }
            @compute void other() { live(); }
        }""")
    inliner = warp_helpers.HelperInliner(program, _exchange, pytest.fail, set())
    helpers = inliner.helpers(program.functions)
    called = (id(function) for group in helpers.values() for function in group)
    references = warp_helpers._references
    scans = []

    def record(node, skipped):
        if node is program:
            scans.append(node)
        return references(node, skipped)

    monkeypatch.setattr(warp_helpers, "_references", record)
    warp_helpers.drop_uncalled_functions(program, [program.functions], helpers, called)
    assert [f.name for f in program.functions] == [
        "live",
        "read",
        "read",
        "tail",
        "alternate",
        "other",
    ]
    assert len(scans) == 1


def test_a_value_argument_needs_no_assigned_storage_scan(monkeypatch):
    program = parse("""shader K {
            uint read(uint x) { return exchange(x); }
            @compute void run() { uint value = read(9u); }
        }""")

    def unexpected(_body):
        pytest.fail("No storage argument to check")

    monkeypatch.setattr(warp_helpers, "_assigned_names", unexpected)
    warp_helpers.inline_warp_helpers(program, _exchange, pytest.fail, set())
    assert [f.name for f in program.functions] == ["run"]
    assert sum(_exchange(node) for node in program.walk()) == 1
