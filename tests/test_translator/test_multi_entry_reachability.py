"""Batch entry selection keeps exactly the functions and arguments any one artifact can use."""

import pytest

from crosstl.translator import ast as A
from crosstl.translator import parse
from crosstl.translator.semantics import declared_types as declarations


def _module():
    program = parse("""shader K {
            void first() { second(); }
            void second() { first(); }
            void overload() { first(); }
            void overload(int n) { second(); }
            void primary() {}
            void specialization() {}
            void through_other() {}
            void from_initializer() {}
            void unused() {}
            @compute void left() { overload(); other(); }
            @compute void right() { primary(); }
            @compute void other() { through_other(); }
        }""")
    functions = {f.name: f for f in program.functions}
    functions["specialization"].add_annotation(
        "explicit_specialization", ("primary", ["int"])
    )
    stage = A.FunctionNode("stage", A.PrimitiveType("void"), [], A.BlockNode([]))
    program.stages[A.ShaderStage.COMPUTE] = A.StageNode(A.ShaderStage.COMPUTE, stage)
    for name in ("left", "right", "other", "stage"):
        variable = A.VariableNode(name + "_data", A.PrimitiveType("uint"))
        variable.add_annotation("entry_argument", name)
        program.global_variables.append(variable)
        block = A.StructNode(name + "_args", [])
        block.add_annotation("entry_argument", name)
        program.cbuffers.append(block)
    program.global_variables.append(
        A.VariableNode(
            "callback", A.PrimitiveType("uint"), A.IdentifierNode("from_initializer")
        )
    )
    return program


@pytest.mark.parametrize(
    "entries",
    [
        ["left", "right"],
        ("other", "stage", "right"),
        (" left ", "left", "stage"),
        ["left", "unknown"],
        ("missing", "unknown"),
        ("left", None),
        (("right", "stage"), "left"),
        (),
    ],
)
def test_batch_matches_the_intersection_of_individual_artifacts(entries):
    program = _module()
    singletons = [
        declarations.entry_dropped_function_ids(program, name) for name in entries
    ]
    expected = set.intersection(*singletons) if entries else set()
    assert declarations.entry_dropped_function_ids(program, entries) == expected


def test_one_call_graph_keeps_live_overloads_specializations_and_global_references(
    monkeypatch,
):
    program = _module()
    calls = []
    find = declarations._find_dead_functions

    def count(*args, **kwargs):
        calls.append(1)
        return find(*args, **kwargs)

    monkeypatch.setattr(declarations, "_find_dead_functions", count)
    drop = declarations.entry_dropped_function_ids
    with declarations.shared_dead_functions(), declarations.shared_child_lists():
        first = drop(program, ["left", "right"])
        first.clear()
        dropped = drop(program, ("left", "right"))
    assert len(calls) == 1
    # left calls other. The artifact omits that entry but keeps the helper it calls.
    nodes = [
        *program.functions,
        *program.global_variables,
        *program.cbuffers,
        program.stages[A.ShaderStage.COMPUTE].entry_point,
    ]
    assert dropped == {
        id(node)
        for node in nodes
        if node.name in {
            "unused",
            "other",
            "stage",
            "other_args",
            "stage_args",
            "other_data",
            "stage_data",
        }
    }


def test_diagnostics_are_kept_for_every_selected_entry():
    program = parse("""shader K {
            @compute void first() {}
            @compute void second() {}
            @compute void invalid() { Missing item; }
        }""")
    declarations.refuse_undeclared_types(program, "opengl", ["first", "second"])
    for entry in ("invalid", "unknown"):
        with pytest.raises(declarations.UndeclaredTypeError, match="Missing"):
            declarations.refuse_undeclared_types(program, "opengl", ["first", entry])
