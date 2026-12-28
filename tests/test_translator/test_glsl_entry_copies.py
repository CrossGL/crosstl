"""GLSL entry scoping deep-copies only retained declarations and keeps each result private."""

import pytest

from crosstl.translator import parse
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen
from crosstl.translator.codegen.hlsl_entry_arguments import ENTRY_ARGUMENT_ANNOTATION


@pytest.mark.parametrize(
    "entries",
    [
        "@compute void first() {} @compute void second() {}",
        "compute { @stage_entry void first() {} } compute { @stage_entry void second() {} }",
    ],
)
def test_entry_copies_its_unread_argument_and_no_other_declarations(entries):
    program = parse(
        f"shader Split {{ int first_data; int second_data; int unused; {entries} }}"
    )
    copied = []

    class Trace:
        def __init__(self, owner):
            self.owner = owner

        def __deepcopy__(self, memo):
            copied.append(self.owner)
            return Trace(self.owner)

    for index, node in enumerate(program.global_variables):
        owner = ("first", "second", "unused")[index]
        node.add_annotation("trace", Trace(owner))
        if owner != "unused":
            # Both kernels take a buffer of the same name. Neither reads it.
            node.name = "data"
            node.add_annotation(ENTRY_ARGUMENT_ANNOTATION, owner)

    generator = GLSLCodeGen()
    for name in ("first", "second", "first"):
        scoped = generator.entry_scoped_ast(program, name)
        (retained,) = scoped.global_variables
        assert retained.name == "data"
        assert retained.get_annotation(ENTRY_ARGUMENT_ANNOTATION) == name
        retained.name = "renamed"
        retained.var_type.name = "uint"
        retained.annotations.clear()
    assert copied == ["first", "second", "first"]
    assert [node.name for node in program.global_variables] == [
        "data",
        "data",
        "unused",
    ]
    assert all(node.var_type.name == "int" for node in program.global_variables)


def test_scoped_stage_pruning_and_rewrites_do_not_change_the_source():
    program = parse("""shader Split {
        int scale = 2;
        int twice(int x) { return x * scale; }
        compute {
            int used;
            int dropped;
            @stage_entry void first() { used = twice(1); }
        }
        compute { @stage_entry void second() {} }
    }""")
    generator = GLSLCodeGen()
    first = generator.entry_scoped_ast(program, "first")
    (stage,) = first.stages.values()
    assert [item.name for item in stage.local_variables] == ["used"]
    stage.local_variables[0].name = "changed"
    stage.entry_point.body.statements.clear()
    first.functions[0].name = "changed"
    first.global_variables[0].name = "changed"

    again = generator.entry_scoped_ast(program, "first")
    (stage,) = again.stages.values()
    assert [item.name for item in stage.local_variables] == ["used"]
    assert stage.entry_point.body.statements
    assert [function.name for function in again.functions] == ["twice"]
    assert [node.name for node in again.global_variables] == ["scale"]
    source, other = program.stages.values()
    assert [item.name for item in source.local_variables] == ["used", "dropped"]
    assert other.entry_point.name == "second"
