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


def test_qualified_entry_walks_each_declaration_once(monkeypatch):
    from crosstl.translator.codegen import opengl_program_options

    def no_shadowed_reads(*_args):
        pytest.fail("no referenced name shadows a declaration")

    monkeypatch.setattr(opengl_program_options, "FreeReads", no_shadowed_reads)
    program = parse("""shader Split {
        int scale = 2;
        int factor = scale;
        int unused;
        int twice(int x) { return x * factor; }
        @compute void first() { int unused = twice(1); }
        @compute void second() {}
    }""")
    generator = GLSLCodeGen()
    visited = []
    reached = []
    nodes = generator.entry_ast_nodes
    names = generator.entry_reachable_function_names

    def track_nodes(node):
        visited.append(node)
        return nodes(node)

    def track_names(ast, entry):
        reached.append(entry)
        return names(ast, entry)

    monkeypatch.setattr(generator, "entry_ast_nodes", track_nodes)
    monkeypatch.setattr(generator, "entry_reachable_function_names", track_names)
    scoped = generator.entry_scoped_ast(program, "first")
    assert [f.name for f in scoped.functions] == ["twice", "first"]
    assert [v.name for v in scoped.global_variables] == ["scale", "factor"]
    assert [entry.name for entry in reached] == ["first"]
    for node in [*program.functions[:2], *program.global_variables[:2]]:
        assert sum(root is node for root in visited) == 1
    assert all(f.body not in visited for f in program.functions)


def test_structure_search_stops_once_every_structure_is_reached(monkeypatch):
    from crosstl.translator.codegen import entry_selection

    program = parse("""shader Split {
        struct Point { int x; }
        struct Sample { Point point; }
        Sample data;
        @compute void first() { data.point.x = 1; }
    }""")
    structures = entry_selection.MentionedStructures(program.structs)
    reached = structures.add(program.global_variables)
    assert [node.name for node in reached] == ["Sample", "Point"]

    def unexpected(_root):
        pytest.fail("all candidate structures already reached")

    monkeypatch.setattr(entry_selection, "_words", unexpected)
    assert structures.add(program.functions) == []
    assert entry_selection.MentionedStructures([]).add(program) == []


def test_type_references_ignore_local_value_shadowing():
    program = parse("""shader Split {
        typedef int Base;
        typedef Base Count;
        int localName;
        @compute void first() {
            Count copy = 0;
            int Count = 1;
            int localName = Count + copy;
        }
    }""")
    scoped = GLSLCodeGen().entry_scoped_ast(program, "first")
    assert [node.name for node in scoped.global_variables] == ["Base", "Count"]


def test_each_stage_keeps_its_own_arrays_and_nested_structure_dependencies():
    program = parse("""shader Split {
        struct Point { uint x; }
        struct Sample { Point point; }
        struct Other { uint y; }
        buffer Sample* samples;
        buffer Other* others;
        uint sampleX() { return samples[0].point.x; }
        compute {
            buffer uint* firstOut;
            @stage_entry void first() { firstOut[0] = sampleX(); }
        }
        compute {
            buffer uint* secondOut;
            @stage_entry void second() { secondOut[0] = others[0].y; }
        }
    }""")
    generator = GLSLCodeGen()
    for name, source, types in [
        ("first", "samples", ["Point", "Sample"]),
        ("second", "others", ["Other"]),
        ("first", "samples", ["Point", "Sample"]),
    ]:
        scoped = generator.entry_scoped_ast(program, name)
        assert [node.name for node in scoped.structs] == types
        assert [node.name for node in scoped.global_variables] == [source]
        (stage,) = scoped.stages.values()
        assert [node.name for node in stage.local_variables] == [name + "Out"]


_SHADOWS = """shader Shadow {
    RWStructuredBuffer<int> results @set(0) @binding(0);
    RWStructuredBuffer<int> gain @set(0) @binding(1);
    int helper(int value) {
        int copy = 0;
        if (value > 0) { int gain = value + 1; copy = gain; }
        return copy + gain[1];
    }
    int argument(int gain) { return gain + 6; }
    @compute void nested() {
        int copy = gain[1];
        if (copy > 0) { int gain = copy + 2; copy += gain; }
        results[2] = 10 * copy + gain[1];
    }
    @compute void later() {
        int copy = gain[1];
        int gain = copy + 2;
        results[2] = 10 * copy + gain;
    }
    @compute void initializer() { int gain = gain[1] + 2; results[2] = gain; }
    @compute void looped() {
        for (int gain = 0; gain < 3; ++gain) { results[2] += gain; }
        results[2] += gain[1];
    }
    @compute void called() { results[2] = helper(results[1]); }
    @compute void localOnly() { int gain = results[1]; results[2] = gain + 6; }
    @compute void argumentOnly() { results[2] = argument(results[1]); }
    @compute void bindingOnly() { for gain in 0..3 { results[2] += gain; } }
}"""


def test_entry_selection_separates_bindings_in_each_function():
    program = parse(_SHADOWS)
    generator = GLSLCodeGen()
    for name in (
        "nested",
        "localOnly",
        "later",
        "initializer",
        "looped",
        "argumentOnly",
        "bindingOnly",
        "called",
        "localOnly",
    ):
        scoped = generator.entry_scoped_ast(program, name)
        expected = ["results"]
        if name not in {"localOnly", "argumentOnly", "bindingOnly"}:
            expected.append("gain")
        assert [v.name for v in scoped.global_variables] == expected


@pytest.mark.parametrize(
    "entry, expected",
    [
        ("nested", 125),
        ("later", 57),
        ("initializer", 7),
        ("looped", 8),
        ("called", 11),
    ],
)
def test_selected_entry_reads_the_visible_gain(tmp_path, entry, expected):
    from tests.kernel_value_helpers import run_code

    code = GLSLCodeGen().generate_entry(parse(_SHADOWS), entry)
    gain = [227, 5, -91]
    output, unchanged = run_code(
        tmp_path, "glsl", code, [("i", [-81, 5, 0, 91]), ("i", gain)], 1
    )
    assert output == [-81, 5, expected, 91]
    assert unchanged == gain
