"""A batch shares a compute helper index but still scopes and copies every entry."""

import pickle

import pytest

from crosstl import _crosstl, translate, translate_artifacts
from crosstl.translator import parse
from crosstl.translator.codegen import glsl_compute_entries as batch
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen
from crosstl.translator.codegen.opengl_values import OpenGLEntryPointSelectionError

from .test_translation_artifacts import _source


def _module():
    program = parse("""shader K {
        int from_global() { return 3; }
        int bias = from_global();
        void primary() {}
        int pick(int x) { return x + bias; }
        void specialized() {}
        float pick(float x) { return x; }
        void unrelated() {}
        int from_stage() { return 7; }
        compute { @stage_entry void first() { int x = pick(1); primary(); } }
        compute {
            int stage_bias = from_stage();
            @stage_entry void second() { int y = stage_bias; unrelated(); }
        }
    }""")
    functions = {function.name: function for function in program.functions}
    functions["specialized"].add_annotation(
        "explicit_specialization", ("primary", ["int"])
    )
    return program


def test_compute_views_keep_indirect_references_and_declaration_order():
    program = _module()
    generator = GLSLCodeGen()
    lookup = batch.compute_entries(generator, program)
    program, lookup = pickle.loads(pickle.dumps((program, lookup)))
    first, second = program.stages.values()
    for name, expected, stage in [
        ("first", ["from_global", "primary", "pick", "specialized", "pick"], first),
        ("second", ["unrelated", "from_stage"], second),
    ]:
        view = lookup.view(program, name, generator)
        assert list(view.stages.values()) == [stage]
        assert [f.name for f in view.functions] == expected
        scoped = generator.entry_scoped_ast(view, name)
        scoped.functions[0].name = "changed"
        next(scoped.stages.values()).entry_point.body.statements.clear()
        assert view.functions[0].name == expected[0]
        assert stage.entry_point.body.statements
    assert lookup.view(program, "unknown", generator) is program
    with pytest.raises(OpenGLEntryPointSelectionError) as caught:
        generator.entry_scoped_ast(program, "unknown")
    assert caught.value.available_entry_points == ("first", "second")


@pytest.mark.parametrize("exception", ["local", "qualified", "duplicate", "graphics"])
def test_only_independent_compute_stages_share_an_index(exception):
    program = _module()
    first, second = program.stages.values()
    if exception == "local":
        second.local_functions.append(program.functions.pop())
    elif exception == "qualified":
        program.functions[0].qualifiers = ["compute"]
    elif exception == "duplicate":
        second.entry_point.name = first.entry_point.name
    else:
        program.stages["fragment"] = second
    assert batch.compute_entries(GLSLCodeGen(), program) is None


def test_custom_generator_controls_its_own_entry_selection():
    class Custom(GLSLCodeGen):
        pass

    assert batch.compute_entries(Custom(), _module()) is None


def test_index_stays_with_its_original_program():
    original = _module()
    target = _crosstl._TargetProgram("opengl", "opengl", program=original)
    target.compute_entries = batch.compute_entries(GLSLCodeGen(), original)
    replacement = parse("""shader Retry {
        compute { @stage_entry void first() {} }
    }""")
    expected = _crosstl._generate_for_target(
        _crosstl._TargetProgram("opengl", "opengl", program=replacement), "first"
    )
    assert _crosstl._generate_for_target(target, "first", replacement)[0] == expected[0]


@pytest.mark.parametrize("workers", [1, 2])
def test_multi_entry_output_matches_separate_translations(
    tmp_path, monkeypatch, workers
):
    path = _source(
        tmp_path,
        """
        #include <metal_stdlib>
        using namespace metal;
        uint bump(uint x) { return x + 3u; }
        uint twice(uint x) { return 2u * bump(x); }
        kernel void plus(device uint* data [[buffer(0)]]) { data[0] = bump(data[0]); }
        kernel void scaled(device uint* data [[buffer(1)]]) { data[0] = twice(data[0]); }
    """,
    )
    expected = {
        name: translate(path, "glsl", entry_point=name, format_output=False)
        for name in ("plus", "scaled")
    }
    calls = []
    find = batch.functions_by_called_name

    def count(functions):
        calls.append(len(functions))
        return find(functions)

    monkeypatch.setattr(batch, "functions_by_called_name", count)
    actual = translate_artifacts(path, "glsl", format_output=False, max_workers=workers)
    assert {item.entry_point: item.code for item in actual} == expected
    assert len(calls) == 1


def test_compute_functions_share_their_helper_index_in_declaration_order():
    program = parse("""shader K {
        int seed() { return 7; }
        int n = seed();
        int pick(int x) { return n + x; }
        @compute void first() { int y = pick(4); primary(); }
        int pick(float x) { return int(x); }
        void primary() {}
        void specialized() {}
        @compute void second() { unused(); }
        void unused() {}
    }""")
    program.functions[5].add_annotation("explicit_specialization", ("primary", ["int"]))
    generator = GLSLCodeGen()
    index = batch.compute_entries(generator, program)
    assert index is not None
    program, index = pickle.loads(pickle.dumps((program, index)))
    for name, expected in [
        ("first", ["seed", "pick", "first", "pick", "primary", "specialized"]),
        ("second", ["second", "unused"]),
    ]:
        view = index.view(program, name, generator)
        assert [f.name for f in view.functions] == expected
        assert not view.stages
        selected = generator.entry_scoped_ast(view, name)
        ordinary = generator.entry_scoped_ast(program, name)
        assert [f.name for f in selected.functions] == [
            f.name for f in ordinary.functions
        ]
        selected.functions[0].name = "changed"
        assert view.functions[0].name == expected[0]
    assert index.view(program, "absent", generator) is program


@pytest.mark.parametrize(
    "extra",
    [
        "@compute void first() {}",
        "@fragment void other() {}",
        "int first(int n) { return n; }",
    ],
)
def test_ambiguous_or_mixed_functions_keep_full_selection(extra):
    program = parse(
        "shader K { @compute void first() {} @compute void next() {} " + extra + " }"
    )
    assert batch.compute_entries(GLSLCodeGen(), program) is None


def test_qualified_entry_is_not_a_specialization_in_a_shared_index():
    program = parse("shader K { @compute void first() {} @compute void next() {} }")
    program.functions[0].add_annotation("explicit_specialization", ("primary", ["int"]))
    assert batch.compute_entries(GLSLCodeGen(), program) is None


def test_no_other_entry_is_walked_when_every_function_is_a_kernel(monkeypatch):
    program = parse("shader K { @compute void first() {} @compute void next() {} }")
    generator = GLSLCodeGen()
    index = batch.compute_entries(generator, program)

    def unexpected_walk(*args, **kwargs):
        pytest.fail("a helper-free entry has no shared call graph to traverse")

    monkeypatch.setattr(batch, "entry_function_names", unexpected_walk)
    assert index.view(program, "next", generator).functions == [program.functions[1]]
    assert len(program.functions) == 2
