"""A batch shares a compute helper index but still scopes and copies every entry."""

import pickle
from copy import deepcopy

import pytest

from crosstl import _crosstl, translate, translate_artifacts, translate_entries
from crosstl.translator import entry_names, parse
from crosstl.translator.codegen import compute_entries as batch
from crosstl.translator.codegen.directx_codegen import HLSLCodeGen
from crosstl.translator.codegen.directx_values import DirectXEntryPointSelectionError
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen
from crosstl.translator.codegen.opengl_values import OpenGLEntryPointSelectionError

from .test_translation_artifacts import _source


@pytest.fixture(params=[GLSLCodeGen, HLSLCodeGen])
def generator(request):
    return request.param()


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


def test_compute_views_keep_indirect_references_and_declaration_order(generator):
    program = _module()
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
    missing = (
        DirectXEntryPointSelectionError
        if isinstance(generator, HLSLCodeGen)
        else OpenGLEntryPointSelectionError
    )
    with pytest.raises(missing) as caught:
        generator.entry_scoped_ast(program, "unknown")
    assert caught.value.available_entry_points == ("first", "second")


@pytest.mark.parametrize("exception", ["local", "qualified", "duplicate", "graphics"])
def test_only_independent_compute_stages_share_an_index(generator, exception):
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
    assert batch.compute_entries(generator, program) is None


def test_custom_generator_controls_its_own_entry_selection(generator):
    class Custom(type(generator)):
        pass

    assert batch.compute_entries(Custom(), _module()) is None


@pytest.mark.parametrize(
    "backend,codegen", [("opengl", GLSLCodeGen), ("directx", HLSLCodeGen)]
)
def test_index_stays_with_its_original_program(backend, codegen):
    original = _module()
    target = _crosstl._TargetProgram(backend, backend, program=original)
    target.compute_entries = batch.compute_entries(codegen(), original)
    replacement = parse("""shader Retry {
        compute { @stage_entry void first() {} }
    }""")
    expected = _crosstl._generate_for_target(
        _crosstl._TargetProgram(backend, backend, program=replacement), "first"
    )
    assert _crosstl._generate_for_target(target, "first", replacement)[0] == expected[0]


@pytest.mark.parametrize(
    "backend,workers", [("glsl", 1), ("glsl", 2), ("hlsl", 1), ("hlsl", 2)]
)
def test_multi_entry_output_matches_separate_translations(
    tmp_path, monkeypatch, backend, workers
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
        name: translate(path, backend, entry_point=name, format_output=False)
        for name in ("plus", "scaled")
    }
    calls = []
    find = batch.functions_by_called_name

    def count(functions):
        calls.append(len(functions))
        return find(functions)

    monkeypatch.setattr(batch, "functions_by_called_name", count)
    if backend == "glsl":
        actual = translate_artifacts(
            path, backend, format_output=False, max_workers=workers
        )
        assert {item.entry_point: item.code for item in actual} == expected
    else:
        # DirectX keeps a combined artifact unless the caller selects names.
        combined = translate_artifacts(path, backend, format_output=False)
        assert [item.entry_point for item in combined] == [None]
        assert not calls
        assert (
            translate_entries(
                path, backend, list(expected), format_output=False, max_workers=workers
            )
            == expected
        )
    assert len(calls) == 1


def test_reference_cycles_do_not_change_the_selected_functions(generator):
    program = parse("""shader K {
        int left(int i) { return right(i); }
        int right(int i) { return left(i); }
        int unused() { return unused(); }
        @compute void first() { int n = left(0); first(); }
        @compute void second() {}
    }""")
    index = batch.compute_entries(generator, program)
    for name, names in [("first", ["left", "right", "first"]), ("second", ["second"])]:
        view = index.view(program, name, generator)
        for source in (view, program):
            scoped = generator.entry_scoped_ast(source, name)
            assert [f.name for f in scoped.functions] == names


def test_directx_batch_preserves_undeclared_function_diagnostic(tmp_path, monkeypatch):
    from crosstl.translator.semantics import UndeclaredFunctionError

    path = _source(
        tmp_path,
        """
        #include <metal_stdlib>
        using namespace metal;
        uint broken(uint x) { return missing(x); }
        kernel void plus(device uint* data [[buffer(0)]]) { data[0] += 1u; }
        kernel void scaled(device uint* data [[buffer(1)]]) { data[0] = broken(data[0]); }
    """,
    )

    def refused():
        with pytest.raises(UndeclaredFunctionError, match="missing") as caught:
            translate_entries(path, "hlsl", ["plus", "scaled"], format_output=False)
        return str(caught.value)

    diagnostic = refused()
    monkeypatch.setattr(batch, "compute_entries", lambda *args: None)
    assert refused() == diagnostic


def test_compute_functions_share_their_helper_index_in_declaration_order(generator):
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
def test_ambiguous_or_mixed_functions_keep_full_selection(generator, extra):
    program = parse(
        "shader K { @compute void first() {} @compute void next() {} " + extra + " }"
    )
    assert batch.compute_entries(generator, program) is None


def test_qualified_entry_is_not_a_specialization_in_a_shared_index(generator):
    program = parse("shader K { @compute void first() {} @compute void next() {} }")
    program.functions[0].add_annotation("explicit_specialization", ("primary", ["int"]))
    assert batch.compute_entries(generator, program) is None


def test_no_other_entry_is_walked_when_every_function_is_a_kernel(
    generator, monkeypatch
):
    program = parse("shader K { @compute void first() {} @compute void next() {} }")
    index = batch.compute_entries(generator, program)

    def unexpected_walk(*args, **kwargs):
        pytest.fail("a helper-free entry has no shared call graph to traverse")

    monkeypatch.setattr(batch, "entry_function_names", unexpected_walk)
    assert index.view(program, "next", generator).functions == [program.functions[1]]
    assert len(program.functions) == 2


@pytest.mark.parametrize("stages", [True, False])
@pytest.mark.parametrize(
    "backend, normalized", [("glsl", "opengl"), ("hlsl", "directx")]
)
def test_source_names_belong_to_one_compute_index(
    monkeypatch, stages, backend, normalized
):
    bodies = (
        "void first() { int value = inc(41); }",
        "void second() { int answer = inc(19); }",
    )
    entries = "".join(
        f"compute {{ @stage_entry {body} }}" if stages else f"@compute {body}"
        for body in bodies
    )
    program = parse("shader K { int inc(int x) { return x + 1; }" + entries + "}")
    generator = _crosstl.get_codegen(backend)
    target = _crosstl._TargetProgram(backend, normalized, program)
    target.compute_entries = batch.compute_entries(generator, program)
    assert target.compute_entries is not None

    find = entry_names._entries

    def scoped_only(tree):
        assert (
            tree is not program
        ), "an ordinary lookup should only scan the selected entry"
        return find(tree)

    monkeypatch.setattr(entry_names, "_entries", scoped_only)
    first, _ = _crosstl._generate_for_target(target, " first ")
    second, _ = _crosstl._generate_for_target(target, "second")
    assert "inc(41)" in first and "inc(19)" in second

    # A word-view fallback can be a different import, with a source name
    # that takes precedence over another entry's generated name.
    alternate = deepcopy(program)
    renamed = (
        list(alternate.stages.values())[-1].entry_point
        if stages
        else alternate.functions[-1]
    )
    renamed.add_annotation(entry_names.SOURCE_NAME, "first")
    fallback, _ = _crosstl._generate_for_target(target, "first", alternate)
    assert fallback == second
    target.program = alternate
    target.compute_entries = batch.compute_entries(generator, alternate)
    target = pickle.loads(pickle.dumps(target))
    aliased, _ = _crosstl._generate_for_target(target, "first")
    assert aliased == second


@pytest.mark.parametrize("backend", ["glsl", "hlsl"])
def test_a_batch_subset_can_select_a_source_name_hidden_by_a_type(tmp_path, backend):
    path = _source(
        tmp_path,
        """
        shader K {
            struct scale { int value; }
            int inc(int x) { return x + 1; }
            compute { @stage_entry void first() { int a = inc(41); } }
            compute { @stage_entry("scale") void second() { int b = inc(19); } }
            compute { @stage_entry void third() { int c = inc(28); } }
        }""",
        "picks.cgl",
    )
    names = ["third", "scale"]
    actual = translate_entries(path, backend, names, format_output=False)
    assert list(actual) == names
    assert "inc(28)" in actual["third"]
    assert "inc(19)" in actual["scale"]
    assert actual == {
        name: translate(path, backend, entry_point=name, format_output=False)
        for name in names
    }
