"""The words read before the first pass, which decide whether the passes for a construct run at all."""

import pytest

import crosstl
from crosstl.translator import semantics
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.semantics import (
    RuleReport,
    descriptor_heaps,
    metal_argument_buffers,
)
from crosstl.translator.semantics.passes import constants, expressions, names, types
from crosstl.translator.semantics.program_words import (
    ATOMIC_WORDS,
    TEXTURE_WORDS,
    WAVE_WORDS,
    program_words,
)


def _words(body, globals_="", stage="compute"):
    source = f"""
    shader words {{
        {globals_}
        {stage} {{
            layout(local_size_x = 4) in;
            void main() {{ {body} }}
        }}
    }}
    """
    return program_words(Parser(Lexer(source).tokens).parse())


BUFFER = "RWStructuredBuffer<uint> values @binding(0);"


@pytest.mark.parametrize(
    "body, declared, parts",
    [
        ("values[0] = WaveActiveSum(values[1]);", BUFFER, WAVE_WORDS),
        ("values[0] = gl_SubgroupSize;", BUFFER, WAVE_WORDS),
        ("atomicAdd(values[0], 1u);", BUFFER, ATOMIC_WORDS),
        (
            "values[0] = uint(textureLod(image0, sampler0, vec2(0.5), 0.0).x);",
            BUFFER + "sampler2D image0 @binding(1); sampler sampler0 @binding(2);",
            TEXTURE_WORDS,
        ),
    ],
)
def test_a_used_construct_is_among_the_words(body, declared, parts):
    assert _words(body, declared).any_containing(*parts)


def test_a_program_without_these_constructs_names_none():
    words = _words("values[0] = values[1] + 2u;", BUFFER)
    for parts in (WAVE_WORDS, ATOMIC_WORDS, TEXTURE_WORDS):
        assert not words.any_containing(*parts)


def test_names_stages_and_types_are_words():
    words = _words("uint total = values[0]; values[1] = total;", BUFFER)
    assert words.any_of({"total"})
    assert words.any_of({"RWStructuredBuffer"})
    assert words.any_of({"compute"})
    assert not words.any_of({"tot", "node"})


def test_every_pass_runs_when_the_words_were_not_read():
    report = RuleReport(source="metal", target="wgsl")
    assert report.may_use({"anything"})
    assert report.may_use_part("anything")


def test_absent_constructs_skip_their_walks_only_with_an_inventory(monkeypatch):
    source = """
    shader Ordinary {
        compute {
            layout(local_size_x = 1) in;
            RWStructuredBuffer<uint> values @binding(0);
            void main() { values[0] = values[1] + 2u; }
        }
    }
    """
    walks = {
        names: (
            "lower_double_math_constants",
            "write_character_literals",
            "write_text_arguments",
            "lower_metal_half_unpacks",
            "lower_render_target_samples",
            "declare_switch_locals_first",
            "lower_cooperative_vectors",
            "pass_launch_sized_memory",
        ),
        descriptor_heaps: ("_heap_elements",),
        constants: (
            "lower_predefined_constants",
            "resolve_type_aliases",
            "write_squared_lengths",
            "hoist_static_locals",
        ),
        metal_argument_buffers: ("refuse_metal_runtime_types",),
        types: ("lower_match_values",),
        expressions: (
            "lower_metal_math_spellings",
            "lower_packed_functions",
            "lower_powi_calls",
            "lower_float_relations",
            "lower_boolean_reductions",
        ),
    }
    visited = set()
    for group, names_in_group in walks.items():
        for name in names_in_group:
            monkeypatch.setattr(group, name, lambda *args, key=name: visited.add(key))

    def translate():
        program = Parser(Lexer(source).tokens).parse()
        semantics.apply_rule_carrying(program, "cgl", "directx")

    translate()
    assert not visited
    monkeypatch.setattr(semantics, "program_words", lambda program: None)
    translate()
    assert visited == {name for group in walks.values() for name in group}


def test_a_reserved_powi_name_is_checked_even_without_a_call():
    from crosstl.translator.semantics.powi_helpers import PowiUnsupportedError

    program = Parser(
        Lexer("shader S { int cgl_rule_powi_custom() { return 1; } }").tokens
    ).parse()
    with pytest.raises(PowiUnsupportedError, match="reserved"):
        semantics.apply_rule_carrying(program, "cgl", "metal")


@pytest.mark.parametrize(
    "source",
    [
        """shader S {
            struct Pair { vec2 v; }
            bool equal(Pair a, Pair b) { return a == b; }
        }""",
        """shader S {
            bool equal(mat2 a, mat2 b) { return a == b; }
        }""",
    ],
)
def test_comparisons_can_introduce_boolean_reductions(monkeypatch, source):
    program = Parser(Lexer(source).tokens).parse()
    assert not program_words(program).any_of({"any", "all"})
    original = expressions.lower_boolean_reductions
    introduced = []

    def record(program, target):
        introduced.append(program_words(program).any_of({"any", "all"}))
        return original(program, target)

    monkeypatch.setattr(expressions, "lower_boolean_reductions", record)
    semantics.apply_rule_carrying(program, "cgl", "metal")
    assert introduced == [True]


@pytest.mark.parametrize("target", ["directx", "opengl"])
def test_exported_opencl_math_can_acquire_a_shorter_name_between_passes(
    tmp_path, target
):
    source = tmp_path / "math.cl"
    source.write_text("""
        __kernel void power(__global float* values) {
            values[0] = half_powr(values[0], values[1]) + native_exp10(values[2]);
        }
    """)
    hub = source.with_suffix(".cgl")
    hub.write_text(crosstl.translate(source, backend="cgl", format_output=False))
    assert "half_powr(" in hub.read_text() and "native_exp10(" in hub.read_text()
    text = crosstl.translate(hub, backend=target, format_output=False)
    assert "pow(" in text and "exp2(" in text
    assert "powr(" not in text and "exp10(" not in text


@pytest.mark.parametrize(
    "body, word",
    [
        ("switch (values[0]) { case 0: break; }", "SwitchNode"),
        ("values[0] = GetRenderTargetSampleCount();", "GetRenderTargetSampleCount"),
        ("values[0] = get_num_samples();", "get_num_samples"),
        ("uint i = ResourceDescriptorHeap[0];", "ResourceDescriptorHeap"),
        ("uint i = SamplerDescriptorHeap[0];", "SamplerDescriptorHeap"),
    ],
)
def test_names_and_switches_are_visible_before_lowering(body, word):
    assert _words(body, BUFFER).any_of((word,))


@pytest.mark.parametrize("body", ["CoopVec<float, 4> a;", "coopVecLoad(values, 0);"])
def test_cooperative_vector_types_and_calls_have_a_common_prefix(body):
    assert _words(body, BUFFER).any_containing("coopvec")


def test_no_heap_still_indexes_resource_locals(monkeypatch):
    program = Parser(Lexer("shader A { compute { void main() {} } }").tokens).parse()
    seen = []
    monkeypatch.setattr(
        descriptor_heaps,
        "index_resource_locals",
        lambda *args: seen.append(args),
    )
    descriptor_heaps.lower_descriptor_heaps(program, "opengl", may_use_heaps=False)
    assert seen == [(program, "opengl", frozenset())]


@pytest.mark.parametrize("scope", ["global", "stage", "block"])
def test_first_word_scan_finds_type_alias_declarations(scope, monkeypatch):
    alias = "typedef uint index_type;"
    source = f"""
    shader aliases {{
        {alias if scope == 'global' else ''}
        compute {{
            layout(local_size_x = 1) in;
            buffer uint* values;
            {alias if scope == 'stage' else ''}
            void main() {{
                {alias if scope == 'block' else ''}
                index_type x = values[0];
                values[1] = x;
            }}
        }}
    }}
    """
    shader = Parser(Lexer(source).tokens).parse()
    resolved = []
    original = constants.resolve_type_aliases

    def count(program, target):
        dropped = original(program, target)
        resolved.append(dropped)
        return dropped

    monkeypatch.setattr(constants, "resolve_type_aliases", count)
    semantics.apply_rule_carrying(shader, "cgl", "directx")
    assert resolved == [1]
