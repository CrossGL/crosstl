"""Collecting the types and call sites of generic helpers only in programs that declare them."""

import pytest

import crosstl
from crosstl.translator.codegen import generic_function_utils as generics
from crosstl.translator.codegen.SPIRV_codegen import VulkanSPIRVCodeGen
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.semantics.hub_types import iter_functions

SOURCE = """
shader Sample {
    struct Pair { float x; float y; };
    GENERIC
    float twice(float x) { return x + x; }
    compute {
        layout(local_size_x = 1) in;
        buffer float* values;
        void main() { values[0] = twice(values[1]); }
    }
}
"""


@pytest.mark.parametrize("target", ["cuda", "hip", "mojo", "slang", "vulkan"])
def test_ordinary_functions_need_no_generic_type_search(monkeypatch, tmp_path, target):
    def unexpected_walk(*args):
        pytest.fail("collected explicit type arguments without a generic definition")

    monkeypatch.setattr(generics, "declared_type_names", unexpected_walk)
    source = tmp_path / "sample.cgl"
    source.write_text(SOURCE.replace("GENERIC", ""))
    assert crosstl.translate(source, backend=target, format_output=False)


def test_reuse_rebuilds_type_names_and_checks_generated_bodies(monkeypatch):
    generator = VulkanSPIRVCodeGen()

    def prepare(declaration, **options):
        source = SOURCE.replace("GENERIC", declaration)
        if declaration:
            source = source.replace("x + x", "choose<float>(x) + x")
        ast = Parser(Lexer(source).tokens).parse()
        generics.prepare_generic_function_specializations(
            generator, list(iter_functions(ast)), ast=ast, **options
        )
        assert "twice" in generator.concrete_function_names
        return ast

    declaration = "generic<T> T choose(T x) { return x; }"
    first = prepare(declaration)
    assert "Pair" in generator.declared_type_names
    (specialized,) = generator.generic_function_specializations.values()
    assert generics.generic_call_roots(generator, first)[-1] is specialized

    ordinary = prepare("")
    assert not generator.declared_type_names
    assert not generator.generic_function_specializations
    with monkeypatch.context() as patch:

        def unexpected_walk(*args):
            pytest.fail("searched for generic calls without a generic definition")

        patch.setattr(generics, "iter_function_nodes", unexpected_walk)
        assert not generics.generic_call_roots(generator, ordinary)

    last = prepare(declaration)
    assert "Pair" in generator.declared_type_names
    (fresh,) = generator.generic_function_specializations.values()
    assert fresh is not specialized
    assert generics.generic_call_roots(generator, last) == (
        *generics.iter_function_nodes(last),
        fresh,
    )
    prepare("", declared_types={"Extern"})
    assert generator.declared_type_names == {"Extern"}
