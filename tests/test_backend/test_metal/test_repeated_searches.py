"""Work that large Metal programs used to repeat, counted instead of timed."""

from types import SimpleNamespace

import crosstl
from crosstl.backend.Metal.crossgl_codegen.struct_methods import MetalStructMethodMixin
from crosstl.backend.Metal.preprocessor import MetalPreprocessor
from crosstl.translator.codegen.mentioned_words import mentioned_words
from crosstl.translator.codegen.metal_codegen import MetalCodeGen


def _binding(position, start, end):
    return SimpleNamespace(
        declaration_position=position, scope_start=start, scope_end=end
    )


def test_the_innermost_alias_is_found_from_the_end():
    outer, first, second = (
        _binding(0, 0, 90),
        _binding(10, 10, 20),
        _binding(30, 30, 40),
    )
    aliases = {"T": [outer, first, second]}
    resolve = MetalPreprocessor._resolve_type_alias_binding_at
    assert resolve(aliases, "T", 15) is first
    assert resolve(aliases, "T", 25) is outer
    assert resolve(aliases, "T", 35) is second
    assert resolve(aliases, "T", 95) is None
    assert resolve(aliases, "U", 15) is None


def test_the_first_of_several_bindings_at_one_declaration_counts():
    first, second = _binding(10, 10, 20), _binding(10, 10, 20)
    resolve = MetalPreprocessor._resolve_type_alias_binding_at
    assert resolve({"T": [first, second]}, "T", 15) is first


def test_reachability_walks_each_function_once():
    walked = []

    class Converter(MetalStructMethodMixin):
        def iter_runtime_ast_nodes(self, function):
            walked.append(function.name)
            return iter(function.body)

    def function(name, *called, qualifier=None):
        body = [SimpleNamespace(name=callee) for callee in called]
        return SimpleNamespace(name=name, body=body, qualifier=qualifier)

    run = function("run", "used", qualifier="kernel")
    used, unused = function("used"), function("unused")
    converter = Converter.__new__(Converter)
    converter.runtime_names_by_function = {}
    converter.user_function_overloads_by_name = {
        item.name: [item] for item in (run, used, unused)
    }
    for _call in range(5):
        assert converter.function_is_reachable(used)
        assert not converter.function_is_reachable(unused)
    assert sorted(walked) == ["run", "used"]


def test_a_block_is_searched_only_for_names_it_has(tmp_path, monkeypatch):
    lines = "\n".join(f"    float v{n} = {n}.0; o[{n}] = 1;" for n in range(40))
    path = tmp_path / "kernel.metal"
    path.write_text(
        "#include <metal_stdlib>\nusing namespace metal;\n"
        f"kernel void run(device float* o [[buffer(0)]]) {{\n{lines}\n}}\n",
        encoding="utf-8",
    )
    searched = []
    original = MetalCodeGen.node_uses_identifier

    def counted(self, node, name):
        searched.append(name)
        return original(self, node, name)

    monkeypatch.setattr(MetalCodeGen, "node_uses_identifier", counted)
    text = crosstl.translate(str(path), "metal", format_output=False)
    assert "v39" in text
    assert searched.count("v0") < 40


def test_words_of_a_tree():
    tree = SimpleNamespace(
        name="alpha", args=[SimpleNamespace(name="beta", parent="gamma")], text="a.b(c)"
    )
    assert mentioned_words(tree) == {"alpha", "beta", "a", "b", "c"}
