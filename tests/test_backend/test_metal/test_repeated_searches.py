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


def test_free_and_conversion_operators_share_the_name_scan():
    from crosstl.backend.Metal.MetalCrossGLCodeGen import MetalToCrossGLConverter

    class Overloads(dict):
        scans = 0

        def __iter__(self):
            self.scans += 1
            return super().__iter__()

        def items(self):
            self.scans += 1
            return super().items()

    def conversion(result):
        value = SimpleNamespace(vtype="Scale", qualifiers=["const", "thread"])
        return SimpleNamespace(
            name=f"Scale__operator_{result}", return_type=result, params=[value]
        )

    converter = MetalToCrossGLConverter()
    converter.struct_member_types = {"Scale": {}, "Scale2": {}}
    first, second = conversion("float"), conversion("half")
    add = SimpleNamespace(params=["a", "b"])
    overloads = Overloads(
        {
            first.name: [first],
            "unrelated": [],
            converter.metal_free_operator_helper_prefix + "add__Scale": [add],
        }
    )
    converter.user_function_overloads_by_name = overloads
    candidates = converter.metal_lowered_readonly_scalar_conversions
    assert converter.metal_free_operator_candidates("+", 2) == [add]
    assert candidates("Scale") == [(first, "float")]
    assert candidates("Scale2") == []
    assert overloads.scans == 1

    # Only the names are stable. New overloads and their qualifiers must be seen.
    later = conversion("float")
    overloads[first.name].append(later)
    assert candidates("Scale") == [(first, "float"), (later, "float")]
    later.params[0].qualifiers.remove("const")
    assert candidates("Scale") == [(first, "float")]
    assert overloads.scans == 1

    overloads[second.name] = [second]
    assert candidates("Scale") == [(first, "float"), (second, "half")]
    assert overloads.scans == 2
    replacement = Overloads(reversed(list(dict.items(overloads))))
    converter.user_function_overloads_by_name = replacement
    assert candidates("Scale") == [(second, "half"), (first, "float")]
    assert replacement.scans == 1
