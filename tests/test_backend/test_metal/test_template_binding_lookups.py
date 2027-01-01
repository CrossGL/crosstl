"""Keep explicit template lookups proportional to the referenced names."""

import pytest

from crosstl.backend.Metal.integral_binding_visibility import IntegralBindingTable
from crosstl.backend.Metal.preprocessing.support import (
    MetalTemplateSpecializationError,
    _MetalIntegralConstantBinding,
    _MetalTypeAliasBinding,
)
from crosstl.backend.Metal.preprocessor import MetalPreprocessor


class _Lookups(IntegralBindingTable):
    def visible_at(self, position, names=None):
        assert names is not None, "A template use requested every local declaration"
        return super().visible_at(position, names)


def _use(monkeypatch, kind, argument, *, width="8"):
    template = (
        "template<int N> struct Tile { int a[N]; };"
        if kind == "Tile"
        else "template<int N> int value(int x) { return N+x; }"
    )
    use = f"Tile<{argument}> x;" if kind == "Tile" else f"int x = value<{argument}>(1);"
    source = f"{template}\nvoid f() {{ {use} }}"
    processor = MetalPreprocessor()
    bindings = _Lookups(collecting=True)
    for name, number in [("K", width), ("other", None), ("M", "32")]:
        bindings.add(name, _MetalIntegralConstantBinding(0, 0, len(source), number))
    bindings.finish()
    monkeypatch.setattr(
        processor,
        "_collect_local_integral_constant_bindings",
        lambda *a, **kw: bindings,
    )
    spans = processor._find_template_declaration_spans(source)
    if kind == "Tile":
        templates = {t.name: t for t in processor._find_template_structs(source)}
        uses, _ = processor._find_explicit_template_struct_instantiations(
            source, templates, spans, set(), {}
        )
    else:
        templates = {t.name: t for t in processor._find_template_functions(source)}
        uses = processor._find_explicit_template_function_calls(
            source, templates, spans, set()
        )
    return [arguments for _, arguments, _ in uses]


@pytest.mark.parametrize("kind", ["Tile", "value"])
def test_template_reads_only_mentioned_constants(monkeypatch, kind):
    assert _use(monkeypatch, kind, "K") == [["8"]]
    assert _use(monkeypatch, kind, "7") == [["7"]]
    assert _use(monkeypatch, kind, "M") == [["32"]]


@pytest.mark.parametrize("kind", ["Tile", "value"])
def test_unresolved_references_are_checked_after_replacement(monkeypatch, kind):
    with pytest.raises(MetalTemplateSpecializationError) as caught:
        _use(monkeypatch, kind, "K", width="other")
    assert caught.value.unresolved_local_constants == ("other",)


def test_alias_reveals_decltype_and_uses_the_constant_visible_at_each_call():
    aliases = {
        "Word": [_MetalTypeAliasBinding(0, 0, 200, "decltype(tile)")],
        "Other": [_MetalTypeAliasBinding(0, 0, 200, "Array<K>")],
    }
    bindings = _Lookups(collecting=True)
    bindings.add("K", _MetalIntegralConstantBinding(0, 0, 200, "8", "int"))
    bindings.add("tile", _MetalIntegralConstantBinding(0, 0, 200, None, "Other"))
    bindings.add("K", _MetalIntegralConstantBinding(50, 50, 100, "3", "int"))
    bindings.finish()
    processor = MetalPreprocessor()
    for position, count in [(35, 8), (52, 3), (110, 8), (60, 3)]:
        arguments = processor._resolve_template_arguments_at(
            ["Word", "K", "s.K + T::K"], aliases, position, bindings
        )
        assert arguments == [f"Array<{count}>", str(count), "s.K + T::K"]


def test_constant_references_do_not_scan_an_entire_binding_table():
    from crosstl.backend.Metal.template_constants import unresolved_constant_references

    class Bindings(dict):
        def __iter__(self):
            raise AssertionError("visited unreferenced bindings")

    table = Bindings(N=1, K=2, unused=3)
    assert unresolved_constant_references(["M<N, K>", "s.unused"], table) == ["K", "N"]
