"""Metal keeps source positions and storage types when skipping discarded function bodies."""

import re

from crosstl.backend.Metal.preprocessor import MetalPreprocessor
from crosstl.backend.Metal.text_scanners import declaration_matches


def test_only_complete_bodies_are_skipped_and_both_adjacent_matches_survive():
    code = "float a{0};{float b;{float inner;}float c;}float d;float e;"
    first = (code.index("0"), code.index("}"))
    outer = (code.index("float b"), code.index("}float d"))
    inner = (code.index("float inner"), code.index("}float c"))
    # This exclusion cuts the declarator in half. The caller checks the start.
    partial = (code.index("float e") + 1, code.index("e;"))
    pattern = re.compile(r"(?<![^;{}\n])float (\w+)(?=[;{])")
    scanned = []

    class Observe:
        def finditer(self, text, start, end=len(code)):
            scanned.append((start, end))
            return pattern.finditer(text, start, end)

    spans = [partial, inner, outer, first, outer]
    matches = list(declaration_matches(Observe(), code, spans))
    assert [m.group(1) for m in matches] == ["a", "d", "e"]
    assert [m.start() for m in matches] == [
        0,
        code.index("float d"),
        code.index("float e"),
    ]
    assert scanned == [(0, first[0]), (first[1], outer[0]), (outer[1], len(code))]


def test_excluded_declarations_do_not_change_visible_offsets_or_address_spaces():
    source = """struct Cell { uint field; };
using F = float;
using Alias = Cell;
void first(device float* input) { float x{1};float y[2]; auto z = x; const F after=1; }
void second() { float ignored[2]; { auto nest=ignored[0]; } Cell hidden; }
void third() { float x=1; auto y=x;Cell c;Alias d;constexpr float k=1;threadgroup uint count; }
"""
    pre = MetalPreprocessor()
    start = source.index("{", source.index("second")) + 1
    end = source.index("}\nvoid third")
    first = source.index("{", source.index("first")) + 1
    third = source.index("{", source.index("third")) + 1
    for excluded in [[(start, end)], [], [(start, end)]]:
        ctx = pre._reachability_type_context(
            source, excluded, pre._find_concrete_struct_definitions(source)
        )
        local_types = ctx.local_variable_types
        buffers = ctx.buffer_element_types
        receivers = ctx.receiver_variable_types
        assert ("ignored" in buffers) == ("hidden" in receivers) == (not excluded)
        assert [(p, v.pointer_type, v.scope[0]) for p, v in local_types["x"]] == [
            (first, "thread float*", first),
            (third, "thread float*", third),
        ]
        assert (
            local_types["k"][0][1].pointer_type
            == local_types["after"][0][1].pointer_type
            == "thread const float*"
        )
        assert local_types["count"][0][1].pointer_type == "threadgroup uint*"
        assert local_types["z"][0][1] == local_types["y"][0][1] == "float"
        assert buffers["y"][0][1].pointer_type == "thread float*"
        assert buffers["input"][0][1].pointer_type == "device float*"
        assert receivers["c"] == [(source.index("Cell c;"), "Cell")]
        assert receivers["d"] == [(source.index("Alias d;"), "Cell")]


def test_aggregate_names_are_fresh_for_each_source_and_caller():
    source = "struct alignas(sizeof(int)) Cell {}; class Tag {}; union Word {};"
    pre = MetalPreprocessor()
    names = pre._aggregate_type_names(source, [])
    assert names == {"Cell", "Tag", "Word"}
    names.clear()
    assert pre._aggregate_type_names(source, [(0, len(source))]) == {
        "Cell",
        "Tag",
        "Word",
    }
    assert pre._aggregate_type_names(source.replace("Cell", "Tile"), []) == {
        "Tile",
        "Tag",
        "Word",
    }
