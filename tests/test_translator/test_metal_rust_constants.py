"""Rust must preserve Metal's integral enum semantics and the selected constexpr arm."""

from pathlib import Path

import crosstl
from crosstl.translator import ast, parse
from crosstl.translator.semantics.unused_templates import drop_unused_templates


def _translate(path: Path, source: str):
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="rust", format_output=False)


def test_imported_enum_aliases_keep_their_values_in_rust(tmp_path):
    code = _translate(
        tmp_path / "mode.metal",
        """#include <metal_stdlib>
        using namespace metal;
        enum Mode { Start = 7, Alias = Start, Next };
        constant int index = Next;
        kernel void k(device int* out [[buffer(0)]]) {
            out[0] = index;
            out[1] = Alias;
        }
        """,
    )
    assert "enum Mode" not in code
    assert "const INDEX: i32 = 8;" in code
    assert "out_[1] = 7;" in code


def test_rust_keeps_the_scope_of_a_selected_return(tmp_path):
    code = _translate(
        tmp_path / "selected.metal",
        """#include <metal_stdlib>
        using namespace metal;
        constexpr constant int width = 4;
        template <typename T> T inc(T x) {
            if constexpr (width == 4) { return x + 1; } else { return x.unknown; }
        }
        kernel void k(device float* out [[buffer(0)]]) {
            out[0] = inc(out[0]);
        }
        """,
    )
    assert "pub fn inc_float" in code
    assert "if true" not in code and "unknown" not in code
    assert "{\n        return (x + 1.0);\n    }" in code


def test_only_unused_shader_templates_are_removed():
    identity = "generic<T> T keep(T x) { return x; }"
    unused = "generic<T> T unused(T x) { return x + 1; }"
    kernel = """
        compute {
            void main(RWStructuredBuffer<float> o @buffer(0)) {
                o[0] = keep(o[0]);
            }
        }
    """
    for stage, source, removed in (
        ("", "metal", 0),
        (kernel, "cgl", 0),
        (kernel, "metal", 1),
    ):
        program = parse(f"shader S {{ {identity} {unused} {stage} }}")
        assert drop_unused_templates(program, "rust", source=source) == removed
        names = {fn.name for fn in program.functions}
        assert "keep" in names
        assert ("unused" in names) == (removed == 0)

    program = parse(f"shader S {{ {identity} {unused} {kernel} }}")
    call = next(
        node for node in program.walk() if isinstance(node, ast.FunctionCallNode)
    )
    call.name = call.function = "keep"
    assert drop_unused_templates(program, "rust", source="metal") == 1
    assert [fn.name for fn in program.functions] == ["keep"]
