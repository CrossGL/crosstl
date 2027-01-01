"""Round-trip the whole-vector stores rust-gpu needs for primitive line indices."""

import pytest

import crosstl
from crosstl.backend.import_refusals import RustImportRefused
from crosstl.backend.Rust.RustCrossGLCodeGen import RustToCrossGLConverter
from crosstl.backend.Rust.RustLexer import RustLexer
from crosstl.backend.Rust.RustParser import RustParser

LINE = """#![no_std]
#![feature(asm_experimental_arch)]
use core::arch::asm;
use spirv_std::glam::*;
use spirv_std::spirv;
#[spirv(mesh_ext(threads(1), output_vertices = 2, output_primitives_ext = 1, output_lines_ext))]
pub fn main(#[spirv(position)] positions: &mut [Vec4; 2],
            #[spirv(primitive_line_indices_ext)] lines: &mut [UVec2; 1]) {
    unsafe { spirv_std::arch::set_mesh_outputs_ext(2, 1); }
    positions[0] = Vec4::new(0.0, 0.0, 0.0, 1.0);
    positions[1] = Vec4::new(1.0, 0.0, 0.0, 1.0);
    let ends: UVec2 = UVec2::new(1, 0);
    unsafe {
        asm!("%v = OpLoad _ {src}", "OpStore {out} %v",
             src = in(reg) &ends, out = in(reg) &mut lines[0]);
    }
}
"""


def _translate(tmp_path, source, target="cgl"):
    path = tmp_path / "line.rs"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), target, format_output=False)


def test_rust_mesh_stores_both_line_endpoints(tmp_path):
    hub = _translate(tmp_path, LINE)
    assert "uvec2(1, 0)" in hub
    assert "gl_PrimitiveLineIndicesEXT[0] = uvec2(1, 0);" in hub
    assert "asm!" not in hub


def test_line_store_preserves_local_when_needed_again():
    source = (
        LINE.replace("output_primitives_ext = 1", "output_primitives_ext = 2")
        .replace("UVec2; 1", "UVec2; 2")
        .replace("set_mesh_outputs_ext(2, 1)", "set_mesh_outputs_ext(2, 2)")
        .replace("lines[0]", "lines[1]")
        .replace("\n}\n", "\n    lines[0] = ends;\n}\n")
    )
    ast = RustParser(RustLexer(source).tokenize()).parse()
    before = ast.functions[-1].body[:]
    hub = RustToCrossGLConverter().generate(ast)
    assert "uvec2 ends = uvec2(1, 0);" in hub
    assert "gl_PrimitiveLineIndicesEXT[1] = ends;" in hub
    assert "gl_PrimitiveLineIndicesEXT[0] = ends;" in hub
    assert ast.functions[-1].body == before
    assert RustToCrossGLConverter().generate(ast) == hub


def test_rust_line_output_round_trips_as_a_whole_vector(tmp_path):
    ordinary = (
        LINE[: LINE.index("    let ends")] + "    lines[0] = UVec2::new(1, 0);\n}\n"
    )
    rust = _translate(tmp_path, ordinary, "rust")
    assert "OpStore {dst} %pair" in rust
    glsl = _translate(tmp_path, rust, "glsl")
    assert "uvec2(1, 0)" in glsl
    assert "gl_PrimitiveLineIndicesEXT[0] =" in glsl


@pytest.mark.parametrize(
    "before, after",
    [
        ("OpStore {out} %v", "OpStore {out} %other"),
        ("OpStore {out} %v", "OpStore {out} %v Volatile"),
        ("OpLoad _ {src}", "OpLoad _ {out}"),
        ("OpStore {out} %v", 'OpStore {out} %v", "OpNop'),
        ("&mut lines[0]", "&mut lines[0].x"),
        ("&mut lines[0]", "&mut lines[1]"),
        ("&mut lines[0]", "&mut positions[0]"),
        ("&ends,", "&unknown,"),
        ("&ends,", "&mut ends,"),
        ("use core::arch::asm;", ""),
        ("use core::arch::asm;", "use other::asm;"),
        ("let ends:", "let mut ends:"),
        ("let ends:", "let lines: UVec2 = UVec2::new(0, 0); let ends:"),
        ("let ends:", "use other::asm; let ends:"),
        ("use core::arch::asm;", "use core::arch::asm; use custom::asm;"),
        ("use core::arch::asm;", "use core::arch::asm; use custom::{op as asm};"),
        ("use core::arch::asm;", "use core::arch::asm; use custom as core;"),
        ("src = in(reg)", "src = out(reg)"),
        ("&mut lines[0]", "&mut lines[" + "9" * 5000 + "]"),
    ],
)
def test_other_assembly_keeps_its_diagnostic(tmp_path, before, after):
    assert LINE.count(before) == 1
    with pytest.raises(RustImportRefused, match="inline assembly"):
        _translate(tmp_path, LINE.replace(before, after))
