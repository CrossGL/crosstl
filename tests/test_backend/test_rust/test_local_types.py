"""Rust locals whose type is inferred, and blocks used as values, as CrossGL declarations and statements."""

from __future__ import annotations

import pytest

import crosstl
from tests.test_backend.test_rust.test_codegen import parse_and_generate


def _function(tmp_path, source, target="cgl"):
    path = tmp_path / "probe.rs"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    return [line.strip() for line in code.splitlines()]


@pytest.mark.parametrize(
    "body, declaration",
    [
        ("let c = match k { 0 => 0.0, 1 => 1.0, _ => 2.0 }; c", "float c;"),
        ("let c = match k { 0 => 1, 1 => n, _ => return 7.0 }; c as f32", "uint c;"),
        (
            "let c = if k > 1 { let t = x; t + 1.0 } else { 2.0 }; let d = { c }; d",
            "float d;",
        ),
        (
            "let c = loop { loop { break; } if k > n { break x; } }; c",
            "float c;",
        ),
        ("let c = matches!(k, 1 | 2); if c { x } else { 0.0 }", "bool c;"),
        ("let c; if k > 1 { c = n; } else { c = 3; } c as f32", "uint c;"),
        ("let c; let t = x as i32; c = t; c as f32", "int c;"),
        ("let c; { let x = 3u32; c = x; } c as f32", "uint c;"),
        ("let c = { let x = x as i32; x }; c as f32", "int c;"),
    ],
)
def test_a_local_declared_without_a_type_has_the_type_of_its_value(
    tmp_path, body, declaration
):
    lines = _function(tmp_path, f"pub fn f(k: u32, n: u32, x: f32) -> f32 {{ {body} }}")
    assert declaration in lines
    assert not any(line in ("c;", "d;", "auto c;", "auto d;") for line in lines)


def test_a_value_reads_the_local_its_name_hides(tmp_path):
    source = "pub fn f(x: f32) -> f32 { let x = if x > 1.0 { let y = x; y * 2.0 } else { x }; x }"
    lines = _function(tmp_path, source)
    parameter = lines[1].split("(float ")[1].split(")")[0]
    assert parameter != "x"
    assert "float x;" in lines
    assert f"if (({parameter} > 1.0)) {{" in lines
    assert f"float y = {parameter};" in lines
    assert f"x = {parameter};" in lines


def test_the_value_of_a_block_reads_the_locals_of_the_block(tmp_path):
    source = """
    pub fn f(x: f32) -> f32 {
        let y = { let t = x + 1.0; t * t };
        let t = 5.0;
        let z = { let y = t; y + 1.0 };
        y + z + t
    }
    """
    lines = _function(tmp_path, source)
    declared = [line.split()[1] for line in lines if line.startswith("let ")]
    declared += [
        line.split()[1].rstrip(";")
        for line in lines
        if line.endswith(";") and line.startswith("float ")
    ]
    assert len(declared) == len(set(declared)) == 5
    assert "y = (t * t);" in lines


def test_a_loop_condition_runs_its_statements_before_each_iteration(tmp_path):
    source = """
    pub fn f() -> i32 {
        let mut j = 0;
        while { j += 1; j < 4 } { if j == 2 { continue; } }
        j
    }
    """
    lines = _function(tmp_path, source)
    start = lines.index("while (true) {")
    assert lines[start + 1 : start + 7] == [
        "bool _rust_expr_value_0;",
        "j += 1;",
        "_rust_expr_value_0 = (j < 4);",
        "if (!_rust_expr_value_0) {",
        "break;",
        "}",
    ]
    assert not any("lambda" in line for line in lines)


def test_an_else_if_condition_runs_its_statements_only_when_it_is_reached(tmp_path):
    source = """
    pub fn f(k: i32) -> i32 {
        let mut j = 0;
        if k == 9 { j = 5; } else if { j += 1; j > k } { j = 7; }
        j
    }
    """
    lines = _function(tmp_path, source)
    start = lines.index("} else {")
    assert lines[start + 1 : start + 5] == [
        "bool _rust_expr_value_0;",
        "j += 1;",
        "_rust_expr_value_0 = (j > k);",
        "if (_rust_expr_value_0) {",
    ]


@pytest.mark.parametrize(
    "target",
    ["opengl", "directx", "metal", "vulkan", "wgsl", "slang", "rust", "cuda", "hip"],
)
def test_inferred_locals_reach_every_target(tmp_path, target):
    source = """
    pub fn f(k: u32, x: f32) -> f32 {
        let c = match k { 0 => 0.0, 1 => x, _ => 2.0 };
        let d;
        if k > 3 { d = x; } else { d = 1.0; }
        let mut j = 0;
        while { j += 1; j < 4 } { if j == 2 { continue; } }
        c + d + j as f32
    }
    """
    assert _function(tmp_path, source, target)


def test_a_local_is_declared_with_the_type_of_its_value():
    result = parse_and_generate("""
        fn f(v: Vec3, n: u32, data: &[f32]) -> f32 {
            let a = v * 2.0;
            let b = n & 3;
            let c = b > 1;
            let d = data[0];
            let e = b << 4;
            let mut g = b;
            let h = 1 + 2;
            let k = unknown + 1;
            g -= 1;
            a.x + d
        }
    """)
    for line in (
        "vec3 a = (v * 2.0);",
        "uint b = (n & 3);",
        "bool c = (b > 1);",
        "float d = data[0];",
        "uint e = (b << 4);",
        "uint g = b;",
        "let h = (1 + 2);",
        "let k = (unknown + 1);",
    ):
        assert line in result


@pytest.mark.parametrize(
    "function, declaration",
    [
        (
            "fn f(n: u32) -> Option<u32> { let mut i = 0; while i != 4 { i += 1; } Some(i) }",
            "uint i = 0;",
        ),
        ("fn f(x: u64) -> u64 { let mut i = 1; i = i * x; i }", "uint64_t i = 1;"),
        ("fn f(a: [f32; 3]) -> f32 { let mut i = 0; i += 1; a[i] }", "uint i = 0;"),
        (
            "fn f(k: u32) -> bool { let mut i = 5; i -= 1; k > i }",
            "uint i = 5;",
        ),
        # A local declared from another one tells the type of both.
        ("fn f(k: u32) -> u32 { let i = 1; let r = i << 31; r + k }", "uint i = 1;"),
        # Without such a use the literal is an i32, and another local of the same name says nothing.
        ("fn f(q: i32) -> i32 { let mut i = 0; i += q; i }", "let mut i = 0;"),
        ("fn f() -> u32 { let i = 0; let i = 2u32; i }", "let i = 0;"),
    ],
)
def test_an_integer_literal_takes_the_type_of_the_first_use(
    tmp_path, function, declaration
):
    assert declaration in _function(tmp_path, function)
