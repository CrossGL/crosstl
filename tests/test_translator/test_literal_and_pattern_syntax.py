"""Literal suffixes, digit separators, ``^^``, match pattern alternatives and one-value braced constructors."""

import textwrap

import pytest

import crosstl
from crosstl.translator.ast import BinaryOpNode, LiteralNode, UnaryOpNode
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.refusals import CrossGLSyntaxError

TARGETS = [
    "metal",
    "directx",
    "opengl",
    "wgsl",
    "vulkan",
    "slang",
    "cuda",
    "hip",
    "rust",
    "mojo",
]
NO_MATCH = {"wgsl"}


def translate(tmp_path, body, backend, declarations=""):
    path = tmp_path / "shader.cgl"
    path.write_text(textwrap.dedent("""
            shader P {
                struct S { float a; float b; };
                struct One { float v; };
                %s
                compute {
                    buffer float* outp;
                    void main() {
                        %s
                    }
                }
            }
            """) % (declarations, body))
    return crosstl.translate(str(path), backend=backend, format_output=False)


def parse(expression):
    tokens = Lexer(f"shader P {{ const float x = {expression}; }}").get_tokens()
    return Parser(tokens).parse().constants[0].value


def spelled(node):
    """An expression in full parentheses."""
    if isinstance(node, BinaryOpNode):
        return f"({spelled(node.left)} {node.op} {spelled(node.right)})"
    if hasattr(node, "arguments"):
        return f"{node.function.name}({', '.join(map(spelled, node.arguments))})"
    if isinstance(node, UnaryOpNode):
        return f"{node.op}{spelled(node.operand)}"
    if isinstance(node, LiteralNode):
        return str(node.value)
    return node.name


@pytest.mark.parametrize(
    "source, value",
    [
        ("1_000_000", 1000000),
        ("0xFF_FFu", 0xFFFF),
        ("0b1010_1010", 0b10101010),
        ("0o1_7", 0o17),
        ("1_024.5_0", 1024.5),
        ("1_0e1_0", 1e11),
        ("1_0f", 10.0),
    ],
)
def test_digit_separators(source, value):
    literal = parse(source)
    assert isinstance(literal, LiteralNode)
    assert literal.value == value


@pytest.mark.parametrize("source", ["1_", "1__0", "0x_", "1_.5", "1._5"])
def test_a_separator_stands_between_two_digits(source):
    with pytest.raises(CrossGLSyntaxError):
        parse(source)


@pytest.mark.parametrize("source", ["0.1lf", "0.1LF", "1e-1lf", ".1lf"])
def test_double_literal(source):
    literal = parse(source)
    assert literal.value == 0.1
    assert literal.literal_type.name == "double"


@pytest.mark.parametrize("source", ["1.5h", "1.5H", "15e-1h", "0x1.8p0h"])
def test_half_literal(source):
    assert spelled(parse(source)) == "half(1.5)"


@pytest.mark.parametrize(
    "backend, expected",
    [
        ("directx", "(e * 0.1)"),
        ("opengl", "(e * 0.1lf)"),
        ("slang", "e * 0.1lf"),
        ("cuda", "(e * 0.1)"),
        ("hip", "(e * 0.1)"),
        ("vulkan", " 0.1\n"),
        ("rust", "(e * 0.1)"),
        ("mojo", "(e * 0.1)"),
    ],
)
def test_double_literal_keeps_its_binary64_value(tmp_path, backend, expected):
    output = translate(
        tmp_path,
        "double e = double(outp[1]); e = e * 0.1lf; outp[0] = float(e);",
        backend,
    )
    assert expected in output


@pytest.mark.parametrize(
    "source, expected",
    [
        ("a > 1 ^^ b > 1", "((a > 1) != (b > 1))"),
        ("a ^^ b", "(bool(a) != bool(b))"),
        ("!a ^^ true", "(!a != True)"),
        ("a || b ^^ c && d", "(a || (bool(b) != (c && d)))"),
        ("a ^^ b ^^ c", "((bool(a) != bool(b)) != bool(c))"),
        ("a ^ b", "(a ^ b)"),
    ],
)
def test_logical_xor(source, expected):
    assert spelled(parse(source)) == expected


@pytest.mark.parametrize("backend", TARGETS)
def test_logical_xor_translates(tmp_path, backend):
    output = translate(
        tmp_path,
        "bool a = outp[0] > 1.0; bool b = outp[1] > 1.0; if (a ^^ b) { outp[2] = 1.0; }",
        backend,
    )
    assert "^^" not in output


def test_match_alternatives_read_as_one_arm_each(tmp_path):
    body = "int k = int(outp[0]); match k { %s _ => { outp[0] = 3.0; } }"
    arm = "%s if outp[1] > 0.0 => { float t = 2.0; outp[0] = t; }"
    joined = body % (arm % "1 | -2 | 0x3")
    apart = body % " ".join(arm % value for value in ("1", "-2", "3"))
    for backend in set(TARGETS) - NO_MATCH:
        assert translate(tmp_path, joined, backend) == translate(
            tmp_path, apart, backend
        )


@pytest.mark.parametrize("backend", ["metal", "directx", "opengl", "cuda", "hip"])
def test_negative_match_patterns(tmp_path, backend):
    output = translate(
        tmp_path,
        "int k = int(outp[0]); match k { -2147483648 => { outp[0] = 1.0; } "
        "-1 => { outp[0] = 2.0; } _ => { outp[0] = 3.0; } }",
        backend,
    )
    assert "case -2147483648:" in output
    assert "case -1:" in output


def test_a_minus_sign_needs_a_number(tmp_path):
    with pytest.raises(SyntaxError):
        translate(tmp_path, "int k = 1; match k { -true => { } _ => { } }", "metal")


@pytest.mark.parametrize("backend", ["metal", "directx", "opengl", "hip"])
def test_one_value_constructor(tmp_path, backend):
    body = "float x = outp[1]; One a = One{%s}; One b = One{%s}; Box<float> c = Box<float>{%s}; "
    end = "outp[0] = a.v + b.v + c.v;"
    box = "struct Box<T> { T v; };"
    assert translate(
        tmp_path, body % ("outp[2]", "x", "x") + end, backend, box
    ) == translate(tmp_path, body % ("v: outp[2]", "v: x", "v: x") + end, backend, box)


@pytest.mark.parametrize("backend", sorted(set(TARGETS) - {"rust", "mojo"}))
def test_shorthand_names_a_member_only_where_there_is_one(tmp_path, backend):
    body = "float x = outp[1]; float a = 1.0; float b = 2.0; S s = S{%s}; S t = S{%s}; outp[0] = s.a + s.b + t.a;"
    assert translate(tmp_path, body % ("x, a", "b, a"), backend) == translate(
        tmp_path, body % ("a: x, b: a", "a: a, b: b"), backend
    )


@pytest.mark.parametrize("backend", TARGETS)
def test_while_without_parentheses_keeps_its_body(tmp_path, backend):
    body = "bool run = outp[0] > 0.0; while %s { run = false; } outp[1] = 1.0;"
    assert translate(tmp_path, body % "run", backend) == translate(
        tmp_path, body % "(run)", backend
    )


@pytest.mark.parametrize(
    "backend, expected",
    [("rust", "S::new(x, a)"), ("mojo", "S(x, a)")],
)
def test_values_in_member_order_reach_rust_and_mojo(tmp_path, backend, expected):
    body = "float x = outp[1]; float a = 1.0; S s = S{x, a}; outp[0] = s.a;"
    assert expected in translate(tmp_path, body, backend)
