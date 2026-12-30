"""The Metal unused attribute belongs only to a declaration with no later use."""

from crosstl.translator import ast as A
from crosstl.translator.codegen import metal_identifier_uses as uses
from crosstl.translator.codegen.metal_codegen import MetalCodeGen


def local(name, value=None):
    return A.VariableNode(name, A.PrimitiveType("int"), value)


def test_nested_scopes_hide_a_name_only_until_the_end_of_their_block():
    branch = A.BlockNode(
        [
            local("x", A.IdentifierNode("y")),
            local("z"),
            "send(x, z);",
        ]
    )
    statements = [
        local("x"),
        local("y"),
        local("z"),
        A.IfNode(A.IdentifierNode("flag"), branch),
        "send(x, z_suffix);",
    ]
    assert uses.unused_locals(statements) == {2: "z"}
    metal = MetalCodeGen()
    assert metal.node_uses_identifier(branch, "y")
    assert not metal.node_uses_identifier(branch, "x")
    assert not metal.node_uses_identifier(branch, "z")


def test_a_later_declaration_can_hide_an_earlier_unused_one():
    statements = [
        local("word"),
        local("other"),
        local("word", "word + other"),
        A.ArrayNode(A.PrimitiveType("int"), "a", 3),
        "send(word, a[0]);",
    ]
    assert uses.unused_locals(statements) == {0: "word"}


def test_a_late_use_does_not_rescan_the_same_statement_for_each_name(monkeypatch):
    names = [f"x{i}" for i in range(128)]
    statement = "consume(" + ", ".join(names) + ");"
    calls = []
    original = uses.identifier_uses

    def count(node):
        if node is statement:
            calls.append(node)
        yield from original(node)

    monkeypatch.setattr(uses, "identifier_uses", count)
    assert uses.unused_locals([*(local(name) for name in names), statement]) == {}
    assert calls == [statement]


def test_a_shared_operand_is_visited_once_in_an_expression():
    value = A.IdentifierNode("x")
    for _ in range(12):
        value = A.BinaryOpNode(value, "+", value)
    assert list(uses.identifier_uses(value)) == ["x"]
    assert uses.unused_locals([local("x"), local("y"), value]) == {1: "y"}


def test_a_shared_operand_can_refer_to_different_declarations():
    operand = A.IdentifierNode("x")
    left = A.BlockNode([local("x"), local("a", operand)])
    right = A.BlockNode([local("b", operand)])
    branch = A.IfNode(A.IdentifierNode("flag"), left, right)
    assert "x" not in uses.identifier_uses(left)
    assert uses.unused_locals([local("x"), branch]) == {}
