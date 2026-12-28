"""Traversal contracts shared by the CUDA, HIP and OpenCL C importers."""

from types import SimpleNamespace

from crosstl.backend.common_ast import BinaryOpNode, FunctionCallNode, VariableNode
from crosstl.backend.CUDA.keyword_renames import (
    source_identifier_names,
    unused_identifier_name,
)
from crosstl.backend.CUDA.record_types import walk


def test_walk_reads_rewritten_fields_but_snapshots_siblings():
    first = VariableNode("int", "x")
    second = VariableNode("int", "x")
    call = FunctionCallNode("f", [first, second, first])
    extra = SimpleNamespace(parent=call)
    root = BinaryOpNode("old", "+", [])
    nodes = walk(root)
    assert next(nodes) is root
    root.left = call
    assert next(nodes) is call
    call.expansion = (extra,)
    assert next(nodes) is first
    # The argument list has been entered. The other operand has not.
    call.args.clear()
    root.right.append(VariableNode("float", "y"))
    assert next(nodes) is second
    assert next(nodes) is extra
    assert next(nodes) is root.right[0]
    assert list(nodes) == []


def test_record_walk_and_reserved_names_see_different_metadata():
    class Token(str):
        pass

    leaf = VariableNode("const T*", "let")
    meta = SimpleNamespace(
        entries={"let_": (Token("ns::let__"), {"left"}, frozenset({"right"}))}
    )
    leaf.details = [meta, meta]
    meta.back = leaf
    leaf.extra = {"let___": VariableNode("U", "other")}
    assert list(walk(leaf)) == [leaf, meta]
    names = source_identifier_names(leaf)
    assert names == {
        "const",
        "T",
        "let",
        "let_",
        "let__",
        "let___",
        "ns",
        "left",
        "right",
        "U",
        "other",
    }
    assert unused_identifier_name("let", names) == "let____"
    leaf.name = "changed"
    assert source_identifier_names(leaf) == (names - {"let"}) | {"changed"}


def test_deep_source_expression_is_walked_iteratively():
    expr = "value"
    for _ in range(2500):
        expr = BinaryOpNode(expr, "+", "1")
    assert sum(1 for _ in walk(expr)) == 2500
    assert source_identifier_names(expr) == {"value"}
