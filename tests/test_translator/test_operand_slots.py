"""Common operand pairs, including rewrites that cease to be pairs."""

import pytest

from crosstl.translator import ast as A
from crosstl.translator.semantics.rewrite import (
    child_slot_list,
    child_slots,
    child_values,
)


@pytest.mark.parametrize("subscript", [False, True])
@pytest.mark.parametrize("read", [child_slot_list, child_values])
def test_read_ordinary_operands_without_classifying_each_alias(
    monkeypatch, subscript, read
):
    left, right = A.IdentifierNode("x"), A.IdentifierNode("x")
    binary = A.BinaryOpNode(left, "+", right)
    indexed = A.ArrayAccessNode(left, right)
    node = indexed if subscript else binary
    fields = ["array_expr", "index_expr"] if subscript else ["left", "right"]
    expected = (
        [left, right] if read is child_values else [(name, None) for name in fields]
    )
    assert list(read(node)) == expected

    class Lookups(dict):
        count = 0

        def get(self, key, *args):
            self.count += 1
            return super().get(key, *args)

    kinds = Lookups(A.FIELD_KINDS)
    monkeypatch.setattr(A, "FIELD_KINDS", kinds)
    assert list(read(node)) == expected
    assert kinds.count == 0


def test_same_object_counts_once_and_slot_snapshot_survives_replacement():
    a, b = A.IdentifierNode("a"), A.IdentifierNode("b")
    for node, first, second in (
        (A.BinaryOpNode(a, "+", b), "left", "right"),
        (A.ArrayAccessNode(a, b), "array_expr", "index_expr"),
    ):
        previous = child_values(node)
        slots = child_slots(node)
        assert next(slots) == (first, None)
        setattr(node, second, a)
        if second == "index_expr":
            node.index = a
        assert list(slots) == [(second, None)]
        assert previous == [a, b]
        assert child_values(node) == [a]
        assert child_slot_list(node) == [(first, None)]
        assert list(child_slots(node)) == [(first, None)]


def test_changed_alias_and_extra_fields_keep_their_positions():
    a, b, c = (A.IdentifierNode(name) for name in "abc")
    node = A.ArrayAccessNode(a, b)
    assert child_values(node) == [a, b]
    node.array = c
    node.index = [b, None, a]
    slots = [
        ("array_expr", None),
        ("index_expr", None),
        ("array", None),
        ("index", 0),
        ("index", 2),
    ]
    assert child_slot_list(node) == slots == list(child_slots(node))
    assert child_values(node) == [a, b, c, b, a]
    node.index = node.index_expr
    node.array = a
    node.extra = c
    assert child_values(node) == [a, b, c]
    assert list(child_slots(node))[-1] == ("extra", None)


def test_only_plain_text_operator_aliases_can_be_skipped():
    a, b, c = (A.IdentifierNode(name) for name in "abc")
    node = A.BinaryOpNode(a, "+", b)
    assert child_values(node) == [a, b]
    node.op = c
    assert child_values(node) == [a, b, c]
    node.operator = c
    slots = [("left", None), ("operator", None), ("right", None)]
    assert list(child_slots(node)) == slots == child_slot_list(node)
    assert child_values(node) == [a, c, b]
    node.operator = node.op = "+"
    node.left = [c, b]
    assert child_values(node) == [c, b, b]
    assert list(child_slots(node)) == [("left", 0), ("left", 1), ("right", None)]


def test_extension_reads_children_in_field_order():
    class RewriteOnRead(A.BinaryOpNode):
        def __getattribute__(self, name):
            child = super().__getattribute__(name)
            if name == "left":
                self.right = child
            return child

    left = A.IdentifierNode("x")
    node = RewriteOnRead(left, "+", A.IdentifierNode("y"))
    assert child_values(node) == [left]
