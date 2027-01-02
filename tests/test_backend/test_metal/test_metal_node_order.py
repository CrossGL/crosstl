"""The Metal import passes use different traversal orders when reading source trees."""

from types import SimpleNamespace

import pytest

from crosstl.backend.Metal.array_pointers import _nodes as array_nodes
from crosstl.backend.Metal.const_cast_buffer_writes import _nodes as cast_nodes
from crosstl.backend.Metal.external_functions import iterate_nodes
from crosstl.backend.Metal.MetalAst import VariableNode


def test_sequences_and_object_fields_keep_each_pass_order():
    def var(name):
        return VariableNode("int", name)

    root = SimpleNamespace(
        name="root",
        a=var("a"),
        items=[var("b"), (var("c"),)],
        mapping={"x": var("x"), "y": var("y")},
        parent=var("parent"),
        source_location=var("source"),
        declaration_source_location=var("declaration"),
    )
    root.items.append(root)
    assert [v.name for v in array_nodes(root)] == ["root", "y", "x", "c", "b", "a"]
    assert [v.name for v in iterate_nodes(root)] == [
        "root",
        "declaration",
        "x",
        "y",
        "b",
        "c",
        "a",
    ]
    assert [v.name for v in cast_nodes(root)] == [
        "root",
        "a",
        "b",
        "c",
        "x",
        "y",
        "declaration",
    ]


@pytest.mark.parametrize("visit", [array_nodes, iterate_nodes, cast_nodes])
def test_shared_nodes_and_late_children_of_an_empty_list(visit):
    class Spelling(str):
        pass

    first = Spelling("alias")
    late = VariableNode("int", "late")
    pending = []
    children = [first, pending, first]
    root = SimpleNamespace(items=children, text="alias", flag=True, value=None)
    nodes = visit(root)
    assert next(nodes) is root
    assert next(nodes) is first
    pending.append(late)
    first.child = SimpleNamespace()
    assert list(nodes) == [first.child, late]


@pytest.mark.parametrize("visit", [array_nodes, iterate_nodes, cast_nodes])
def test_stable_lists_keep_aliases_subclasses_and_traversal_order(visit):
    class Fields(list):
        def __bool__(self):
            raise AssertionError("a list subclass need not have a truth value")

    child = VariableNode("int", "i")
    other = VariableNode("float", "x")
    live = Fields([child, other])
    root = SimpleNamespace(empty=[], live=live, aliases=[live, child], more=Fields())
    root.loop = [root]
    assert list(visit(root, stable_lists=True)) == list(visit(root))


@pytest.mark.parametrize("visit", [array_nodes, iterate_nodes, cast_nodes])
def test_list_that_grows_while_another_field_is_visited(visit):
    late = VariableNode("int", "late")
    pending = []
    first = SimpleNamespace()
    root = SimpleNamespace(head=first, pending=pending, tail=first)
    nodes = visit(root)
    assert next(nodes) is root
    assert next(nodes) is first
    pending.append(late)
    assert list(nodes) == [late]
