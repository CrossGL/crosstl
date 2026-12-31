"""The Metal name and resource scans visit aliases once, in stack order."""

from types import SimpleNamespace

from crosstl.translator.ast import IdentifierNode
from crosstl.translator.codegen.metal_nodes import iter_metal_nodes


def test_values_in_containers_and_metadata():
    first = IdentifierNode("first")
    last = IdentifierNode("last")
    hidden = IdentifierNode("hidden")
    root = SimpleNamespace(
        tail=(last, first),
        ignored=[None, False, 123, 4.5, "name", object()],
        mapping={hidden: [last], "alias": {first}},
        parent=hidden,
        annotations=[hidden],
    )
    first.owner = root
    assert list(iter_metal_nodes(root)) == [root, first, last]


def test_edits_to_a_yielded_object_are_visible():
    before = IdentifierNode("before")
    after = IdentifierNode("after")
    pending = []
    root = SimpleNamespace(pending=pending, value=before)
    nodes = iter_metal_nodes(root)
    assert next(nodes) is root
    root.value = after
    assert next(nodes) is after
    pending.append(before)
    assert list(nodes) == [before]
