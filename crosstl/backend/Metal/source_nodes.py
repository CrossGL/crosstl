"""Visit the object fields of a Metal source tree without revisiting shared nodes."""

from __future__ import annotations


def source_nodes(
    root,
    *,
    reverse_items=False,
    forward_fields=False,
    stable_lists=False,
    ignored=("parent", "source_location"),
):
    """Keep each importer's order of fields and of items within a field.

    The visitor can change an object it sees. Read its fields only after yielding it, and
    inspect a list when it reaches the top of the stack, even if it started out empty.
    Callers that never add to a list during the walk may set ``stable_lists``. Most
    qualifier, attribute and array lists on a variable are empty throughout such a scan.
    """
    seen = set()
    stack = [root]
    while stack:
        node = stack.pop()
        key = id(node)
        if key in seen:
            continue
        seen.add(key)
        if type(node) is list:
            if node:
                stack.extend(node if reverse_items else reversed(node))
            continue
        if isinstance(node, (list, tuple)):
            stack.extend(node if reverse_items else reversed(node))
            continue
        if isinstance(node, dict):
            stack.extend(
                node.values() if reverse_items else reversed(list(node.values()))
            )
            continue
        if not hasattr(node, "__dict__") or isinstance(node, type):
            continue
        yield node
        children = [] if forward_fields else stack
        for field, value in vars(node).items():
            # Most source fields are scalar flags, spellings or absent. A string subclass,
            # for example, can carry its own source nodes, so test for the exact type.
            if value is None or type(value) is str or type(value) is bool:
                continue
            if stable_lists and type(value) is list and not value:
                continue
            if field not in ignored and (
                isinstance(value, (list, tuple, dict)) or hasattr(value, "__dict__")
            ):
                children.append(value)
        if forward_fields:
            stack.extend(reversed(children))
