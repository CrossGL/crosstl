"""The ``const`` and ``static`` items of a block, written before its other statements.

In Rust they are in scope from the start of their block, above their declaration too (The Rust Reference, "Item
scopes"), while CrossGL reads a name as what is declared above it:

.. code-block:: rust

    let r = PI;                 const PI: f32 = 3.0;
    const PI: f32 = 3.0;        let r = PI;
"""

from .glam_affine import program_words
from .RustAst import ConstNode, FunctionNode, StaticNode
from .value_types import walk_nodes

__all__ = ["declare_block_items_first"]


def declare_block_items_first(ast):
    """Move the constants of each block in a function of ``ast`` to its start, each after the ones it needs."""
    for function, _ in walk_nodes(ast):
        if not isinstance(function, FunctionNode):
            continue
        for node, _ in walk_nodes(function):
            for statements in vars(node).values():
                if isinstance(statements, list):
                    items = [s for s in statements if _is_constant(s)]
                    if items:
                        others = [s for s in statements if not _is_constant(s)]
                        statements[:] = _in_order_of_need(items) + others


def _is_constant(statement):
    return isinstance(statement, (ConstNode, StaticNode))


def _in_order_of_need(items):
    """``items`` in source order, except that one comes after those that its type and value name."""
    waiting = {item.name: item for item in items}
    ordered = []

    def place(name):
        item = waiting.pop(name)
        words = program_words([item.vtype, item.value])
        for needed in [name for name in waiting if name in words]:
            if needed in waiting:
                place(needed)
        ordered.append(item)

    for item in items:
        if item.name in waiting:
            place(item.name)
    return ordered
