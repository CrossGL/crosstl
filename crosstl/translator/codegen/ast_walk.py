"""Iterative pre-order walk over every object reachable from an AST value.

The code generators used to walk with nested ``yield from`` generators. Each
yielded node then passed through every enclosing generator frame, so a walk cost
the node count times the nesting depth, and a deep expression could exceed the
recursion limit. This walk keeps an explicit stack of iterators instead and
yields exactly the same objects in exactly the same order:

- ``None``, ``str``, ``int``, ``float``, ``bool`` and ``NodeFacts`` values are skipped;
- ``dict`` values, and the items of a ``list``, ``tuple`` or ``set``, are
  visited in iteration order, and the containers themselves are not yielded;
- any other object is yielded once (by identity), then its ``vars()`` values are
  visited in attribute order.

Child iterators are created only when the walk resumes after yielding their
owner, as before, so a caller may still change the attributes of the node it has
just received.
"""

from typing import Any, Iterator

from .. import ast as A
from ..ast import FunctionNode, NodeFacts

_SCALARS = (str, int, float, bool)
_SEQUENCES = (list, tuple, set)

# How the walk treats a value, decided once per concrete type: the walk runs
# millions of times per large translation unit, and one dictionary lookup on
# ``type(value)`` replaces a chain of ``isinstance`` and ``hasattr`` checks.
_SKIP = 0
_MAPPING = 1
_SEQUENCE = 2
_OBJECT = 3
_OPAQUE = 4
_KINDS = {NodeFacts: _SKIP}


def _value_kind(value: Any) -> int:
    value_type = type(value)
    if isinstance(value, _SCALARS):
        kind = _SKIP
    elif isinstance(value, dict):
        kind = _MAPPING
    elif isinstance(value, _SEQUENCES):
        kind = _SEQUENCE
    else:
        # A type provides ``__dict__`` for all of its instances or for none, so
        # the answer for this instance holds for every value of its type.
        kind = _OBJECT if hasattr(value, "__dict__") else _OPAQUE
    _KINDS[value_type] = kind
    return kind


def walk_ast_values(root: Any) -> Iterator[Any]:
    """Yield every non-container object reachable from ``root`` once, in pre-order."""
    visited = set()
    stack = [iter((root,))]
    kinds = _KINDS
    while stack:
        for value in stack[-1]:
            # Unset fields account for nearly half the values of a large
            # kernel. Skip them before looking up the type of each value.
            if value is None:
                continue
            kind = kinds.get(type(value))
            if kind is None:
                kind = _value_kind(value)
            if kind == _SKIP:
                continue
            if kind == _MAPPING:
                # An empty container is skipped without a stack entry: no caller code runs between pushing
                # its iterator and exhausting it, so it could not gain items first. Most nodes carry an empty
                # ``annotations`` dictionary and several empty lists.
                if value:
                    stack.append(iter(value.values()))
                    break
                continue
            if kind == _SEQUENCE:
                if value:
                    stack.append(iter(value))
                    break
                continue
            value_id = id(value)
            if value_id in visited:
                continue
            visited.add(value_id)
            yield value
            if kind == _OBJECT:
                stack.append(iter(value.__dict__.values()))
                break
        else:
            stack.pop()


class WalkedProgram:
    """A program that no longer changes, walked once for all of its readers.

    A generator asks some forty questions of a whole program before it writes the first line (which extensions,
    which resources, which called functions), and each of them walks every node.
    """

    def __init__(self, root: Any):
        # Only keep full walks of the program and its lowered functions.
        # Saving every subtree would use quadratic space in a nested expression.
        self.root = root
        self._program = list(walk_ast_values(root))
        self._bodies = {
            id(node.body): node.body
            for node in self._program
            if isinstance(node, FunctionNode) and node.body is not None
        }
        self._walks = {}
        # Shared subtrees and parent links can make every body reach most of
        # the program. Retain at most one more program's worth of references.
        self._remaining = len(self._program)

    def walk(self, root: Any) -> Iterator[Any]:
        """Give each reader an independent iterator over the same node order."""
        if root is self.root:
            return iter(self._program)
        key = id(root)
        if key not in self._bodies:
            # A specialized function or a replacement body can still change.
            return walk_ast_values(root)
        if key not in self._walks:
            if self._remaining <= 0:
                return walk_ast_values(root)
            nodes = list(walk_ast_values(root))
            self._remaining -= len(nodes)
            if self._remaining < 0:
                return iter(nodes)
            self._walks[key] = nodes
        return iter(self._walks[key])


def continues_loop(body: Any) -> bool:
    """Whether a continue targets this loop, including from a nested switch."""
    pending = [body]
    seen = set()
    while pending:
        current = pending.pop()
        if isinstance(current, A.ContinueNode):
            return True
        if isinstance(current, (list, tuple)):
            pending.extend(current)
        elif isinstance(current, A.ASTNode) and id(current) not in seen:
            if isinstance(
                current,
                (
                    A.ForNode,
                    A.WhileNode,
                    A.DoWhileNode,
                    A.LoopNode,
                    A.LambdaNode,
                    A.FunctionNode,
                ),
            ):
                continue
            seen.add(id(current))
            pending.extend(current.child_nodes())
    return False
