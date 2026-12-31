"""Read shared declarations without retaining a rewrite location for every AST node."""

from ..ast import ArrayType, FunctionNode, PointerReinterpretNode, VariableNode
from ..semantics.rewrite import child_slots, child_values, get_child

_WORKGROUP_SPACES = frozenset({"threadgroup", "workgroup", "groupshared", "shared"})


class _Site:
    """One node of the function, the slot that holds it and its depth below the function."""

    __slots__ = ("node", "parent", "field", "key", "depth")

    def __init__(self, node, parent, field, key, depth):
        self.node = node
        self.parent = parent
        self.field = field
        self.key = key
        self.depth = depth


def rewrite_sites(root):
    """Every structural descendant of ``root`` once, with the slot that holds it."""
    found = []
    seen = {id(root)}
    stack = [(root, 0)]
    while stack:
        parent, depth = stack.pop()
        for field, key in child_slots(parent):
            child = get_child(parent, field, key)
            if id(child) in seen:
                continue
            seen.add(id(child))
            found.append(_Site(child, parent, field, key, depth + 1))
            stack.append((child, depth + 1))
    return found


def is_workgroup(variable):
    qualifiers = set(getattr(variable, "qualifiers", None) or [])
    space = getattr(getattr(variable, "var_type", None), "address_space", None)
    return bool(qualifiers & _WORKGROUP_SPACES) or space in _WORKGROUP_SPACES


def program_names(program):
    """Names declared at program scope, which a function-local array must not shadow, and user functions."""
    names = set()
    for field in ("global_variables", "constants", "functions", "structs", "cbuffers"):
        for node in getattr(program, field, None) or []:
            name = getattr(node, "name", None)
            if isinstance(name, str):
                names.add(name)
    return names


def inventory(program):
    """Collect possible views in the same discovery order as the rewrite walk."""
    names = set()
    functions = []
    shared = []
    seen = {id(program)}
    stack = [program]
    while stack:
        for node in child_values(stack.pop()):
            if id(node) in seen:
                continue
            seen.add(id(node))
            stack.append(node)
            name = getattr(node, "name", None)
            if isinstance(name, str):
                names.add(name)
            if isinstance(node, FunctionNode):
                functions.append(node)
            elif isinstance(node, VariableNode) and is_workgroup(node):
                shared.append(node)
    return names, functions, shared


def has_word_views(shared):
    """A word view needs both a shared array and a shared reinterpretation."""
    return any(isinstance(node.var_type, ArrayType) for node in shared) and any(
        isinstance(node.initial_value, PointerReinterpretNode) for node in shared
    )
