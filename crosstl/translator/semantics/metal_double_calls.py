"""Select a single exact overload when the others bring unused doubles to Metal."""

from __future__ import annotations

from .. import ast as A
from ..host_workgroup_size import is_compute_function_entry
from .hub_types import HubType, call_name, iter_functions, type_from_node
from .scoped_walk import ScopedWalker

_DOUBLE = HubType("f", 64)


def _scalar(declared):
    if not isinstance(declared, A.PrimitiveType):
        return None
    # A named buffer element can be spelled float while a local is f32.
    # bfloat16 is distinct from binary16 and has no equivalent HubType.
    if declared.name == "bfloat16":
        return declared.name
    scalar = type_from_node(declared)
    return scalar if scalar is not None and scalar.lanes == 1 else None


def _signature(function):
    if not function.parameters or function.generic_params or function.body is None:
        return None
    types = []
    for parameter in function.parameters:
        scalar = _scalar(getattr(parameter, "param_type", None))
        if (
            scalar is None
            or parameter.default_value is not None
            or parameter.qualifiers
        ):
            return None
        types.append(scalar)
    return tuple(types)


class _ExactCalls(ScopedWalker):
    def __init__(self, program, overloads):
        super().__init__(program)
        self.overloads = overloads
        self.selected = {}
        self.proven = set()

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        name = call_name(node)
        if name not in self.overloads:
            return
        match = self._match(node, name)
        if match is None or self.selected.setdefault(name, match) is not match:
            self.selected[name] = None
            return
        self.proven.update((id(node.function), id(node)))

    def _match(self, node, name):
        if (
            not isinstance(node.function, A.IdentifierNode)
            or node.generic_suffix_present
            or self.scope.is_declared(name)
            or name in self.scope.structs
        ):
            return
        types = []
        for arg in node.arguments:
            # Arithmetic can promote its operands. Only match a declared
            # scalar name or a single subscript of a named buffer.
            base = arg.array_expr if isinstance(arg, A.ArrayAccessNode) else arg
            if not isinstance(base, A.IdentifierNode):
                return
            types.append(_scalar(self.scope.node_type(arg)))
        return self.overloads[name].get(tuple(types))


def drop_unused_double_overloads(program):
    """Keep one helper only when every reference selects the same scalar overload."""
    functions = program.functions or []
    overloads = {
        f.name: {}
        for f in functions
        if isinstance(f, A.FunctionNode)
        and any(
            _scalar(getattr(p, "param_type", None)) == _DOUBLE
            for p in f.parameters or []
        )
    }
    if not overloads:
        return
    if not program.stages and not any(is_compute_function_entry(f) for f in functions):
        return
    helpers = {id(f) for f in functions}
    for function in iter_functions(program):
        if not isinstance(function, A.FunctionNode):
            return
        if function.name not in overloads:
            continue
        if id(function) not in helpers or is_compute_function_entry(function):
            return
        signature = _signature(function)
        choices = overloads[function.name]
        if signature is None or signature in choices:
            return
        choices[signature] = None if _DOUBLE in signature else function
    if any(len(group) < 2 for group in overloads.values()):
        return

    calls = _ExactCalls(program, overloads)
    calls.run_program()
    if any(calls.selected.get(name) is None for name in overloads):
        return
    for node in program.walk():
        # A global initializer, a second signature or an address taken
        # outside a call must keep the overload set intact.
        if isinstance(node, A.IdentifierNode) and node.name in overloads:
            if id(node) not in calls.proven:
                return
        if (
            isinstance(node, (A.MemberAccessNode, A.PointerAccessNode))
            and node.member in overloads
        ):
            return
        if isinstance(node, A.FunctionCallNode) and call_name(node) in overloads:
            if id(node) not in calls.proven:
                return
    # Keeping other unused overloads can still give two definitions the
    # same Metal signature after narrow integer parameters are widened.
    program.functions = [f for f in functions if calls.selected.get(f.name, f) is f]
