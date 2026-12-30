"""Resolve exact scalar calls before Metal changes the representation of doubles."""

from __future__ import annotations

from collections import Counter

from .. import ast as A
from ..host_workgroup_size import is_compute_function_entry
from .compute_entry_values import _unique
from .hub_types import HubType, call_name, iter_functions, type_from_node
from .metal_double_minmax import EXTREMA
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


def _extremum_return(function, signature):
    """A helper forwarding its two binary64 parameters to fmin or fmax."""
    statements = getattr(function.body, "statements", None)
    if (
        not statements
        or len(statements) != 1
        or not isinstance(statements[0], A.ReturnNode)
        or function.name in EXTREMA
        or _scalar(function.return_type) != _DOUBLE
        or signature != (_DOUBLE, _DOUBLE)
    ):
        return None
    call = statements[0].value
    if (
        isinstance(call, A.FunctionCallNode)
        and isinstance(call.function, A.IdentifierNode)
        and not call.generic_suffix_present
        and call_name(call) in EXTREMA
        and len(call.arguments) == 2
        and all(
            isinstance(arg, A.IdentifierNode) and arg.name == param.name
            for arg, param in zip(call.arguments, function.parameters)
        )
    ):
        return statements[0]
    return None


class _ExactCalls(ScopedWalker):
    def __init__(self, program, overloads, singletons):
        super().__init__(program)
        self.overloads = overloads
        self.singletons = singletons
        self.sites = {}
        self.proven = set()
        self.unresolved = False

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        name = call_name(node)
        if name not in self.overloads:
            return
        match = self._match(node, name)
        if match is None:
            self.unresolved = True
            return
        # A shared call node needs the same exact match in every scope.
        if self.sites.setdefault(id(node), (node, match))[1] is not match:
            self.unresolved = True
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
        if name in self.singletons:
            # A direct call to the sole void helper needs no overload
            # decision. The word pass checks all of its scalar and buffer
            # arguments against the declared parameter types.
            return self.singletons[name]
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
    """Keep exact scalar overloads and identify their proven extrema returns."""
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
    counts = Counter(f.name for f in functions if isinstance(f, A.FunctionNode))
    singletons = {}
    helpers = {id(f) for f in functions}
    forwarders = {}
    for function in iter_functions(program):
        if not isinstance(function, A.FunctionNode):
            return
        if function.name not in overloads:
            continue
        if id(function) not in helpers or is_compute_function_entry(function):
            return
        if (
            counts[function.name] == 1
            and isinstance(function.return_type, A.PrimitiveType)
            and function.return_type.name == "void"
        ):
            singletons[function.name] = function
            continue
        signature = _signature(function)
        choices = overloads[function.name]
        if signature is None or signature in choices:
            return
        # A forwarded minimum or maximum can keep its double signature.
        # The word pass still checks the intrinsic and every argument in scope.
        choices[signature] = function
        if _DOUBLE in signature:
            returned = _extremum_return(function, signature)
            if returned is None:
                choices[signature] = None
            else:
                forwarders[function.name] = (function, returned)
    # Replacing a return type also requires proving every use of a
    # non-overloaded helper, including that its address is never taken.
    if len(singletons) == len(overloads) or any(
        len(group) < 2 and name not in forwarders and name not in singletons
        for name, group in overloads.items()
    ):
        return

    calls = _ExactCalls(program, overloads, singletons)
    calls.run_program()
    selected = {id(function): function for _, function in calls.sites.values()}
    selected.update((id(f), f) for f in singletons.values())
    called = {function.name for function in selected.values()}
    if calls.unresolved or called != overloads.keys():
        return
    taken = set() if len(selected) > len(overloads) else None
    for node in program.walk():
        if taken is not None and isinstance(getattr(node, "name", None), str):
            taken.add(node.name)
        # A global initializer, an unproved argument conversion, or a
        # function reference outside a call keeps the overload set intact.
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
    # Narrow integers can widen to the same Metal type, and a double
    # becomes indistinguishable from a 64-bit unsigned integer. Bind all
    # exact calls before either change. Keep the first used name in source
    # order and avoid every existing name, including locals at call sites.
    kept = []
    assigned = set()
    for function in functions:
        if function.name in overloads:
            if id(function) not in selected:
                continue
            if function.name in assigned:
                function.name = _unique(function.name, taken)
            else:
                assigned.add(function.name)
        kept.append(function)
    for node, function in calls.sites.values():
        if call_name(node) != function.name:
            node.function = node.name = A.IdentifierNode(function.name)
    program.functions = kept
    return {
        function.name: returned
        for function, returned in forwarders.values()
        if id(function) in selected
    }
