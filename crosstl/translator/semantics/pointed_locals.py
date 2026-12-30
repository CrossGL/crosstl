"""Local variables that pointers point at: ``f(*p)`` with ``thread S* p = &s;`` is ``f(s)``.

SPIR-V and WGSL output refused ``*p`` as the argument of a ``thread S&`` parameter, and ``f(*p, s)`` gave the function
two copies of one variable, as if they were two variables. :func:`name_pointed_locals` writes the variable in place of
a pointer that never moves, before :mod:`.overlapping_references` looks for arguments that share memory.

The outputs without pointers write the variable for ``*p`` elsewhere too, and in a block with another ``s`` that was
the wrong one::

    { int s = 7; *p = 5; }

So a local that hides a pointer, or a variable whose address one of the function's pointers may hold, gets a name of
its own first.
"""

from __future__ import annotations

from collections import Counter

from .. import ast as A
from .declaration_scopes import ScopedRenamer, declared_names
from .hub_types import call_name, iter_functions
from .memory_places import root_name
from .overlapping_references import _REFERRING, _Calls, _is_reference, _path, _place
from .rewrite import iter_subtree_nodes

__all__ = ["name_pointed_locals"]


def name_pointed_locals(program, target) -> int:
    """Write the variables that reference arguments reach through pointers; returns how many arguments changed."""
    target = str(target or "").lower()
    if target in _REFERRING or not isinstance(program, A.ShaderNode):
        return 0
    functions = {}
    for function in iter_functions(program):
        if isinstance(function.body, A.BlockNode):
            functions.setdefault(function.name, []).append(function)
    called = {
        name
        for name, found in functions.items()
        if any(
            _is_reference(p) for function in found for p in function.parameters or ()
        )
    }
    taken, passes = None, False
    for found in functions.values():
        for function in found:
            pointed, repeated, calls = _pointed_names(function, called)
            passes = passes or (calls and bool(pointed))
            if pointed & repeated:
                taken = taken or declared_names(program, include_reads=True)
                _HidingNames(taken, pointed & repeated).run(function)
    if not passes:
        return 0
    arguments = _Arguments(program, target, functions)
    arguments.run_program()
    return arguments.count


def _pointed_names(function, called):
    """The pointers of ``function`` and what they may point at, the names it declares twice, and if it calls ``called``.

    Two declarations of one name in one block are an error of the source, which stays for the generators to report.
    """
    declared = Counter(parameter.name for parameter in function.parameters or ())
    pointed, wrong, calls = set(), set(), False
    for node in iter_subtree_nodes(function.body):
        if isinstance(node, A.BlockNode):
            names = Counter(
                item.name
                for item in node.statements or ()
                if isinstance(item, A.VariableNode)
            )
            wrong |= {name for name, count in names.items() if count > 1}
        if isinstance(node, A.VariableNode):
            declared[node.name] += 1
            if isinstance(node.var_type, A.PointerType):
                pointed |= {node.name, _array_name(node.initial_value)}
        elif isinstance(node, A.UnaryOpNode) and node.operator == "&":
            pointed.add(root_name(node.operand))
        elif isinstance(node, A.FunctionCallNode):
            calls = calls or call_name(node) in called
    repeated = {name for name, count in declared.items() if count > 1}
    return pointed - {None}, repeated - wrong, calls


def _array_name(address):
    """The array ``v`` of a pointer's value ``v + 1`` or ``v``."""
    while isinstance(address, A.BinaryOpNode):
        address = address.left
    return root_name(address)


class _HidingNames(ScopedRenamer):
    """Gives the declarations of ``names`` that hide another variable names of their own."""

    def __init__(self, taken, names):
        super().__init__(taken, None)
        self.names = names

    def run(self, function):
        visible = {p.name: p.name for p in function.parameters or ()}
        self.statements(function.body.statements or [], visible)

    def declaration(self, node, renames):
        self.visit(node.initial_value, renames)
        self.visit(getattr(node, "var_type", None), renames)
        node.name = self._declare(node.name, renames)

    def binding(self, node, scope):
        if isinstance(node.pattern, str):
            node.pattern = self._declare(node.pattern, scope)

    def _declare(self, name, scope):
        """The name for a variable ``name`` that starts here; ``scope`` maps the visible names of the source."""
        own = self.fresh(name) if name in self.names and name in scope else name
        scope[name] = own
        return own


class _Arguments(_Calls):
    """Rewrites the arguments of reference parameters whose place a pointer holds."""

    def __init__(self, program, target, functions):
        super().__init__(program, target, functions)
        self.count = 0

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode) or not self.pointers:
            return
        arity = len(node.arguments or [])
        candidates = [
            function
            for function in self.functions.get(call_name(node)) or ()
            if len(function.parameters or []) == arity
        ]
        if not candidates:
            return
        arguments = list(node.arguments)
        for position, argument in enumerate(arguments):
            if not all(_is_reference(f.parameters[position]) for f in candidates):
                continue
            root, _steps = _path(argument, {})
            if root not in self.pointers:
                continue
            variable, path = _path(argument, self.pointers)
            if variable is not None:
                arguments[position] = _place(variable, path)
                self.count += 1
        node.arguments = node.args = arguments
