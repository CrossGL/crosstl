"""Calls in function bodies whose value a target needs at compile time.

C++ and MSL compute ``constexpr int log2i(int n) { return n <= 1 ? 0 : 1 + log2i(n / 2); }`` while they compile, so a
kernel may say ``i < log2i(16)`` although no GPU language allows the recursion. The other targets have no such
functions: they refused the recursion, and a loop with such a bound has no number of steps that they could prove, which
HLSL and GLSL output need for the arrays that the loop reads through a pointer.

:func:`fold_compile_time_calls` writes the value for a call whose arguments are constants

- where the function calls itself, directly or through others;
- in the condition of a loop.

Functions that no entry point reaches are left out when a target would refuse them: the ones that recurse, whose calls
now are numbers, and templates that ask for ``sizeof(T)``, which nothing instantiates.

The evaluation is the one of :mod:`.constant_calls`, which leaves a call alone unless its value is certain. Other calls
stay: the targets' compilers inline them.
"""

from __future__ import annotations

from collections import Counter

from .. import ast as A
from .constant_calls import _literal_node, _Unresolved, program_evaluators
from .declared_types import _is_function_form_entry
from .host_found_functions import is_host_function
from .hub_types import call_name
from .local_extents import _Folder
from .rewrite import child_slot_list, get_child, set_child
from .scoped_walk import program_stages
from .sizeof_values import SIZEOF_LAYOUTS

__all__ = ["fold_compile_time_calls"]

_CARRYING = frozenset({"cgl", "crossgl"})
_LOOPS = (A.ForNode, A.WhileNode, A.DoWhileNode)


def fold_compile_time_calls(program, target) -> int:
    """Replace such calls in ``program`` by their values; returns how many."""
    if str(target or "").lower() in _CARRYING or not isinstance(program, A.ShaderNode):
        return 0
    calls, bounded, sized = _call_table(program)
    # Functions that share a name may call each other without recursion.
    counts = Counter(
        function.name for function, _functions_of_scope in _functions(program)
    )
    recursive = {
        name for name in calls if counts[name] == 1 and name in _reached(calls, name)
    }
    if not recursive and not bounded and not sized:
        return 0
    folder = _CallFolder(recursive)
    for scope, evaluator in program_evaluators(program):
        folder.fold_scope(scope, evaluator)
    if recursive or sized:
        # A template that nothing uses may still name a function that recurses.
        refused = {name for name in calls if recursive & _reached(calls, name)} | sized
        live = _live_names(program, target)
        for function, functions in list(_functions(program)):
            if functions is not None and function.name in refused - live:
                functions.remove(function)
    return folder.folded


class _CallFolder(_Folder):
    def __init__(self, recursive):
        super().__init__(False)
        self.recursive = recursive

    def fold_type(self, type_node):
        """Array sizes are the business of :mod:`.local_extents`."""

    def walk_child(self, node, field, key):
        self.walk(get_child(node, field, key))
        if isinstance(node, _LOOPS) and field == "condition":
            self.fold_calls(node, field, key, None)
        elif self.recursive:
            self.fold_call(node, field, key, self.recursive)

    def fold_calls(self, node, field, key, names):
        if self.fold_call(node, field, key, names):
            return
        child = get_child(node, field, key)
        for inner_field, inner_key in child_slot_list(child):
            self.fold_calls(child, inner_field, inner_key, names)

    def fold_call(self, node, field, key, names):
        call = get_child(node, field, key)
        if not isinstance(call, A.FunctionCallNode) or not (
            self.evaluator.is_user_call(call)
            and (names is None or call_name(call) in names)
        ):
            return False
        try:
            value = _literal_node(self.evaluate(call))
        except _Unresolved:
            return False
        value.source_location = getattr(call, "source_location", None)
        set_child(node, field, key, value)
        self.folded += 1
        return True


def _functions(program):
    """Each function of the program with the list that holds it, ``None`` for an entry point."""
    for functions in [
        program.functions,
        *(getattr(s, "local_functions", None) for s in program_stages(program)),
    ]:
        for function in list(functions or []):
            if isinstance(function, A.FunctionNode):
                yield function, functions
    for stage in program_stages(program):
        if stage.entry_point is not None:
            yield stage.entry_point, None


def _call_table(program):
    """The names that the functions of each name call, whether a loop's condition calls one of them, and the templates
    that ask for the size of a type."""
    calls, conditions, sized = {}, set(), set()
    for function, _functions_of_scope in _functions(program):
        called = calls.setdefault(function.name, set())
        for node in _bodies(function):
            if isinstance(node, A.FunctionCallNode):
                called.add(call_name(node))
                if call_name(node) in SIZEOF_LAYOUTS and function.generic_params:
                    sized.add(function.name)
            elif isinstance(node, _LOOPS) and isinstance(node.condition, A.ASTNode):
                conditions.update(
                    call_name(inner)
                    for inner in node.condition.walk()
                    if isinstance(inner, A.FunctionCallNode)
                )
    return calls, not conditions.isdisjoint(calls), sized


def _bodies(function):
    body = function.body if isinstance(function.body, list) else [function.body]
    for statement in body:
        if isinstance(statement, A.ASTNode):
            yield from statement.walk()


def _reached(calls, name):
    """The functions that a call of ``name`` may call."""
    reached, waiting = set(), [name]
    while waiting:
        for called in calls.get(waiting.pop(), ()):
            if called in calls and called not in reached:
                reached.add(called)
                waiting.append(called)
    return reached


def _live_names(program, target):
    """The functions that an entry point or a global value reaches, or that a Metal host finds by name. The members of
    unused structure templates may name others."""
    host_finds = str(target or "").lower() == "metal"
    names, roots, entries = {}, set(), False
    for function, functions in _functions(program):
        names.setdefault(function.name, set()).update(
            node.name if isinstance(node, A.IdentifierNode) else call_name(node)
            for node in _bodies(function)
            if isinstance(node, (A.IdentifierNode, A.FunctionCallNode))
        )
        if functions is None or _is_function_form_entry(function):
            entries = True
            roots.add(function.name)
        elif host_finds and is_host_function(function):
            roots.add(function.name)
        elif (getattr(function, "annotations", None) or {}).get(
            "explicit_specialization"
        ):
            roots.add(function.name)
    if not entries:
        return set(names)
    for scope in (program, *program_stages(program)):
        for field in ("global_variables", "local_variables", "constants"):
            for declaration in getattr(scope, field, None) or []:
                for node in declaration.walk():
                    if isinstance(node, A.IdentifierNode) and node.name in names:
                        roots.add(node.name)
                    elif isinstance(node, A.FunctionCallNode):
                        roots.add(call_name(node))
    return roots.union(*(_reached(names, name) for name in roots))
