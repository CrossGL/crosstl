"""Static call graph of a CrossGL program, and the recursion refusal for targets that forbid recursion.

Vulkan SPIR-V (VUID-StandaloneSpirv-None-04634) and WGSL (section 5) forbid static recursion, and slangc refuses it
for each GPU target it compiles Slang to (error E55201). Metal allows recursive
calls only in kernel functions from Metal 2.4, and only to the call-stack depth the host sets on the pipeline
(``maxCallStackDepth``, default 1); a translated artifact cannot carry that setting, and a deeper recursion hangs the
GPU (conformance case ``u_recursion``). These targets therefore refuse any cycle in the static call graph with a
:class:`RecursionUnsupportedError` before code generation, instead of emitting the cycle unchanged.

The graph has one node per function declaration: program functions, stage-local functions and stage entry points,
in declaration order. A call by name has an edge to every declaration of that name whose arity accepts the call;
among several, overload resolution keeps those whose parameter types equal the argument types the hub type scope
infers, then those with the same lane counts. Among those, arguments without a value type (matrices, cooperative
matrices, arrays, structures) keep the overloads whose parameters declare the argument's declared type, when any
do. Overloads that cannot be told apart all receive an edge.
Calls through member access, function values and built-ins have no user-declared callee and no edge.

Before refusing, a function whose self calls are all tail calls is rewritten as a loop (:mod:`.tail_calls`), and a call
whose guard rules out the branch that calls back gets a copy of its callee without that branch
(:mod:`.guarded_recursion`); only the cycles that remain afterwards are refused.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, SourceSpan, TranslationDiagnostic
from ..semantics.hub_types import TypeScope, call_name, type_from_node
from ..semantics.rewrite import child_slots, get_child
from .guarded_recursion import unroll_guarded_calls
from .tail_calls import lower_self_tail_calls

__all__ = [
    "RECURSION_FREE_TARGETS",
    "CallGraph",
    "RecursionUnsupportedError",
    "end_guarded_recursion",
    "validate_recursion_free",
]

RECURSION_FREE_TARGETS = {
    "vulkan": (
        "Vulkan forbids static recursion: the static function-call graph for an entry point must not contain "
        "cycles (VUID-StandaloneSpirv-None-04634)"
    ),
    "wgsl": (
        "WGSL forbids recursion: functions must not be recursive, either directly or indirectly (WGSL section 5)"
    ),
    "metal": (
        "Metal allows recursive calls only in kernel functions (MSL 2.4 and later) and only to the call-stack depth "
        "the host sets on the pipeline (maxCallStackDepth, default 1); the translated artifact cannot carry that "
        "depth, and exceeding it hangs the GPU"
    ),
    "slang": (
        "slangc rejects recursion for every GPU target it compiles Slang to, SPIR-V, DXIL, Metal and WGSL among them "
        "(error E55201, 'recursion not allowed')"
    ),
}

# Each round removes at least one branch from a copy of a function on a cycle.
_MAX_GUARDED_ROUNDS = 16


class RecursionUnsupportedError(TranslationDiagnostic):
    """The program's static call graph has a cycle, and the target cannot execute recursion."""

    def __init__(self, target, cycle, *, source_location=None):
        self.cycle = tuple(cycle)
        self.reason_code = "recursive-call-cycle"
        self.source_location = source_location
        self.missing_capabilities = (f"{target}.function-recursion",)
        cycle_text = " -> ".join(self.cycle)
        super().__init__(
            f"recursive call cycle '{cycle_text}': {RECURSION_FREE_TARGETS[target]}",
            span=_span(source_location),
            target=target,
            code=f"{CODE_PREFIX}{target}-recursion-unsupported",
        )


def _span(location):
    if location is None:
        return None
    if isinstance(location, dict):
        value = location.get
    else:

        def value(key, default=None):
            return getattr(location, key, default)

    line = value("line")
    if not isinstance(line, int):
        return None
    column = value("column")
    return SourceSpan(
        value("file"), line, column if isinstance(column, int) and column > 0 else 1
    )


def _stage_functions(program):
    stages = getattr(program, "stages", None) or {}
    for stage in stages.values() if isinstance(stages, dict) else stages:
        yield stage, list(getattr(stage, "local_functions", None) or [])
        entry = getattr(stage, "entry_point", None)
        if isinstance(entry, A.FunctionNode):
            yield stage, [entry]


def _parameter_type(parameter):
    declared = getattr(parameter, "param_type", None)
    return declared if declared is not None else getattr(parameter, "var_type", None)


def _declared_key(node):
    """A structural key of a declared type, ignoring references and fragment annotations; ``None`` if unknown."""
    if isinstance(node, A.ReferenceType):
        return _declared_key(node.referenced_type)
    value = type_from_node(node)
    if value is not None:
        return ("value", value.kind, value.bits, value.lanes)
    if isinstance(node, A.CooperativeMatrixType):
        element = _declared_key(node.element_type)
        return ("cooperative", element, repr(node.rows), repr(node.cols), node.scope)
    if isinstance(node, A.MatrixType):
        element = _declared_key(node.element_type)
        return ("matrix", element, repr(node.rows), repr(node.cols))
    if isinstance(node, A.ArrayType):
        return ("array", _declared_key(node.element_type), repr(node.size))
    if isinstance(node, A.PointerType):
        return ("pointer", _declared_key(node.pointee_type))
    if isinstance(node, (A.NamedType, A.PrimitiveType)):
        generic = tuple(
            _declared_key(argument)
            for argument in getattr(node, "generic_args", None) or []
        )
        if None in generic:
            return None
        return ("named", node.name, generic)
    return None


def _generic_arguments(node):
    if isinstance(node, A.ReferenceType):
        node = node.referenced_type
    return list(getattr(node, "generic_args", None) or [])


def _arity(function):
    parameters = list(getattr(function, "parameters", None) or [])
    required = sum(
        1
        for parameter in parameters
        if getattr(parameter, "default_value", None) is None
    )
    return required, len(parameters)


class CallGraph:
    """Functions in declaration order, and for each one the sorted indices of the functions it may call."""

    def __init__(self, program):
        self.program = program
        self.functions: list = []
        self._scopes: list = []
        seen: set[int] = set()
        for function in getattr(program, "functions", None) or []:
            if isinstance(function, A.FunctionNode):
                self._add(function, None, seen)
        for stage, functions in _stage_functions(program):
            for function in functions:
                self._add(function, stage, seen)
        self.by_name: dict[str, list[int]] = {}
        for index, function in enumerate(self.functions):
            self.by_name.setdefault(function.name, []).append(index)
        self.scope = TypeScope(program)
        self._declare_globals(program)
        self.edges: list[dict[int, object]] = [{} for _ in self.functions]
        # Every call of each function by callee, and the callee indices each call node resolves to.
        self.call_sites: list[dict[int, list]] = [{} for _ in self.functions]
        self.resolutions: dict[int, tuple[int, ...]] = {}
        for index, function in enumerate(self.functions):
            self._collect(index, function)

    def _add(self, function, stage, seen):
        if function is None or not getattr(function, "name", None):
            return
        # A module helper can appear again in several stage lists. Keep its
        # first scope and every distinct declaration of an overload.
        identity = id(function)
        if identity in seen:
            return
        seen.add(identity)
        self.functions.append(function)
        self._scopes.append(stage)

    def stage_of(self, index):
        """The stage that declares function ``index`` (its entry point or a stage-local function), or ``None``."""
        return self._scopes[index]

    def _declare_globals(self, program):
        scope = self.scope
        for constant in getattr(program, "constants", None) or []:
            scope.declare(constant.name, constant.const_type)
        for variable in getattr(program, "global_variables", None) or []:
            scope.declare(variable.name, variable.var_type)
            scope.declare_block_members(variable)
        for cbuffer in getattr(program, "cbuffers", None) or []:
            scope.declare_cbuffer(cbuffer)

    # Collection -----------------------------------------------------------------------------------------------
    def _collect(self, index, function):
        if getattr(function, "body", None) is None:
            return
        scope = self.scope
        scope.push()
        stage = self._scopes[index]
        if stage is not None:
            for variable in getattr(stage, "local_variables", None) or []:
                scope.declare(variable.name, variable.var_type)
                scope.declare_block_members(variable)
            for cbuffer in getattr(stage, "local_cbuffers", None) or []:
                scope.declare_cbuffer(cbuffer)
        scope.push()
        for parameter in function.parameters or []:
            scope.declare(getattr(parameter, "name", None), _parameter_type(parameter))
        self._walk(function.body, index)
        scope.pop()
        scope.pop()

    def _walk(self, node, caller):
        if isinstance(node, (A.FunctionNode, A.StructNode)):
            return
        scoped = isinstance(node, (A.BlockNode, A.ForNode))
        if scoped:
            self.scope.push()
        for field, key in list(child_slots(node)):
            self._walk(get_child(node, field, key), caller)
        if isinstance(node, A.VariableNode):
            self.scope.declare(node.name, node.var_type)
        elif isinstance(node, A.FunctionCallNode):
            callees = [
                callee
                for callee in self._callees(node)
                if not self._unwraps(self.functions[caller], callee, node)
            ]
            self.resolutions[id(node)] = tuple(callees)
            for callee in callees:
                self.edges[caller].setdefault(callee, node)
                self.call_sites[caller].setdefault(callee, []).append(node)
        if scoped:
            self.scope.pop()

    def _callees(self, call):
        if not isinstance(call.function, (A.IdentifierNode, str)):
            return []
        candidates = self.by_name.get(call_name(call), [])
        if not candidates:
            return []
        arguments = list(call.arguments or [])
        candidates = [
            index
            for index in candidates
            if _arity(self.functions[index])[0]
            <= len(arguments)
            <= _arity(self.functions[index])[1]
        ]
        if len(candidates) < 2:
            return candidates
        argument_types = [self.scope.infer(argument) for argument in arguments]
        argument_nodes = [self._argument_node(argument) for argument in arguments]
        for exact in (True, False):
            matching = [
                index
                for index in candidates
                if self._accepts(self.functions[index], argument_types, exact)
            ]
            if matching:
                declared = [
                    index
                    for index in matching
                    if self._declared_accepts(
                        self.functions[index], argument_types, argument_nodes
                    )
                    and not self._takes_structure(self.functions[index], argument_types)
                ]
                return declared or matching
        return candidates

    def _unwraps(self, caller, callee, call):
        """Whether ``call`` passes a ``T`` out of the caller's ``Pair<T>`` for a parameter that is a ``Pair<T>`` too.

        ``shuffle(Pair<T> p)`` that calls ``shuffle(p.value)`` reaches another instantiation, or overload, with every
        call: the type gets smaller each time, so this is no recursion.
        """
        names = {
            str(getattr(parameter, "name", parameter))
            for parameter in getattr(caller, "generic_params", None) or []
        }
        if not names:
            return False
        wrapped = set()
        for parameter in caller.parameters or []:
            for argument in _generic_arguments(_parameter_type(parameter)):
                if getattr(argument, "name", None) in names:
                    wrapped.add(argument.name)
        if not wrapped:
            return False
        for parameter, argument in zip(
            self.functions[callee].parameters or [], call.arguments or []
        ):
            if not _generic_arguments(_parameter_type(parameter)):
                continue
            passed = self._argument_node(argument) or self._generic_member(argument)
            if type_from_node(passed) is not None or (
                getattr(passed, "name", None) in wrapped
                and not _generic_arguments(passed)
            ):
                return True
        return False

    def _generic_member(self, expression):
        """The type that a structure template declares for the member ``expression`` reads, or ``None``."""
        if not isinstance(expression, A.MemberAccessNode):
            return None
        owner = self.scope.node_type(expression.object_expr)
        if not _generic_arguments(owner):
            return None
        members = self.scope.structs.get(getattr(owner, "name", None)) or {}
        return members.get(expression.member)

    def _argument_node(self, argument):
        """The declared type of an argument; ``Pair(x, y)`` constructs a ``Pair``."""
        declared = self.scope.node_type(argument)
        if declared is None and isinstance(argument, A.FunctionCallNode):
            name = call_name(argument)
            if name in self.scope.structs and name not in self.by_name:
                return A.NamedType(name)
        return declared

    def _takes_structure(self, function, argument_types):
        """Whether a number or vector meets a parameter that is a structure, as in ``put(v.y)`` with ``put(A v)``."""
        return any(
            argument_type is not None
            and getattr(_parameter_type(parameter), "name", None) in self.scope.structs
            for parameter, argument_type in zip(
                function.parameters or [], argument_types
            )
        )

    @staticmethod
    def _declared_accepts(function, argument_types, argument_nodes):
        """Whether no named argument's declared type contradicts a parameter where value types cannot tell.

        Matrices, cooperative matrices, arrays and structures have no value type, so ``_accepts`` lets them match
        any parameter. Their declared types still separate overloads: a ``CooperativeMatrix<float, 8, 8>`` local
        does not bind to a ``vec2`` reference. Positions where both sides have value types are left to ``_accepts``.
        """
        for parameter, argument_type, node in zip(
            function.parameters or [], argument_types, argument_nodes
        ):
            declared = _parameter_type(parameter)
            if node is None or declared is None:
                continue
            if argument_type is not None and type_from_node(declared) is not None:
                continue
            expected, actual = _declared_key(declared), _declared_key(node)
            if expected is not None and actual is not None and expected != actual:
                return False
        return True

    @staticmethod
    def _accepts(function, argument_types, exact):
        """Whether no inferred argument type contradicts a parameter: same type if ``exact``, else same lanes."""
        for parameter, argument_type in zip(function.parameters or [], argument_types):
            declared = _parameter_type(parameter)
            parameter_type = type_from_node(declared)
            if parameter_type is None and isinstance(declared, A.MatrixType):
                if argument_type is not None:
                    # No scalar or vector converts to a matrix.
                    return False
                continue
            if parameter_type is None or argument_type is None:
                continue
            if exact and parameter_type != argument_type:
                return False
            if parameter_type.lanes != argument_type.lanes:
                return False
        return True

    def self_calls(self, index):
        """The calls function ``index`` makes to itself, or ``None`` if one of them may resolve to another function.

        A body-less declaration whose parameters declare the same types is a prototype of the function, not another
        candidate.
        """
        calls = self.call_sites[index].get(index)
        if not calls:
            return None
        signature = self._signature(self.functions[index])
        for call in calls:
            for callee in self.resolutions.get(id(call), ()):
                other = self.functions[callee]
                if callee == index:
                    continue
                if getattr(other, "body", None) is not None or signature is None:
                    return None
                if self._signature(other) != signature:
                    return None
        return calls

    def self_call_nodes(self):
        """The call nodes that may reach the function they stand in, by ``id``."""
        return {
            id(call): call
            for index, sites in enumerate(self.call_sites)
            for call in sites.get(index, ())
        }

    @staticmethod
    def _signature(function):
        keys = tuple(
            _declared_key(_parameter_type(parameter))
            for parameter in function.parameters or []
        )
        return None if None in keys else keys

    # Cycles ---------------------------------------------------------------------------------------------------
    def find_cycle(self):
        """The first cycle in a depth-first search in declaration order: ``(function indices, closing call)``."""
        state = [0] * len(self.functions)  # 0 unvisited, 1 on the stack, 2 done
        stack: list[int] = []
        for root in range(len(self.functions)):
            if state[root]:
                continue
            found = self._search(root, state, stack)
            if found is not None:
                return found
        return None

    def _search(self, root, state, stack):
        state[root] = 1
        stack.append(root)
        pending = [iter(sorted(self.edges[root]))]
        while pending:
            source = stack[-1]
            target = next(pending[-1], None)
            if target is None:
                pending.pop()
                state[stack.pop()] = 2
                continue
            if state[target] == 1:
                cycle = stack[stack.index(target) :] + [target]
                return cycle, self.edges[source][target]
            if state[target] == 0:
                state[target] = 1
                stack.append(target)
                pending.append(iter(sorted(self.edges[target])))
        return None


def _end_guarded_cycles(program, graph, found):
    for _ in range(_MAX_GUARDED_ROUNDS):
        if found is None or not unroll_guarded_calls(graph, found[0]):
            break
        graph = CallGraph(program)
        found = graph.find_cycle()
    return graph, found


def end_guarded_recursion(program):
    """Unroll the call cycles of ``program`` that the guards of their calls end (:mod:`.guarded_recursion`), for a
    target that refuses the others itself. Returns the call graph that is left."""
    if not isinstance(program, A.ShaderNode):
        return None
    graph = CallGraph(program)
    return _end_guarded_cycles(program, graph, graph.find_cycle())[0]


def validate_recursion_free(program, target):
    """Make ``program`` recursion-free for ``target``, or raise :class:`RecursionUnsupportedError`.

    Targets that forbid recursion get self tail calls rewritten as loops in place; any cycle that remains raises.
    """
    if target not in RECURSION_FREE_TARGETS or not isinstance(program, A.ShaderNode):
        return
    graph = CallGraph(program)
    found = graph.find_cycle()
    if found is not None and lower_self_tail_calls(graph):
        graph = CallGraph(program)
        found = graph.find_cycle()
    graph, found = _end_guarded_cycles(program, graph, found)
    if found is None:
        return
    indices, call = found
    raise RecursionUnsupportedError(
        target,
        [graph.functions[index].name for index in indices],
        source_location=getattr(call, "source_location", None),
    )
