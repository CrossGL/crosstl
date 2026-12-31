"""Instances of generic functions for the types whose arithmetic passes before the generators write out.

Generators instantiate a generic function for each call when they write it, after every pass has run. A pass that
rewrites the operations of a type cannot see such a body: in ``T scaled<T>(T x) { return exp(x) * T(0.1); }`` nothing
says that ``x`` is a ``half``, whose results SPIR-V and WGSL output round with :mod:`.half`, or a ``double``, whose
``exp`` HLSL has no function for (:mod:`.double_definitions`), so the instance computed in 32 bits.

:func:`instantiate_typed_calls` therefore gives every call whose type arguments include such a type its instance as a
function of its own, and does the same for the calls in that function. The type arguments are the ones the call names
or its arguments deduce (C++ [temp.deduct.call]); an explicit specialization for them is called where the program has
one. The overloads that a target's passes tell apart (:func:`.overloaded_functions.rename_small_overloads` and
``rename_enum_overloads``) need every generic function instantiated that calls them. So do several generic functions
of one name, since the generators know no order among them: a call names the one whose parameters fit the arguments
best and then the most specialized one (:mod:`.generic_specificity`). Calls whose type arguments are not known here are
left to the generators. A literal argument without a suffix is a ``double`` in the C family's sources, and says nothing
about a type argument in others.

A function that is not generic is preferred to an instance when its parameters fit the arguments exactly
([over.match.best]/2). The generators look among the generic functions first, so such a call names a copy of the
function that shares its name with none, for every target.
"""

from __future__ import annotations

import re
from collections import Counter
from itertools import chain

from .. import ast as A
from ..codegen.generic_prototypes import reject_undefined_generic_instantiation
from ..codegen.generic_value_arguments import (
    substitute_value_parameters,
    value_argument_expression,
)
from ..refusals import TargetRefusal
from .binding_constants import _ConstantTable
from .binding_constants import _Unresolved as _NoConstant
from .double_constants import DOUBLE_LITERAL_SOURCES, literal_value
from .empty_constructors import constructs_parameter
from .generic_specificity import (
    generics_to_instantiate,
    most_specialized,
    type_parameter_names,
)
from .hub_types import FLOAT32, HubType, type_from_node
from .libm_binary64 import SOFTWARE_TARGETS
from .narrow_generic_calls import (
    NarrowGenericCalls,
    _binding_from_value,
    _is_narrow,
    _substituted,
    explicit_call_parts,
)
from .overloaded_functions import (
    _EXACT,
    _UNKNOWN,
    _argument_type,
    _Enumeration,
    _rank,
    _signature,
    _spelled,
    enumeration_types,
    separates_overloads,
)
from .rewrite import call, clone, set_child
from .scoped_walk import ScopedWalker, parameter_type, program_stages
from .type_legalizer import mentions

__all__ = ["instantiate_typed_calls", "names_doubles"]

_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
# Of one generic function. Recursion that no specialization ends would go on for ever.
_MAX_INSTANCES = 1024
_HALF, _DOUBLE = ("f", 16), ("f", 64)
# What the passes of each target write out for a type they must see.
_TYPES = {
    "vulkan": frozenset({_HALF, _DOUBLE}),
    "wgsl": frozenset({_HALF, _DOUBLE}),
    "webgl": frozenset({_DOUBLE}),
    "metal": frozenset({_DOUBLE}),
    "directx": frozenset({_DOUBLE}),
    "opengl": frozenset({_DOUBLE}),
    "slang": frozenset({_DOUBLE}),
    # These write a literal beside a ``double`` as one, and a ``float`` with its suffix.
    "cuda": frozenset({_DOUBLE}),
    "hip": frozenset({_DOUBLE}),
    # Its generator does not deduce a type from a conversion to a byte.
    "opencl": frozenset({_DOUBLE, ("i", 8), ("u", 8)}),
}
_KEEP_GENERICS = frozenset({"", "cgl", "crossgl"})


def _metal_double_overloads(functions):
    """Names that need exact argument types before Metal can remove an unused double overload."""
    helpers = [
        f
        for f in functions
        if isinstance(f, A.FunctionNode) and not f.generic_params and f.body is not None
    ]
    counts = Counter(f.name for f in helpers)
    double = HubType("f", 64)
    return {
        f.name
        for f in helpers
        if counts[f.name] > 1
        and any(
            isinstance(getattr(p, "param_type", None), A.PrimitiveType)
            and type_from_node(p.param_type) == double
            for p in f.parameters or ()
        )
    }


def _group_variables(program):
    """The names of the workgroup's variables, which Metal's generator hands to functions, but not to generic ones."""
    declared = [*(program.global_variables or ())]
    for stage in program_stages(program):
        declared += getattr(stage, "local_variables", None) or ()
    return frozenset(
        variable.name
        for variable in declared
        if "groupshared" in {str(item) for item in variable.qualifiers or ()}
    )


def instantiate_typed_calls(program, source, target, uses_types=True) -> int:
    """Give calls of generic functions for a type that a pass for ``target`` rewrites instances of their own.

    ``uses_types`` is whether the program may name such a type at all. A generic function that no other call names is dropped then. Returns how many functions were added.
    """
    if not isinstance(program, A.ShaderNode):
        return 0
    types = _TYPES.get(target, frozenset()) if uses_types else frozenset()
    generic, plain, constructs = set(), set(), False
    for functions, _ in _function_lists(program):
        for function in functions:
            if isinstance(function, A.FunctionNode):
                (generic if function.generic_params else plain).add(function.name)
                constructs = constructs or constructs_parameter(function, target)
    if not generic:
        return 0
    unresolved = set()
    if target not in _KEEP_GENERICS:
        functions = [f for found, _ in _function_lists(program) for f in found]
        required = (
            _metal_double_overloads(functions)
            if uses_types and target == "metal" and source in {"cuda", "hip"}
            else frozenset()
        )
        shared = _group_variables(program) if target == "metal" else frozenset()
        unresolved = generics_to_instantiate(functions, target, required, shared)
    enumerations = enumeration_types(program)
    if uses_types and target in SOFTWARE_TARGETS and names_doubles(program):
        # Every operand beside a ``double`` needs a known type, the result of ``square(3)`` too.
        types = None
    elif constructs or any(
        separates_overloads(functions, target, enumerations)
        for functions, _ in _function_lists(program)
    ):
        types = None
    elif not (types or generic & plain or unresolved):
        return 0
    calls = _TypedCalls(program, source, target, types, unresolved)
    calls.scope.enumerations = enumerations
    calls.run_program()
    calls.finish()
    return calls.added


def names_doubles(program) -> bool:
    """Whether ``program`` names a type of 64-bit floating-point numbers."""
    return mentions(program, _is_double)


def _function_lists(program):
    yield program.functions, None
    for stage in program_stages(program):
        yield stage.local_functions, stage


class _Unresolved(Exception):
    """The type arguments of a call contradict each other or are not known."""


class _TypedCalls(ScopedWalker):
    """Names the instance in each call; :class:`.NarrowGenericCalls` deduces and clones."""

    infers_locals = True

    def __init__(self, program, source, target, types, unresolved):
        super().__init__(program)
        self.type_parameters = frozenset()
        self.literals_are_doubles = source in DOUBLE_LITERAL_SOURCES
        self.target = target
        self.functions = {}
        self.added = 0
        for functions, _ in _function_lists(program):
            for function in functions:
                if isinstance(function, A.FunctionNode) and not function.generic_params:
                    self.functions.setdefault(function.name, []).append(function)
        lists = list(_function_lists(program))
        self.calls = _Instances(self, lists, types, unresolved)

    def run(self, function, stage):
        self.type_parameters = frozenset(type_parameter_names(function))
        super().run(function, stage)

    def finish(self):
        """Resolve the calls in the instances, which may add more."""
        while self.calls.pending:
            function, stage = self.calls.pending.pop(0)
            self.added += 1
            self.run(function, stage)
        self._drop_replaced()

    def _drop_replaced(self):
        """Remove the functions whose every call names an instance or a copy now."""
        replaced = {id(function): function for function in self.calls.replaced}
        lists = [functions for functions, _ in _function_lists(self.program)]
        entries = [
            stage.entry_point
            for stage in program_stages(self.program)
            if isinstance(stage.entry_point, A.FunctionNode)
        ]
        pending = [f for f in chain(*lists, entries) if id(f) not in replaced]
        named = set()
        while pending:
            for node in pending.pop().walk():
                if isinstance(node, A.FunctionCallNode):
                    named.add(explicit_call_parts(node)[0])
            for key, function in list(replaced.items()):
                if function.name in named:
                    pending.append(replaced.pop(key))
        for functions in lists if replaced else ():
            functions[:] = [f for f in functions if id(f) not in replaced]

    def visit(self, node):
        if isinstance(node, A.FunctionCallNode):
            self.calls.resolve(node)

    # What NarrowGenericCalls asks of the pass it serves.
    def narrow_value(self, argument):
        """The narrow type of a conversion or a call; arithmetic promotes."""
        if isinstance(argument, (A.FunctionCallNode, A.CastNode, A.ConstructorNode)):
            value = self.scope.infer(argument)
            return value if _is_narrow(value) else None
        return None

    def refuse(self, what, _reason, _node):
        raise _Unresolved(what)


class _Instances(NarrowGenericCalls):
    """The deduction and the instances of :class:`.NarrowGenericCalls` for other types than narrow integers."""

    def __init__(self, walker, lists, types, unresolved):
        super().__init__(walker, lists, _narrow_integer)
        self.types = types
        self.unresolved = unresolved
        self.literals_are_floats = False
        self.lists = lists
        self.replaced = []
        self.copies = {}
        self.program = walker.program
        self.constants = None
        self.counts = Counter()

    def resolve(self, node):
        """Name the instance that ``node`` calls when a type argument is one of the wanted types."""
        name, explicit = explicit_call_parts(node)
        if name not in self.generics or not isinstance(
            getattr(node, "function", None), A.IdentifierNode
        ):
            return None
        if self.legalizer.literals_are_doubles:
            self._type_literals(name, node)
        # Overloads are chosen by the literal's own type, which otherwise leaves the type argument open.
        found = name in self.unresolved and self._accepting(name, node, explicit, True)
        found = found or self._accepting(name, node, explicit)
        primaries = [entry[0] for entry in found]
        plain = None if explicit else self._plain_function(name, node, primaries)
        if plain is not None:
            set_child(node, "function", None, A.IdentifierNode(self._copy(plain)))
            return None
        # A generator may also take a function of the same name whose parameters the arguments convert to.
        is_unresolved = (
            name in self.unresolved or self._shares_its_name(name, node)
        ) and not any(self._of_the_caller(bindings) for _, _, bindings in found)
        wanted = [is_unresolved or self._wanted(bindings) for _, _, bindings in found]
        if not any(wanted):
            return None
        entry = self._most_specific(name, found, node)
        if entry is None or not wanted[found.index(entry)]:
            return None
        primary, parameters, bindings = entry
        arguments = tuple(bindings[parameter] for parameter in parameters)
        callee = self._specialization(name, arguments)
        self.replaced.append(primary)
        if callee is None:
            spelled = [bound.spelling for bound in arguments]
            reject_undefined_generic_instantiation(primary, (name, spelled))
            known = len(self.pending)
            callee = self._instance(primary, arguments, bindings, node)
            self.counts[id(primary)] += len(self.pending) - known
            if self.counts[id(primary)] > _MAX_INSTANCES:
                raise TargetRefusal(
                    f"generic function '{name}' calls itself with other template arguments without an end: "
                    f"{_MAX_INSTANCES} instances were made"
                )
            for function, _stage in self.pending[known:]:
                spellings = {key: bound.spelling for key, bound in bindings.items()}
                substitute_value_parameters(function, spellings, name)
                self.legalizer.scope.functions[callee] = function.return_type
        set_child(node, "function", None, A.IdentifierNode(callee))
        node.generic_args = []
        node.generic_suffix_present = False
        return callee

    def _accepting(self, name, node, explicit, literals_are_floats=False):
        """``(function, its type parameters, their bindings)`` for each generic function that accepts the call."""
        self.literals_are_floats = literals_are_floats
        found = []
        for primary in self._candidates(name, len(node.arguments or [])):
            try:
                deduced = self._bindings(primary, node, explicit)
            except _Unresolved:
                continue
            if deduced is not None and set(deduced[0]) <= set(deduced[1]):
                found.append((primary, *deduced))
        self.literals_are_floats = False
        return found

    def _type_literals(self, name, node):
        """Write ``double(0.5)`` for the literal ``0.5`` where a function of this name takes a ``double`` or a ``T``."""
        for index, argument in enumerate(node.arguments or []):
            if not isinstance(literal_value(argument), float):
                continue
            for function in chain(
                self.generics[name], self.legalizer.functions.get(name, ())
            ):
                parameters = function.parameters or []
                if index >= len(parameters):
                    continue
                doubles = {"double", "f64"}
                doubles |= {str(getattr(p, "name", p)) for p in function.generic_params}
                if getattr(parameters[index].param_type, "name", None) in doubles:
                    set_child(node, "arguments", index, call("double", [argument]))
                    break

    def _argument_binding(self, argument):
        if isinstance(literal_value(argument), float):
            return _binding_from_value(FLOAT32) if self.literals_are_floats else None
        scope = self.legalizer.scope
        binding = super()._argument_binding(argument)
        if not scope.enumerations[0] and binding is not None:
            return binding
        known = _argument_type(argument, scope)
        if isinstance(known, _Enumeration) or known in scope.structs:
            return self._type_binding(A.NamedType(str(known)))
        if binding is None and scope.enumerations[0] and isinstance(known, HubType):
            # An operator promoted an enumerator whose declared type has
            # no HubType of its own.
            return _binding_from_value(known)
        return binding

    def _bindings(self, primary, node, explicit):
        """Also binds a value parameter to the number a call names for it, as in ``power<T, N - 1>(x)``."""
        named = [self._number(argument) for argument in explicit]
        return super()._bindings(primary, node, named)

    def _spelled_binding(self, spelling):
        named = self._number(spelling)
        return super()._spelled_binding(getattr(named, "name", named))

    def _number(self, argument):
        """The number that ``argument``, a constant expression, is; any other template argument is returned."""
        if isinstance(argument, A.LiteralNode):
            return A.NamedType(str(argument.value))
        text = str(getattr(argument, "name", argument)).strip()
        if getattr(argument, "generic_args", None) or self._names_parameter(text):
            return argument
        if self.constants is None:
            self.constants = _ConstantTable(self.program)
        if _IDENTIFIER.fullmatch(text):
            declared = self.constants.entries.get(text)
            if not isinstance(declared, tuple) or declared[0] != "const":
                return argument
        expression = value_argument_expression(text)
        if expression is None or isinstance(expression, A.LiteralNode):
            return argument
        try:
            return A.NamedType(str(self.constants.evaluate(expression)))
        except _NoConstant:
            return argument

    def _names_parameter(self, text):
        return not self.legalizer.type_parameters.isdisjoint(_IDENTIFIER.findall(text))

    def _of_the_caller(self, bindings):
        """Whether an argument names a parameter of the function around the call, whose instances name theirs."""
        return any(self._names_parameter(bound.spelling) for bound in bindings.values())

    def _wanted(self, bindings):
        if self.types is None:
            return not self._of_the_caller(bindings)
        return any(
            isinstance(bound.value, HubType)
            and (bound.value.kind, bound.value.bits) in self.types
            for bound in bindings.values()
        )

    def _shares_its_name(self, name, node):
        count = len(node.arguments or [])
        return any(
            len(function.parameters or []) == count
            for function in self.legalizer.functions.get(name, ())
        )

    def _plain_function(self, name, node, primaries):
        """The function without type parameters that ``node`` calls rather than an instance of ``primaries``.

        It takes each argument at least as well as they do ([over.match.best]p2): exactly where their parameter
        names a type parameter, and with a conversion that is not worse where theirs has a type of its own, as for
        the ``7`` in ``f(x, 7)`` between ``f(float, uint)`` and ``f(T, uint)``.
        """
        if not primaries:
            return None
        scope = self.legalizer.scope
        arguments = [_argument_type(item, scope) for item in node.arguments or []]
        needed = []
        for index, argument in enumerate(arguments):
            ranks = [
                (
                    _EXACT
                    if _names_any(
                        parameter_type(primary.parameters[index]),
                        {parameter.name for parameter in primary.generic_params},
                    )
                    else _rank(argument, _signature(primary)[index])
                )
                for primary in primaries
            ]
            # An argument of an unknown type decides nothing.
            needed.append(max(rank or _UNKNOWN for rank in ranks) or _EXACT)
        fitting = [
            function
            for function in self.legalizer.functions.get(name, ())
            if len(function.parameters or []) == len(arguments)
            and all(
                (_rank(argument, parameter) or _UNKNOWN) >= rank
                for argument, parameter, rank in zip(
                    arguments, _signature(function), needed
                )
            )
        ]
        # The definition rather than its prototype.
        return next((f for f in fitting if f.body is not None), None)

    def _copy(self, function):
        """The name of a copy of ``function`` that no generic function shares."""
        if id(function) in self.copies:
            return self.copies[id(function)]
        name, ordinal = f"{function.name}_plain", 1
        while name in self.taken:
            name, ordinal = f"{function.name}_plain_{ordinal}", ordinal + 1
        self.taken.add(name)
        self.copies[id(function)] = name
        copy = clone(function)
        copy.name = name
        for functions, stage in self.lists:
            place = next((i for i, f in enumerate(functions) if f is function), None)
            if place is not None:
                functions.insert(place + 1, copy)
                self.pending.append((copy, stage))
        self.legalizer.scope.functions[name] = function.return_type
        same = _signature(function)
        self.replaced += [
            other
            for other in self.legalizer.functions[function.name]
            if _signature(other) == same
        ]
        return name

    def _most_specific(self, name, found, node):
        """The entry of ``found`` that the call names; ``None`` leaves the choice to the generators."""
        fitting = self._best_fitting(found, node)
        chosen = most_specialized([entry[0] for entry in fitting])
        if chosen is not None:
            return next(entry for entry in fitting if entry[0] is chosen)

        if len(found) == 1:
            return found[0]
        if not any(self._wanted(bindings) for _, _, bindings in found):
            return None

        def bare(entry):
            primary, parameters, _ = entry
            return sum(
                getattr(parameter.param_type, "name", None) in parameters
                for parameter in primary.parameters or []
            )

        found = sorted(found, key=bare)
        if bare(found[0]) != bare(found[1]):
            return found[0]
        raise TargetRefusal(
            f"the call of '{name}' fits several generic functions equally well, and {self.legalizer.target} "
            "output needs to know which one it names"
        )

    def _best_fitting(self, found, node):
        """Those of ``found`` whose parameters, with their types bound, no other one's fit better."""
        scope = self.legalizer.scope
        arguments = [_argument_type(item, scope) for item in node.arguments or []]
        ranked = []
        for entry in found:
            primary, _, bindings = entry
            types = [parameter.param_type for parameter in primary.parameters or []]
            ranks = [
                _fit(argument, _spelled(_substituted(type_, bindings) or type_))
                for argument, type_ in zip(arguments, types)
            ]
            if None not in ranks:
                ranked.append((ranks, entry))
        return [
            entry
            for ranks, entry in ranked
            if not any(
                other != ranks and all(o >= r for o, r in zip(other, ranks))
                for other, _ in ranked
            )
        ]


def _fit(argument, parameter):
    """The rank of a conversion to a parameter type, where arrays and pointers fit as far as deduction knows."""
    rank = _rank(argument, parameter)
    named = all(
        isinstance(t, HubType) or t.isidentifier()
        for t in (argument, parameter)
        if t is not None
    )
    return _UNKNOWN if rank is None and not named else rank


def _is_double(value) -> bool:
    return value is not None and (value.kind, value.bits) == _DOUBLE


def _names_any(declared, names) -> bool:
    """Whether the type ``declared`` is made with one of the type parameters ``names``."""
    pending, seen = [declared], set()
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            if names.intersection(re.findall(r"\w+", item)):
                return True
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
        elif isinstance(item, A.ASTNode) and id(item) not in seen:
            seen.add(id(item))
            pending.extend(
                value for field, value in vars(item).items() if field != "parent"
            )
    return False


def _narrow_integer(type_or_spelling):
    value = type_from_node(type_or_spelling)
    return value if _is_narrow(value) else None
