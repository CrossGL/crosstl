"""Functions that return a pointer or a reference, for targets without either.

``device P* at(device P* base, uint i) { return base + i; }`` is a common accessor in Metal, CUDA and OpenCL C headers.
HLSL, GLSL, WGSL and logical SPIR-V have no pointer to return, and the passes that write pointers as a buffer and an
index (:mod:`.memory_pointers`) follow a pointer through parameters and locals, not out of a function, so a program
with such a function was refused. :func:`inline_pointer_functions` replaces each call of a function that only returns
an expression of its parameters by that expression, where the pointer it makes is used in place. Scalar arguments are
converted to the parameter's type, as the call would. A function that returns one of several pointers, ``if (i < 0)
return p; return p + i;``, returns the choice ``i < 0 ? p : p + i``.

No target but Metal has a function that returns a texture, a sampler or an image either. :func:`inline_resource_functions`
replaces its calls alike.

A function that searches memory for what it returns is changed by :mod:`.returned_offsets` instead.

A call stays when the function is overloaded, generic or does anything besides returning, or when an argument has an
effect that would happen more or less than once. A function that no call names any more is dropped.

``thread float& at(thread float* p, int i) { return p[i]; }`` returns a reference, which CrossGL writes as the value
type. Its calls are replaced as well when one of them is written to (``at(p, 2) = 5.0;``), for every target: the value
a call returns cannot be assigned. A function that returns one of its references, ``return a > b ? a : b;``, makes a
write to the choice, see :mod:`.conditional_places`. A written call that has to stay is refused.
"""

from __future__ import annotations

from collections import Counter

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .builtin_input_reads import stage_entries
from .hub_types import call_name, iter_functions, iter_structs, type_from_node
from .opaque_structs import _is_opaque
from .returned_offsets import return_offsets
from .rewrite import (
    call,
    child_slots,
    clone,
    get_child,
    is_pure,
    iter_subtree_nodes,
    set_child,
)
from .scoped_walk import program_stages

__all__ = [
    "TARGETS",
    "WrittenCallError",
    "inline_pointer_functions",
    "inline_resource_functions",
]

TARGETS = frozenset(
    {
        "directx",
        "hlsl",
        "dx11",
        "dx12",
        "d3d11",
        "d3d12",
        "opengl",
        "glsl",
        "webgl",
        "gles",
        "essl",
        "vulkan",
        "spirv",
        "wgsl",
        "slang",
        "rust",
    }
)
_CARRYING = frozenset({"cgl", "crossgl"})
# Accessors that call accessors are resolved this deep; a deeper chain is a recursion.
_DEPTH = 16
# Null pointers are names without a declaration.
_NULL = ("nullptr", "NULL")
# A choice written out in place of a call names at most this many variables.
_LONGEST = 64


class WrittenCallError(TranslationDiagnostic):
    """A write to the value a function returns, which no target can store."""

    code = f"{CODE_PREFIX}written-call"


def inline_pointer_functions(program, target) -> int:
    """Replace the calls of functions that only return a pointer or reference; returns how many."""
    target = str(target or "").lower()
    if target in _CARRYING or not isinstance(program, A.ShaderNode):
        return 0
    accessors = _accessors(program, target in TARGETS)
    replaced = _inline_all(program, accessors) if accessors else 0
    if target in TARGETS and any(entry for _, entry, _, _ in stage_entries(program)):
        # A header's functions that this program does not call are no reason to refuse it.
        _drop_uncalled(
            program,
            [
                function
                for function in iter_functions(program)
                if isinstance(function.return_type, A.PointerType)
            ],
        )
    if target in TARGETS:
        replaced += return_offsets(program)
    _refuse_written_calls(program, target)
    return replaced


def inline_resource_functions(program) -> int:
    """Replace the calls of functions that only return a texture, a sampler or an image; returns how many."""
    candidates = [f for f in iter_functions(program) if _is_opaque(f.return_type)]
    if not candidates:
        return 0
    # A non-resource overload with the same name also makes a call ambiguous.
    names = Counter(f.name for f in iter_functions(program))
    accessors = {}
    for function in candidates:
        if names[function.name] == 1:
            value = _returned(function, chooses=True)
            if value is not None:
                accessors[function.name] = (function, value)
    return _inline_all(program, accessors, drop_unused=True) if accessors else 0


def _inline_all(program, accessors, *, drop_unused=False):
    replaced = 0
    for _round in range(_DEPTH):
        found = sum(
            _inline(function, accessors) for function in iter_functions(program)
        )
        if not found:
            break
        replaced += found
    # A target without resource returns also needs unused accessors removed,
    # even when there were no calls to inline.
    if replaced or drop_unused:
        _drop_uncalled(program, [function for function, _value in accessors.values()])
    return replaced


def _accessors(program, returns_pointers):
    """Name -> ``(function, returned expression)`` for the functions whose calls can be replaced."""
    named = {}
    for function in iter_functions(program):
        named.setdefault(function.name, []).append(function)
    accessors = {}
    written = set()
    for function in iter_functions(program):
        _written_calls(function, written)
    written |= _referenced_calls(program)
    shared = _shared_names(program)
    for name, functions in named.items():
        function = functions[0]
        pointer = isinstance(function.return_type, (A.PointerType, A.ReferenceType))
        if len(functions) > 1 or not (returns_pointers if pointer else name in written):
            continue
        value = _returned(function, shared, chooses=True)
        if value is not None and (pointer or _is_place(value, function)):
            accessors[name] = (function, value)
    return accessors


def _written_calls(node, found, ignored=()):
    """Add the names of the functions whose calls ``node`` assigns, steps or takes the address of."""
    target = None
    if isinstance(node, A.AssignmentNode):
        target = node.target
    elif isinstance(node, A.UnaryOpNode) and (
        node.operator in ("++", "--", "&") and node.operator not in ignored
    ):
        target = node.operand
    while isinstance(target, (A.MemberAccessNode, A.ArrayAccessNode)):
        target = (
            target.object_expr
            if isinstance(target, A.MemberAccessNode)
            else target.array_expr
        )
    if isinstance(target, A.FunctionCallNode):
        found.add(call_name(target))
    for field, key in child_slots(node):
        _written_calls(get_child(node, field, key), found, ignored)


def _referenced_calls(program):
    """The names of the functions whose calls are given to ``inout`` parameters or named by local references."""
    changing = {}
    for function in iter_functions(program):
        for position, parameter in enumerate(function.parameters or []):
            if "inout" in (getattr(parameter, "qualifiers", None) or []):
                changing.setdefault(function.name, set()).add(position)
    found = set()
    for function in iter_functions(program):
        for node in iter_subtree_nodes(function.body):
            if isinstance(node, A.VariableNode):
                named = isinstance(node.var_type, A.ReferenceType)
                places = [node.initial_value] if named else []
            elif isinstance(node, A.FunctionCallNode):
                given = changing.get(call_name(node), ())
                places = [
                    argument
                    for position, argument in enumerate(node.arguments or [])
                    if position in given
                ]
            else:
                continue
            for place in places:
                while isinstance(place, (A.MemberAccessNode, A.ArrayAccessNode)):
                    member = isinstance(place, A.MemberAccessNode)
                    place = place.object_expr if member else place.array_expr
                if isinstance(place, A.FunctionCallNode):
                    found.add(call_name(place))
    return found


def _refuse_written_calls(program, target):
    """Refuse an assignment to a call of a function that returns a number, a vector, a matrix or a structure."""
    written = set()
    functions = {}
    for function in iter_functions(program):
        _written_calls(function, written, ("&",))
        functions.setdefault(function.name, []).append(function)
    written |= _referenced_calls(program)
    structures = {struct.name for struct in iter_structs(program)}
    for name in sorted(written & set(functions)):
        if all(
            type_from_node(f.return_type) is not None
            or getattr(f.return_type, "name", None) in structures
            for f in functions[name]
        ):
            raise WrittenCallError(
                f"the value {name}() returns is changed, and {name} is not a function that only returns an element or "
                "a member of what its parameters refer to; write through the parameter instead",
                target=target,
            )


def _is_place(value, function):
    """Whether ``value`` can be assigned: a reference parameter, an element, a member, what a pointer points at, or a
    choice of such."""
    if isinstance(value, A.TernaryOpNode):
        return all(
            _is_place(side, function) for side in (value.true_expr, value.false_expr)
        )
    if isinstance(value, A.IdentifierNode):
        return any(
            parameter.name == value.name
            and "inout" in (getattr(parameter, "qualifiers", None) or [])
            for parameter in function.parameters or []
        )
    return isinstance(value, (A.ArrayAccessNode, A.MemberAccessNode)) or (
        isinstance(value, A.UnaryOpNode) and value.operator == "*"
    )


def _shared_names(program):
    """The variables outside functions whose names mean the same in every function."""
    local = set()
    for function in iter_functions(program):
        local.update(parameter.name for parameter in function.parameters or [])
        if function.body is not None:
            _declared_names(function.body, local)
    return {variable.name for variable in program.global_variables or []} - local


def _declared_names(node, found):
    if isinstance(node, A.VariableNode):
        found.add(node.name)
    for field, key in child_slots(node):
        _declared_names(get_child(node, field, key), found)


def _returned(function, shared=frozenset(), chooses=False):
    """The expression ``function`` returns, if it names only its parameters and ``shared`` names and has no effect.

    Locals declared on the way to the ``return`` are written out: ``uint j = i * 2; return p[j];`` returns ``p[i * 2]``.
    With ``chooses``, ``if (c) return a; return b;`` returns ``c ? a : b``.
    """
    if getattr(function, "generic_params", None):
        return None
    known = dict.fromkeys([*shared, *_NULL])
    known.update((parameter.name, None) for parameter in function.parameters or [])
    value = _value_of(getattr(function, "body", None), known, chooses)
    if value is None or len(_identifiers(A.ReturnNode(value))) > _LONGEST:
        return None
    return value


def _value_of(body, known, chooses):
    """What the statements of ``body`` return, where ``known`` has the values of the names declared before them."""
    known = dict(known)
    steps = _reached(body)
    for position, step in enumerate(steps):
        if isinstance(step, A.ReturnNode):
            return step.value and _written_out(_chosen(step.value), known)
        if isinstance(step, A.IfNode) and chooses:
            otherwise = _statements(step.else_branch)
            rest = steps[position + 1 :]
            if rest and any(isinstance(inner, A.VariableNode) for inner in otherwise):
                return None
            condition = is_pure(step.condition) and _written_out(step.condition, known)
            taken = condition and _value_of(step.then_branch, known, chooses)
            other = taken and _value_of(otherwise + rest, known, chooses)
            return A.TernaryOpNode(condition, taken, other) if other else None
        value = getattr(step, "initial_value", None)
        if (
            not isinstance(step, A.VariableNode)
            or value is None
            or step.name in known
            or "static" in (step.qualifiers or [])
            or not is_pure(value)
        ):
            return None
        value = _written_out(value, known)
        known[step.name] = value and _as_type(step.var_type, value)
        if known[step.name] is None:
            return None
    return None


def _statements(body):
    if isinstance(body, A.BlockNode):
        body = body.statements
    if body is None:
        return []
    return list(body) if isinstance(body, (list, tuple)) else [body]


def _reached(body):
    """The statements of ``body`` that run, with each ``if`` on ``true`` or ``false`` replaced by the branch it takes.

    A function template with a ``bool`` parameter leaves such an ``if``: ``if (true) { return p[i]; } return p[j];``.
    """
    reached = []
    for statement in _statements(body):
        taken = _truth(statement.condition) if isinstance(statement, A.IfNode) else None
        if taken is None:
            reached.append(statement)
        else:
            branch = _reached(statement.then_branch if taken else statement.else_branch)
            if any(isinstance(inner, A.VariableNode) for inner in branch):
                # Its locals may hide names that are used after it.
                return []
            reached.extend(branch)
        if reached and isinstance(reached[-1], A.ReturnNode):
            break
    return reached


def _chosen(value):
    """The operand a conditional expression on ``true`` or ``false`` gives, or ``value`` for anything else."""
    while isinstance(value, A.TernaryOpNode):
        taken = _truth(value.condition)
        if taken is None:
            break
        value = value.true_expr if taken else value.false_expr
    return value


def _choose(node):
    """Replace the conditional expressions in ``node`` on ``true`` or ``false`` by the operand they give."""
    for field, key in _value_slots(node):
        child = _chosen(get_child(node, field, key))
        set_child(node, field, key, child)
        _choose(child)


def _truth(condition):
    """``True`` or ``False`` for that literal, ``None`` for a condition that has to be evaluated."""
    if not isinstance(condition, A.LiteralNode):
        return None
    return {"true": True, "false": False}.get(str(condition.value).lower())


def _written_out(value, known):
    """``value`` with the locals of ``known`` replaced, or ``None`` when it names anything ``known`` does not hold."""
    holder = A.ReturnNode(clone(value))
    if any(name.name not in known for name in _identifiers(holder)):
        return None
    _substitute(holder, {name: local for name, local in known.items() if local})
    return holder.value


def _as_type(declared, value):
    """``value`` as passing it to a ``declared`` parameter or local makes it, or ``None`` for a type not handled."""
    if isinstance(declared, (A.PointerType, A.ReferenceType)) or _is_buffer(declared):
        return value
    if not isinstance(declared, (A.PrimitiveType, A.NamedType)):
        return None
    if type_from_node(declared) is None:
        # The members of a structure are read where it lies: what is returned changes nothing.
        return value if _is_variable_part(value) else None
    return value if isinstance(value, A.LiteralNode) else call(declared.name, [value])


def _is_variable_part(value):
    """Whether ``value`` is a variable, or a member or an element of one."""
    while isinstance(value, (A.MemberAccessNode, A.ArrayAccessNode)):
        member = isinstance(value, A.MemberAccessNode)
        value = value.object_expr if member else value.array_expr
    return isinstance(value, A.IdentifierNode)


def _value_slots(node):
    """The children of ``node``, without the name of the function it calls."""
    callee = isinstance(node, A.FunctionCallNode)
    return [
        (field, key)
        for field, key in child_slots(node)
        if not (callee and field in ("function", "name"))
    ]


def _identifiers(node):
    found = []
    for field, key in _value_slots(node):
        child = get_child(node, field, key)
        if isinstance(child, A.IdentifierNode):
            found.append(child)
        else:
            found.extend(_identifiers(child))
    return found


def _inline(node, accessors):
    replaced = 0
    for field, key in list(child_slots(node)):
        child = get_child(node, field, key)
        replaced += _inline(child, accessors)
        if not isinstance(child, A.FunctionCallNode):
            continue
        accessor = accessors.get(call_name(child))
        if accessor is None:
            continue
        expression = _expression(child, *accessor)
        if expression is not None:
            set_child(node, field, key, expression)
            replaced += 1
    return replaced


def _expression(node, function, value):
    """``value`` with the arguments of the call ``node`` for the parameters, or ``None`` when the call has to stay."""
    parameters = list(function.parameters or [])
    arguments = list(node.arguments or [])
    if len(parameters) != len(arguments):
        return None
    holder = A.ReturnNode(clone(value))
    named = [identifier.name for identifier in _identifiers(holder)]
    effects = 0
    given = {}
    for parameter, argument in zip(parameters, arguments):
        if not is_pure(argument):
            # Evaluated exactly once, as the call would, if it is named once and always reached.
            effects += 1
            if named.count(parameter.name) != 1 or _has_branch(holder) or effects > 1:
                return None
        if "inout" not in (parameter.qualifiers or []):
            argument = _as_type(parameter.param_type, argument)
        if argument is None:
            return None
        given[parameter.name] = argument
    _substitute(holder, given)
    _choose(holder)
    return holder.value


def _has_branch(node):
    """Whether ``node`` evaluates an operand only sometimes."""
    if isinstance(node, A.TernaryOpNode) or (
        isinstance(node, A.BinaryOpNode) and node.operator in ("&&", "||")
    ):
        return True
    return any(
        _has_branch(get_child(node, field, key)) for field, key in child_slots(node)
    )


def _is_buffer(type_node):
    return "StructuredBuffer" in str(getattr(type_node, "name", ""))


def _substitute(node, given):
    for field, key in _value_slots(node):
        child = get_child(node, field, key)
        if isinstance(child, A.IdentifierNode):
            if child.name in given:
                set_child(node, field, key, clone(given[child.name]))
        else:
            _substitute(child, given)


def _drop_uncalled(program, functions):
    """Drop those of ``functions`` that nothing calls, and then the ones that only these called."""
    while functions:
        called = set()
        for function in iter_functions(program):
            _called_names(function, called)
        unused = {id(function) for function in functions if function.name not in called}
        if not unused:
            return
        functions = [f for f in functions if id(f) not in unused]
        program.functions = [f for f in program.functions or [] if id(f) not in unused]
        for stage in program_stages(program):
            local = getattr(stage, "local_functions", None)
            if local:
                stage.local_functions = [f for f in local if id(f) not in unused]


def _called_names(node, found):
    if isinstance(node, A.FunctionCallNode):
        found.add(call_name(node))
    for field, key in child_slots(node):
        _called_names(get_child(node, field, key), found)
