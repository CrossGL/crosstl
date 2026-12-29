"""Functions that return a pointer or a reference, for targets without either.

``device P* at(device P* base, uint i) { return base + i; }`` is a common accessor in Metal, CUDA and OpenCL C headers.
HLSL, GLSL, WGSL and logical SPIR-V have no pointer to return, and the passes that write pointers as a buffer and an
index (:mod:`.memory_pointers`) follow a pointer through parameters and locals, not out of a function, so a program
with such a function was refused. :func:`inline_pointer_functions` replaces each call of a function that only returns
an expression of its parameters by that expression, where the pointer it makes is used in place. Scalar arguments are
converted to the parameter's type, as the call would.

No target but Metal has a function that returns a texture, a sampler or an image either. :func:`inline_resource_functions`
replaces its calls alike.

A call stays when the function is overloaded, generic or does anything besides returning, or when an argument has an
effect that would happen more or less than once. A function that no call names any more is dropped.

``thread float& at(thread float* p, int i) { return p[i]; }`` returns a reference, which CrossGL writes as the value
type. Its calls are replaced as well when one of them is written to (``at(p, 2) = 5.0;``), for every target: the value
a call returns cannot be assigned. A written call that has to stay is refused.
"""

from __future__ import annotations

from collections import Counter

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .hub_types import call_name, iter_functions, type_from_node
from .opaque_structs import _is_opaque
from .rewrite import call, child_slots, clone, get_child, is_pure, set_child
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
        _drop_uncalled(program, accessors)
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
    for name, functions in named.items():
        function = functions[0]
        pointer = isinstance(function.return_type, (A.PointerType, A.ReferenceType))
        if len(functions) == 1 and (
            (pointer and returns_pointers)
            or (not pointer and name in written and _is_place(_returned(function)))
        ):
            value = _returned(function)
            if value is not None:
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


def _refuse_written_calls(program, target):
    """Refuse an assignment to a call of a function that returns a number, a vector or a matrix."""
    written = set()
    functions = {}
    for function in iter_functions(program):
        _written_calls(function, written, ("&",))
        functions.setdefault(function.name, []).append(function)
    for name in sorted(written & set(functions)):
        if all(type_from_node(f.return_type) is not None for f in functions[name]):
            raise WrittenCallError(
                f"the value {name}() returns is assigned, and {name} is not a function that only returns an element or "
                "a member of what its parameters refer to; write through the parameter instead",
                target=target,
            )


def _is_place(value):
    """Whether ``value`` is an element, a member or what a pointer points at, and so can be assigned."""
    return isinstance(value, (A.ArrayAccessNode, A.MemberAccessNode)) or (
        isinstance(value, A.UnaryOpNode) and value.operator == "*"
    )


def _returned(function):
    """The expression ``function`` returns, if it names nothing but its parameters and has no effect.

    Locals declared on the way to the ``return`` are written out: ``uint j = i * 2; return p[j];`` returns ``p[i * 2]``.
    """
    if getattr(function, "generic_params", None):
        return None
    body = getattr(function, "body", None)
    statements = _reached(body)
    if not statements:
        return None
    *steps, last = statements
    if not isinstance(last, A.ReturnNode) or last.value is None:
        return None
    known = {parameter.name: None for parameter in function.parameters or []}
    for step in steps:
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
    return _written_out(_chosen(last.value), known)


def _reached(body):
    """The statements of ``body`` that run, with each ``if`` on ``true`` or ``false`` replaced by the branch it takes.

    A function template with a ``bool`` parameter leaves such an ``if``: ``if (true) { return p[i]; } return p[j];``.
    """
    statements = body.statements if isinstance(body, A.BlockNode) else body
    if not isinstance(statements, list):
        statements = [] if statements is None else [statements]
    reached = []
    for statement in statements:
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


def _drop_uncalled(program, accessors):
    """Drop the accessors whose calls have all been replaced."""
    while True:
        called = set()
        for function in iter_functions(program):
            _called_names(function, called)
        unused = {
            id(function)
            for name, (function, _value) in accessors.items()
            if name not in called
        }
        if not unused:
            return
        before = len(list(iter_functions(program)))
        program.functions = [f for f in program.functions or [] if id(f) not in unused]
        for stage in program_stages(program):
            local = getattr(stage, "local_functions", None)
            if local:
                stage.local_functions = [f for f in local if id(f) not in unused]
        if (
            len(unused) == len(accessors)
            or len(list(iter_functions(program))) == before
        ):
            return


def _called_names(node, found):
    if isinstance(node, A.FunctionCallNode):
        found.add(call_name(node))
    for field, key in child_slots(node):
        _called_names(get_child(node, field, key), found)
