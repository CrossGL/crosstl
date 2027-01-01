"""User functions renamed where their name collides with a module-scope value.

CrossGL keeps a function and a value of the same name apart by syntax: ``f(x)`` calls the function and ``f[0]``
reads the value. Sources produce such pairs because their scopes keep them apart. A GLSL block member is reached
through the block's instance (``ubo.brightnessContrast``) and may share its name with a function
``brightnessContrast``, but the CrossGL import reads the members of a uniform block as ``cbuffer`` members, which
are module-scope names. HLSL, GLSL and MSL each have one namespace for functions and variables at file scope, so a
generator that declares both writes a redeclaration that DXC, glslang and the Metal compiler reject.

:func:`rename_colliding_functions` renames every user function (each overload, and every call to it) whose name a
module-scope variable, constant, or constant-buffer member also declares, or that a stage's variables or constant
buffers declare, or that is also the name of a built-in type (``half2``). The values keep their names, because the
host binds them by name; a function name is not part of the host interface. Entry points are never renamed. The new
name appends ``_fn`` (then a number) to the old one and collides with no declared name.
"""

from __future__ import annotations

from .. import ast as A
from .builtin_input_reads import function_stage
from .builtin_overload_shapes import calls_only_builtins_accept
from .builtin_type_names import BUILTIN_TYPE_NAMES
from .hub_types import call_name
from .stage_varyings import attribute_text

__all__ = [
    "names_called_with_other_arity",
    "positional_argument_counts",
    "rename_colliding_functions",
    "rename_functions",
    "user_function_names",
]


def _stages(program):
    stages = getattr(program, "stages", None) or {}
    return list(stages.values() if isinstance(stages, dict) else stages)


def _member_names(cbuffers):
    for cbuffer in cbuffers or []:
        for member in getattr(cbuffer, "members", None) or []:
            yield getattr(member, "name", None)


def _value_names(program):
    names = set()
    for variable in getattr(program, "global_variables", None) or []:
        names.add(getattr(variable, "name", None))
    for constant in getattr(program, "constants", None) or []:
        names.add(getattr(constant, "name", None))
    names.update(_member_names(getattr(program, "cbuffers", None)))
    for stage in _stages(program):
        for variable in getattr(stage, "local_variables", None) or []:
            names.add(getattr(variable, "name", None))
        names.update(_member_names(getattr(stage, "local_cbuffers", None)))
    names.discard(None)
    return names


def _functions(program):
    """``(function, is_entry_point)`` for every function of ``program``."""
    # A stage may also expose its entry at module scope. Name checks do
    # not need a copy of the full helper list for every kernel.
    stages = _stages(program)
    entries = {id(getattr(stage, "entry_point", None)) for stage in stages}
    for function in getattr(program, "functions", None) or []:
        yield function, (
            id(function) in entries
            or function_stage(function) is not None
            or any(
                getattr(attribute, "name", None) == "stage_entry"
                for attribute in getattr(function, "attributes", None) or []
            )
        )
    for stage in stages:
        for function in getattr(stage, "local_functions", None) or []:
            yield function, False
        entry = getattr(stage, "entry_point", None)
        if entry is not None:
            yield entry, True


def _declared_names(program):
    names = _value_names(program)
    names.update(getattr(function, "name", None) for function, _ in _functions(program))
    for struct in getattr(program, "structs", None) or []:
        names.add(getattr(struct, "name", None))
    names.discard(None)
    return names


def _fresh(name, taken, suffix):
    candidate = f"{name}{suffix}"
    index = 1
    while candidate in taken:
        index += 1
        candidate = f"{name}{suffix}{index}"
    taken.add(candidate)
    return candidate


def _walk(node, seen):
    if id(node) in seen:
        return
    seen.add(id(node))
    yield node
    for field, value in list(vars(node).items()):
        if field == "parent":
            continue
        if isinstance(value, A.ASTNode):
            yield from _walk(value, seen)
            continue
        if isinstance(node, A.ConstructorNode) and isinstance(value, dict):
            # ``Pair { a: step(v) }`` calls the program's function ``step`` too.
            value = list(value.values())
        if isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, A.ASTNode):
                    yield from _walk(item, seen)


def _call_roots(program, functions):
    """The function bodies, then the module and its stages, whose initializers may call a function too."""
    return [function for function, _ in functions] + [program, *_stages(program)]


def _callee_parts(node):
    """The called function's name and its explicit type arguments: ``("quad", "<float>")`` for ``quad<float>(x)``."""
    name = call_name(node)
    head, bracket, arguments = name.partition("<")
    return head.strip(), bracket + arguments


def _rename_call(node, old_name, new_name):
    for field in ("function", "name"):
        callee = getattr(node, field, None)
        if isinstance(callee, A.IdentifierNode) and callee.name == old_name:
            callee.name = new_name
            if hasattr(callee, "identifier"):
                callee.identifier = new_name
        elif callee == old_name:
            setattr(node, field, new_name)


def rename_colliding_functions(program) -> dict:
    """Rename the user functions of ``program`` that share a name with a value, in place; returns old -> new."""
    if not isinstance(program, A.ShaderNode):
        return {}
    values = _value_names(program)
    functions = list(_functions(program))
    entry_names = {
        getattr(function, "name", None) for function, entry in functions if entry
    }
    colliding = sorted(
        {
            function.name
            for function, entry in functions
            if not entry
            and function.name in values
            and function.name not in entry_names
        }
    )
    renamed = rename_functions(program, colliding)
    # ``half2(v)`` calls the program's own ``half2``: every generator took it for a constructor of the type.
    types = (user_function_names(program) & BUILTIN_TYPE_NAMES) - set(renamed)
    if types:
        renamed.update(rename_functions(program, sorted(types), by_arity=True))
    return renamed


def user_function_names(program):
    """The names of the user functions of ``program`` other than entry points."""
    functions = list(_functions(program))
    entry_names = {
        getattr(function, "name", None) for function, entry in functions if entry
    }
    return {
        function.name
        for function, entry in functions
        if not entry and function.name not in entry_names
    }


def _call_arity(node):
    arguments = getattr(node, "arguments", getattr(node, "args", None)) or []
    return len(arguments)


def positional_argument_counts(parameters):
    """Positional argument counts accepted when trailing defaults may be omitted."""
    count = len(parameters or [])
    required = count
    while (
        required
        and getattr(parameters[required - 1], "default_value", None) is not None
    ):
        required -= 1
    return range(required, count + 1)


def _function_arities(functions, names):
    arities = {}
    for function, entry in functions:
        if not entry and function.name in names:
            parameters = getattr(
                function, "parameters", getattr(function, "params", [])
            )
            accepted = arities.setdefault(function.name, set())
            accepted.update(positional_argument_counts(parameters))
            generic = getattr(function, "generic_params", None) or []
            if generic:
                # A call may name the type arguments ahead of the values: ``bump(vec2, w, w)``.
                accepted.add(len(parameters or []) + len(generic))
    return arities


def names_called_with_other_arity(program) -> set:
    """User function names that some call uses with an argument count none of their overloads takes.

    Such a call can only reach a built-in function of the same name, as ``clamp(x, 0.0, 1.0)`` beside a user
    ``clamp(float)`` does, so a generator that resolves calls by name alone must rename the user function first.
    """
    names = user_function_names(program)
    if not names:
        return set()
    functions = list(_functions(program))
    arities = _function_arities(functions, names)
    found = set()
    seen = set()
    for root in _call_roots(program, functions):
        for node in _walk(root, seen):
            if isinstance(node, A.FunctionCallNode):
                name, _ = _callee_parts(node)
                if name in arities and _call_arity(node) not in arities[name]:
                    found.add(name)
    return found


def rename_functions(
    program, names, *, by_arity=False, keep_calls=frozenset(), suffix="_fn"
) -> dict:
    """Rename the user functions in ``names``, each overload and every call to it, in place; returns old -> new.

    A new name appends ``suffix`` (then a number) to the old one and collides with no declared name. With
    ``by_arity``, a call is redirected only when one of the renamed overloads takes its number of arguments and,
    where the argument types are known, their vector shapes, so a call that only a target built-in of the same name
    accepts keeps the name (see :func:`~.builtin_overload_shapes.calls_only_builtins_accept`). A call whose node
    identity is in ``keep_calls`` keeps its name as well.
    """
    names = sorted(set(names) & user_function_names(program))
    if not names:
        return {}
    functions = list(_functions(program))
    taken = _declared_names(program)
    arities = _function_arities(functions, set(names))
    builtin_calls = calls_only_builtins_accept(program, arities) if by_arity else set()
    # Reserve locals during the existing call walk. Choosing a suffix before seeing all scopes
    # can put a call behind a local or parameter with exactly the new name.
    calls = []
    seen = set()
    for root in _call_roots(program, functions):
        for node in _walk(root, seen):
            if isinstance(node, (A.VariableNode, A.ConstantNode, A.ParameterNode)):
                taken.add(node.name)
            elif isinstance(node, A.FunctionCallNode):
                old_name, type_arguments = _callee_parts(node)
                if old_name not in arities or id(node) in keep_calls:
                    continue
                if by_arity and (
                    _call_arity(node) not in arities[old_name]
                    or id(node) in builtin_calls
                ):
                    continue
                calls.append((node, old_name, type_arguments))
    renamed = {name: _fresh(name, taken, suffix) for name in names}

    for function, entry in functions:
        if not entry and function.name in renamed:
            function.name = renamed[function.name]
        for attribute in getattr(function, "attributes", None) or []:
            # A hull shader names its patch-constant function.
            if str(attribute.name).lower() == "patchconstantfunc":
                attribute.arguments = [
                    (
                        A.LiteralNode(renamed[name], A.PrimitiveType("string"))
                        if (name := attribute_text(argument)) in renamed
                        else argument
                    )
                    for argument in attribute.arguments or []
                ]
    for node, old_name, type_arguments in calls:
        _rename_call(node, call_name(node), renamed[old_name] + type_arguments)
    return renamed
