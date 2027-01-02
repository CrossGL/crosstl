"""``gl_`` built-in variables read or written by name are refused in a stage GLSL does not declare them in.

GLSL declares each built-in variable for particular stages (GLSL 4.60 section 7.1, "Built-In Language Variables").
:func:`~.builtin_stages.refuse_misplaced_builtins` checks the built-ins an entry point carries as attributes, but a
function body may also name one directly, as GLSL source does: a fragment stage reading ``gl_VertexID`` was written
unchanged by the GLSL, HLSL, Metal and Slang generators, and glslang rejects it as an undeclared identifier.

:func:`refuse_misplaced_builtin_identifiers` walks, for each stage, its entry point, its stage-local functions and the
program-scope functions the entry point reaches through calls. An identifier that names a built-in of
:data:`~.builtin_stages.BUILTIN_STAGE_RULES` and is not declared by the program, the stage or the function is refused
with :class:`~.builtin_values.BuiltinValueUnsupportedError` when GLSL declares that built-in in neither direction for
the stage. Whether a read or write fits the built-in's direction is left to the generators, which already check it.

The rules are GLSL's, without the CrossGL conventions that only an attribute can use: a fragment input
``@gl_Position`` is the window position and a fragment input ``@gl_PointSize`` a member no generator reads
(:mod:`.builtin_stages`), but GLSL declares neither in the fragment language (GLSL 4.60 section 7.1.5). A fragment
body that names them read a variable no target declares, and the HLSL, MSL, Slang, WGSL and Mojo generators copied
the name into their output.
"""

from __future__ import annotations

from collections import deque
from typing import NamedTuple

from .. import ast as A
from .builtin_stages import _KNOWN_STAGES, _stage_name, _where, builtin_stage_rule
from .builtin_values import _INPUT, _OUTPUT, BuiltinValueUnsupportedError, _stages
from .hub_types import call_name
from .rewrite import child_values

__all__ = ["refuse_misplaced_builtin_identifiers"]

# Inputs CrossGL gives a stage only as attributes (see the module docstring), by lowercase name.
_ATTRIBUTE_ONLY_INPUTS = {
    "gl_position": frozenset({"fragment"}),
    "gl_pointsize": frozenset({"fragment"}),
}


def _named_rule(name, rule):
    """The stages GLSL declares built-in ``name`` in, as a function body may name it."""
    excluded = _ATTRIBUTE_ONLY_INPUTS.get(name.lower())
    if not excluded:
        return rule
    return {**rule, _INPUT: rule[_INPUT] - excluded}


def _walk(node, seen):
    """Read a function body in source order so the first diagnostic stays stable."""
    stack = [node]
    while stack:
        node = stack.pop()
        if not isinstance(node, A.ASTNode) or id(node) in seen:
            continue
        seen.add(id(node))
        yield node
        stack.extend(reversed(child_values(node)))


class _FunctionUses(NamedTuple):
    calls: list[str]
    identifiers: list[str]


def _function_uses(function):
    """Collect calls and candidate built-ins once, before resolving either against a stage."""
    declared = {
        getattr(p, "name", None) for p in getattr(function, "parameters", None) or []
    }
    calls = []
    identifiers = []
    for node in _walk(getattr(function, "body", None), set()):
        if isinstance(node, A.FunctionCallNode):
            name = call_name(node)
            if name:
                calls.append(name)
        elif isinstance(node, A.VariableNode):
            declared.add(node.name)
        elif isinstance(node, A.IdentifierNode):
            if str(node.name or "").lower().startswith("gl_"):
                identifiers.append(node.name)
    return _FunctionUses(calls, [name for name in identifiers if name not in declared])


def _program_names(program, stages):
    names = {v.name for v in getattr(program, "global_variables", None) or []}
    for stage in stages:
        names.update(v.name for v in getattr(stage, "local_variables", None) or [])
    return names


def _stage_functions(stage, program_functions, uses=None):
    """The stage's entry point and local functions, then the program functions they reach through calls."""
    if uses is None:
        uses = {}
    entry = getattr(stage, "entry_point", None)
    local = [f for f in getattr(stage, "local_functions", None) or [] if f is not entry]
    functions = ([entry] if entry is not None else []) + local
    local_names = {getattr(f, "name", None) for f in functions}
    reached, queue = [], deque(functions)
    visited = {id(f) for f in functions}
    while queue:
        function = queue.popleft()
        if id(function) not in uses:
            uses[id(function)] = _function_uses(function)
        reached.append(function)
        for name in uses[id(function)].calls:
            if name in local_names:
                continue
            for callee in program_functions.get(name, ()):
                if id(callee) not in visited:
                    visited.add(id(callee))
                    queue.append(callee)
    return reached


def refuse_misplaced_builtin_identifiers(program, target, *, _uses=None) -> int:
    """Refuse built-in variables named in a stage GLSL does not declare them in; returns how many were checked.

    Raises :class:`~.builtin_values.BuiltinValueUnsupportedError` for the first misplaced built-in.
    """
    if not isinstance(program, A.ShaderNode):
        return 0
    stages = _stages(program)
    program_names = _program_names(program, stages)
    program_functions = {}
    for function in getattr(program, "functions", None) or []:
        program_functions.setdefault(getattr(function, "name", None), []).append(
            function
        )
    # A helper can be reached by many entry points. Keep only its stage-independent facts.
    uses = {} if _uses is None else _uses
    checked = 0
    for stage in stages:
        stage_name = _stage_name(getattr(stage, "stage", None))
        if stage_name not in _KNOWN_STAGES:
            continue
        for function in _stage_functions(stage, program_functions, uses):
            for name in uses[id(function)].identifiers:
                if name in program_names:
                    continue
                rule = builtin_stage_rule(name)
                if rule is None:
                    continue
                rule = _named_rule(name, rule)
                checked += 1
                if stage_name in rule[_INPUT] or stage_name in rule[_OUTPUT]:
                    continue
                raise BuiltinValueUnsupportedError(
                    f"{name} in '{getattr(function, 'name', '')}' of the {stage_name} stage is not "
                    f"a {stage_name} built-in in GLSL; {_where(name, rule)} (GLSL 4.60 section 7.1)",
                    str(target or ""),
                )
    return checked
