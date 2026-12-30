"""Shared preparation for entry-scoped target generation."""

from __future__ import annotations

import re
from copy import copy, deepcopy

from ..ast import ASTNode, FunctionCallNode, IdentifierNode, NamedType, StageMap
from ..entry_names import entry_name
from ..explicit_specializations import functions_by_called_name
from ..semantics.declared_types import _dead_functions
from ..stage_utils import STAGE_QUALIFIER_NAMES
from .ast_walk import walk_ast_values
from .hlsl_entry_arguments import entry_argument_owners
from .stage_utils import function_stage_name

__all__ = [
    "EntryPointSelectionError",
    "EntryReach",
    "MentionedStructures",
    "copy_with_entry",
    "entry_function_names",
    "entry_type_references",
    "prepare_entry_scoped_target",
    "scope_to_entry",
    "wgsl_entry_points",
]


class EntryPointSelectionError(ValueError):
    """Raised when a requested standalone entry cannot be selected."""

    project_diagnostic_code = "project.translate.entry-point-unavailable"
    missing_capabilities = ("artifact.entry-point-selection",)

    def __init__(
        self,
        message,
        *,
        entry_point=None,
        available_entry_points=None,
        reason=None,
    ):
        super().__init__(message)
        self.entry_point = entry_point
        self.available_entry_points = tuple(available_entry_points or ())
        self.reason = reason


def entry_type_references(root, walk):
    """Collect named types independently of shadowable value references."""
    return {
        str(node.name)
        for node in walk(root)
        if isinstance(node, NamedType) and node.name
    }


_WORD = re.compile(r"\w+")


def _words(root):
    """The words of every string under ``root``: names, and the types that a name spells (``Pair<float>``)."""
    texts = set()
    for node in walk_ast_values(root):
        for value in getattr(node, "__dict__", {}).values():
            if isinstance(value, str):
                texts.add(value)
            elif isinstance(value, (list, tuple, set)):
                texts.update(item for item in value if isinstance(item, str))
            elif isinstance(value, dict):
                texts.update(item for item in value.values() if isinstance(item, str))
    return {word for text in texts for word in _WORD.findall(text)}


class MentionedStructures:
    """The structures that an entry's program names, found while its declarations are chosen.

    A library of a thousand kernels has thousands of structures, and an entry uses a few of them. Written into every
    entry's program, they made the output of a file grow with the square of its kernels.
    """

    def __init__(self, structures):
        self._named = {}
        for structure in structures:
            self._named.setdefault(structure.name, []).append(structure)
        self._mentioned = set()

    def add(self, root):
        """The structures that ``root`` names, directly or through their members, and nothing before it did."""
        if len(self._mentioned) == len(self._named):
            return []
        found = []
        pending = _words(root)
        while pending:
            name = pending.pop()
            if name in self._named and name not in self._mentioned:
                self._mentioned.add(name)
                found += self._named[name]
                pending |= _words(self._named[name])
        return found

    def __contains__(self, structure):
        return structure.name in self._mentioned


_WGSL_ENTRY = re.compile(
    r"^@(vertex|fragment|compute)\b(?:\s*@workgroup_size\([^)]*\))?\s*fn\s+(\w+)", re.M
)


def wgsl_entry_points(code):
    """The ``name`` and ``stage`` of each entry point of generated WGSL ``code``."""
    return [
        {"name": match[2], "stage": match[1]} for match in _WGSL_ENTRY.finditer(code)
    ]


class EntryReach:
    """The functions that each of the entry points of a program runs, directly or through initial values.

    ``nodes(root)`` yields the nodes under a function or an initializer, and ``call_name(node)`` names the function a
    call runs. A module-level variable counts as used where its name appears. A caller may supply
    ``functions_by_name`` when it already indexes this module and the selected stage's local helpers. What a function
    names is read once, however many entry points run it, so the program must not change in between.
    """

    def __init__(self, ast, call_name, nodes, *, functions_by_name=None):
        self._call_name = call_name
        self._nodes = nodes
        stages = getattr(ast, "stages", None) or {}
        if functions_by_name is None:
            functions = list(getattr(ast, "functions", None) or [])
            for stage in stages.values():
                functions += getattr(stage, "local_functions", None) or []
            functions_by_name = functions_by_called_name(functions)
        self._functions = functions_by_name
        declarations = list(getattr(ast, "global_variables", None) or [])
        declarations += getattr(ast, "constants", None) or []
        for stage in stages.values():
            declarations += getattr(stage, "local_variables", None) or []
        self._initializers = {}
        for declaration in declarations:
            for field in ("initial_value", "value"):
                value = getattr(declaration, field, None)
                if isinstance(value, ASTNode):
                    name = getattr(declaration, "name", None)
                    self._initializers.setdefault(name, []).append(value)
        self._named = {}

    def _names(self, root):
        """The variables with an initial value and the functions that ``root`` names."""
        key = id(root)
        if key not in self._named:
            variables, functions = set(), set()
            for node in self._nodes(root):
                if isinstance(node, IdentifierNode):
                    name = node.name
                    if name in self._initializers:
                        variables.add(name)
                elif isinstance(node, FunctionCallNode):
                    name = self._call_name(node)
                else:
                    continue
                if name and self._functions.get(name):
                    functions.add(name)
            self._named[key] = root, variables, functions
        return self._named[key][1:]

    def names(self, entry_functions):
        """The names of the functions that ``entry_functions`` run."""
        names, visited = set(), set()
        pending = list(entry_functions)
        while pending:
            root = pending.pop()
            if id(root) in visited:
                continue
            visited.add(id(root))
            variables, functions = self._names(root)
            for name in variables:
                pending.extend(self._initializers[name])
            for name in functions - names:
                names.add(name)
                names.update(f.name for f in self._functions[name] if f.name)
                pending.extend(self._functions[name])
        return names


def entry_function_names(
    ast, entry_functions, call_name, nodes, *, functions_by_name=None
):
    """The names of the functions ``entry_functions`` run: :class:`EntryReach` for one set of them."""
    reach = EntryReach(ast, call_name, nodes, functions_by_name=functions_by_name)
    return reach.names(entry_functions)


def copy_with_entry(ast, entry, stage_types, reachable_names):
    """A copy of ``ast`` with ``entry`` as its only stage entry and the functions it can run, and the copied entry.

    ``reachable_names(program, entry)`` names those functions. They are chosen before the copy is made: a file that is
    translated one kernel at a time would otherwise copy the functions of all its kernels for each of them.
    """
    scoped = copy(ast)
    scoped.stages = StageMap()
    for stage_type, stage in (getattr(ast, "stages", None) or {}).items():
        if getattr(stage, "entry_point", None) is entry:
            scoped.stages.append(stage_type, stage)
            break
    in_stage = bool(scoped.stages)
    functions = [
        function
        for function in getattr(ast, "functions", None) or []
        if (not in_stage and function is entry)
        or function_stage_name(function) not in stage_types
    ]
    scoped.functions = functions
    names = reachable_names(scoped, entry)
    scoped.functions = [
        function
        for function in functions
        if function is entry or getattr(function, "name", None) in names
    ]
    stages, scoped.stages = scoped.stages, StageMap()
    position = next(
        (i for i, function in enumerate(scoped.functions) if function is entry), None
    )
    scoped = deepcopy(scoped)
    if not in_stage:
        return scoped, None if position is None else scoped.functions[position]
    ((stage_type, stage),) = stages.items()
    stage = copy(stage)
    stage.local_functions = [
        function
        for function in getattr(stage, "local_functions", None) or []
        if getattr(function, "name", None) in names
    ]
    stage = deepcopy(stage)
    scoped.stages.append(stage_type, stage)
    return scoped, stage.entry_point


def _is_stage_function(function):
    return function_stage_name(function) in STAGE_QUALIFIER_NAMES


def _entry_names(ast):
    """``(kind, position, name)`` for each entry: a stage of ``ast.stages`` or a stage-qualified function."""
    entries = []
    for position, (_stage_type, stage) in enumerate(
        (getattr(ast, "stages", None) or {}).items()
    ):
        name = getattr(getattr(stage, "entry_point", None), "name", None)
        if isinstance(name, str):
            entries.append(("stage", position, name))
    for position, function in enumerate(getattr(ast, "functions", None) or []):
        if _is_stage_function(function) and isinstance(
            getattr(function, "name", None), str
        ):
            entries.append(("function", position, function.name))
    return entries


def _other_kernel_declaration(node, selected, entry_names):
    kernels = entry_argument_owners(node)
    return bool(kernels) and selected not in kernels and entry_names.issuperset(kernels)


def scope_to_entry(ast, entry_point, error=EntryPointSelectionError, target="Target"):
    """A copy of ``ast`` that keeps the entry named ``entry_point`` and the functions it reaches.

    The program's other entries are dropped, and with them the module-level resources that hold their parameters
    (the ``entry_argument`` annotation of CUDA, HIP and OpenCL C kernels). ``error`` is raised, with ``target`` named
    in its message, when no entry or several have that name.
    """
    if not isinstance(entry_point, str) or not entry_point.strip():
        raise error(
            f"{target} entry-point selection requires a non-empty source entry name",
            entry_point=entry_point,
            reason="invalid-name",
        )
    entry_point = entry_point.strip()
    entries = _entry_names(ast)
    available = sorted({name for _kind, _position, name in entries})
    matches = [entry for entry in entries if entry[2] == entry_point]
    if len(matches) != 1:
        raise error(
            f"{target} source entry point '{entry_point}' "
            + ("is ambiguous" if matches else "was not found"),
            entry_point=entry_point,
            available_entry_points=available,
            reason="ambiguous" if matches else "not-found",
        )
    kind, selected_position, _name = matches[0]
    # What the entry does not need is dropped before the copy is made (copy_with_entry).
    scoped = copy(ast)
    stages = StageMap()
    for position, (stage_type, stage) in enumerate(
        (getattr(ast, "stages", None) or {}).items()
    ):
        if kind == "stage" and position == selected_position:
            stages.append(stage_type, copy(stage))
    scoped.stages = stages
    scoped.functions = [
        function
        for position, function in enumerate(getattr(ast, "functions", None) or [])
        if not _is_stage_function(function)
        or (kind == "function" and position == selected_position)
    ]
    entry_names = set(available)
    for field in ("global_variables", "cbuffers"):
        container = getattr(ast, field, None)
        if isinstance(container, list):
            kept = [
                node
                for node in container
                if not _other_kernel_declaration(node, entry_point, entry_names)
            ]
            setattr(scoped, field, kept)
    unused = _dead_functions(scoped, function_entries=True)
    scoped.functions = [f for f in scoped.functions if id(f) not in unused]
    for stage in stages.values():
        stage.local_functions = [
            f
            for f in getattr(stage, "local_functions", None) or []
            if id(f) not in unused
        ]
    return deepcopy(scoped)


def prepare_entry_scoped_target(codegen, ast, entry_point):
    """Return the AST and residual selector for one target entry.

    A backend with ``entry_scoped_ast`` selects the entry itself, before target capability validation, and one that
    only has ``generate_entry`` keeps the selector. For any other backend the program is scoped by
    :func:`scope_to_entry` and generated like a whole one.
    """
    if entry_point is None:
        return ast, None
    entry_point = entry_name(ast, entry_point)
    scope_entry = getattr(codegen, "entry_scoped_ast", None)
    if callable(scope_entry):
        return scope_entry(ast, entry_point), None
    if callable(getattr(codegen, "generate_entry", None)):
        return ast, entry_point
    return scope_to_entry(ast, entry_point), None
