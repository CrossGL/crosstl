"""Resources that belong to one compute kernel of a SPIR-V module with several entry points.

CUDA and OpenCL C input hoist each kernel parameter to a program-scope declaration and mark it with the kernel it
came from (the ``entry_argument`` annotation of ``crosstl.backend.OpenCL.target_lowering``): a buffer or texture
keeps the binding the kernel gave it, and the plain values become a ``<kernel>_Args`` constant block bound after
them. Every kernel numbers its own parameters from binding 0, so the kernels of one file bind different buffers at
the same descriptor slot and may give their parameters the same names.

A SPIR-V module can hold all of them: the host builds one compute pipeline per entry point, and a pipeline's layout
only describes the resources its entry point statically uses (the Vulkan specification, "Pipeline Layouts" and
"Shader Resource Interface"). :func:`scope_spirv_entry_resources` therefore gives every declaration that belongs to
one entry of a program with several entries the ``spirv.entry_scope`` annotation, the set of entry names that take
it. The generator then

- checks a declaration's descriptor slot only against the declarations its entries can also see
  (:func:`spirv_entry_scopes_meet`), so ``a``'s ``o`` and ``b``'s ``p`` may both be set 0, binding 0;
- gives the parameters of an entry the slots that only the declarations of other entries take
  (:func:`release_bindings_of_other_entries`);
- resolves the member names of an entry's constant blocks only inside that entry and the functions that it calls
  (:func:`scoped_block_members`), so ``a_Args`` and ``b_Args`` may both declare ``n``.

Declarations of several entries that agree in name, type and binding become one declaration that all of them take.
One that has the name of another entry's declaration but differs from it is renamed, together with the references
in its entry and that stage's functions; a program function that names it could mean either and is refused, as
:mod:`.metal_argument_tables` refuses it for Metal.
"""

from __future__ import annotations

from copy import deepcopy

from .. import ast as A
from ..refusals import VulkanRefusal
from ..semantics.hub_types import call_name
from ..semantics.scoped_walk import program_stages
from .hlsl_entry_arguments import (
    GRAPHICS_ARGUMENT_ANNOTATION,
    GRAPHICS_ENTRIES_ANNOTATION,
    entry_argument_owners,
)
from .metal_argument_tables import (
    ENTRY_ARGUMENT_ANNOTATION,
    _copy_readers,
    _fresh_name,
    _FunctionStage,
    _rename_references,
    _shape,
)
from .stage_utils import function_stage_name

__all__ = [
    "SPIRV_ENTRY_SCOPE_ANNOTATION",
    "release_bindings_of_other_entries",
    "scope_spirv_entry_resources",
    "scoped_block_members",
    "spirv_entry_scope",
    "spirv_entry_scopes_meet",
]

SPIRV_ENTRY_SCOPE_ANNOTATION = "spirv.entry_scope"


def spirv_entry_scope(node):
    """The names of the entries that take ``node``, or None for a declaration every entry can take."""
    get = getattr(node, "get_annotation", None)
    return get(SPIRV_ENTRY_SCOPE_ANNOTATION) if callable(get) else None


def spirv_entry_scopes_meet(codegen, first, second, node=None):
    """Whether one pipeline can hold a declaration of each of two scopes (None: every entry).

    An entry is in one pipeline with itself, and with the graphics entries of the other stages. Not so where ``node``,
    the declaration of the second scope, states its binding as WGSL and GLSL do: such a number holds for the whole
    pipeline, so stages that use it for two resources belong to two pipelines.
    """
    if first is None or second is None or first & second:
        return True
    stages = codegen.graphics_entry_stages
    first, second = (
        {stages[name] for name in scope if name in stages} for scope in (first, second)
    )
    if not (first and second) or len(first | second) == 1:
        return False
    return (
        node is None
        or codegen.explicit_interface_integer_attribute(node, "binding") is None
    )


def release_bindings_of_other_entries(codegen, entry_name):
    """Let the parameters of the entry ``entry_name`` have the slots that only declarations of other entries take."""
    free = {
        key
        for key, claims in codegen.binding_occupants.items()
        if not any(
            spirv_entry_scopes_meet(codegen, scope, {entry_name})
            for _half, _id, scope in claims
        )
    }
    codegen.reserved_resource_bindings -= free
    codegen.used_resource_bindings -= free


def scoped_block_members(codegen, function, is_entry_point):
    """The members of the constant blocks that belong to the entries ``function`` is, or is called from.

    A name that means different members in two of these entries is left out.
    """
    if not codegen.entry_cbuffer_members:
        return {}
    entries = {function.name} if is_entry_point else spirv_entry_scope(function) or ()
    members, ambiguous = {}, set()
    for entry in sorted(entries):
        for name, member in codegen.entry_cbuffer_members.get(entry, {}).items():
            if members.setdefault(name, member) != member:
                ambiguous.add(name)
    return {name: member for name, member in members.items() if name not in ambiguous}


def _scope_functions(ast, entries):
    """Note at each function of ``ast`` the entries that reach it through calls."""
    functions = {}
    for stage, _entry in entries:
        for function in getattr(stage, "local_functions", None) or []:
            functions.setdefault(function.name, []).append(function)
    for function in getattr(ast, "functions", None) or []:
        functions.setdefault(function.name, []).append(function)
    called = {}

    def calls(function):
        if id(function) not in called:
            called[id(function)] = {
                call_name(node)
                for node in function.walk()
                if isinstance(node, A.FunctionCallNode)
            } & functions.keys()
        return called[id(function)]

    reached = {}
    for _stage, entry in entries:
        waiting = [entry]
        while waiting:
            for name in calls(waiting.pop()):
                if entry.name not in reached.setdefault(name, set()):
                    reached[name].add(entry.name)
                    waiting.extend(functions[name])
    for name, scope in reached.items():
        for function in functions[name]:
            function.add_annotation(SPIRV_ENTRY_SCOPE_ANNOTATION, frozenset(scope))


def _entries(ast):
    stages = [
        *program_stages(ast),
        *(
            _FunctionStage(function)
            for function in getattr(ast, "functions", None) or []
            if function_stage_name(function) == "compute"
        ),
    ]
    return [
        (stage, stage.entry_point)
        for stage in stages
        if isinstance(getattr(stage, "entry_point", None), A.FunctionNode)
        and isinstance(getattr(stage.entry_point, "name", None), str)
    ]


def _owned_declarations(ast, entries):
    """``(node, container, entry name)`` for each declaration that belongs to exactly one entry, in program order."""
    count = {}
    for _stage, entry in entries:
        count[entry.name] = count.get(entry.name, 0) + 1
    owned = []
    for field in ("global_variables", "cbuffers"):
        container = getattr(ast, field, None) or []
        for node in container:
            get = getattr(node, "get_annotation", None)
            kernel = get(ENTRY_ARGUMENT_ANNOTATION) if callable(get) else None
            # A kernel name two entries share names neither of them; the declaration stays program-scope.
            if isinstance(kernel, str) and count.get(kernel) == 1:
                owned.append((node, container, kernel))
    return owned


def _shared_declarations(ast, entries):
    """``(node, entry names)`` for each declaration that several entries share."""
    names = [entry.name for _stage, entry in entries]
    compute = {
        entry.name
        for stage, entry in entries
        if getattr(stage, "stage", A.ShaderStage.COMPUTE) == A.ShaderStage.COMPUTE
    }
    graphics = frozenset(names) - compute
    stages = graphics_entry_stages(entries)
    for field in ("global_variables", "cbuffers"):
        for node in getattr(ast, field, None) or []:
            get = getattr(node, "get_annotation", None)
            if callable(get) and get(GRAPHICS_ARGUMENT_ANNOTATION):
                takers = get(GRAPHICS_ENTRIES_ANNOTATION)
                if takers and all(name in stages for name in takers):
                    yield node, frozenset(takers)
                elif compute:
                    # Every stage of the graphics pipeline may take it.
                    yield node, graphics
                continue
            owners = set(entry_argument_owners(node))
            if len(owners) > 1 and all(names.count(owner) == 1 for owner in owners):
                yield node, frozenset(owners)


def graphics_entry_stages(entries):
    """The stage of each graphics entry of the ``(stage, entry)`` pairs, by the name that only this entry has."""
    names = [entry.name for _stage, entry in entries]
    return {
        entry.name: stage.stage
        for stage, entry in entries
        if getattr(stage, "stage", A.ShaderStage.COMPUTE) != A.ShaderStage.COMPUTE
        and names.count(entry.name) == 1
    }


def _stage_declarations(entries):
    """``(node, entry names)`` for the bound declarations a graphics or compute stage of a mixed program makes itself."""
    compute = {
        entry.name
        for stage, entry in entries
        if getattr(stage, "stage", A.ShaderStage.COMPUTE) == A.ShaderStage.COMPUTE
    }
    graphics = frozenset(entry.name for _stage, entry in entries) - compute
    if not compute or not graphics:
        return
    for stage, entry in entries:
        scope = frozenset({entry.name}) if entry.name in compute else graphics
        for node in getattr(stage, "local_variables", None) or []:
            if "uniform" in {
                str(qualifier).lower()
                for qualifier in getattr(node, "qualifiers", None) or []
            }:
                yield node, scope


def _program_names(ast):
    names = set()
    for field in ("global_variables", "cbuffers", "functions", "structs", "constants"):
        for node in getattr(ast, field, None) or []:
            name = getattr(node, "name", None)
            if isinstance(name, str):
                names.add(name)
    for stage, entry in _entries(ast):
        names.add(entry.name)
        for node in getattr(stage, "local_functions", None) or []:
            name = getattr(node, "name", None)
            if isinstance(name, str):
                names.add(name)
    return names


def scope_spirv_entry_resources(codegen, ast):
    """Return ``ast``, or a copy whose entry-owned declarations carry the entries that take them."""
    entries = _entries(ast)
    codegen.graphics_entry_stages = graphics_entry_stages(entries)
    if len(entries) < 2 or not (
        _owned_declarations(ast, entries)
        or any(_shared_declarations(ast, entries))
        or any(_stage_declarations(entries))
    ):
        return ast
    ast = deepcopy(ast)
    entries = _entries(ast)
    stages = {entry.name: stage for stage, entry in entries}
    used_names = _program_names(ast)
    kept_by_name = {}
    for node, scope in _stage_declarations(entries):
        node.add_annotation(SPIRV_ENTRY_SCOPE_ANNOTATION, scope)
    for node, owners in _shared_declarations(ast, entries):
        node.add_annotation(SPIRV_ENTRY_SCOPE_ANNOTATION, owners)
        kept_by_name.setdefault(node.name, []).append((node, _shape(node)))
    for node, container, kernel in _owned_declarations(ast, entries):
        source_name = node.name
        kept = kept_by_name.setdefault(source_name, [])
        shape = _shape(node)
        same = next((item for item in kept if item[1] == shape), None)
        if same is not None:
            # The entries agree on this declaration: it is one declaration, which each of them takes.
            declaration = same[0]
            if declaration.name != source_name:
                _rename_references(stages[kernel], source_name, declaration.name)
            declaration.add_annotation(
                SPIRV_ENTRY_SCOPE_ANNOTATION,
                spirv_entry_scope(declaration) | {kernel},
            )
            container[:] = [item for item in container if item is not node]
            continue
        if kept:
            if isinstance(node, A.StructNode):
                raise VulkanRefusal(
                    f"SPIR-V output cannot declare two different constant blocks named '{source_name}' for two "
                    "entries of one module"
                )
            renamed = _fresh_name(source_name, used_names)
            _copy_readers(ast, [stages[kernel]], source_name, renamed, used_names)
            _rename_references(stages[kernel], source_name, renamed)
            node.name = renamed
        node.add_annotation(SPIRV_ENTRY_SCOPE_ANNOTATION, frozenset({kernel}))
        kept.append((node, shape))
    if any(spirv_entry_scope(block) for block in getattr(ast, "cbuffers", None) or []):
        _scope_functions(ast, entries)
    return ast
