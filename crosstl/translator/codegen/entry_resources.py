"""The pipelines that bind each resource of a program with several entry points.

Metal, CUDA, HIP and OpenCL C number the resources of each kernel from 0, and the kernels of one file often reuse a
parameter name. Targets that bind resources at module scope declare those parameters as globals, which raises two
questions this module answers for them:

- **Names.** A resource that two entry points declare alike is one global. Another one of the same name is renamed to
  ``<entry>_<name>``, together with that entry's references to it.
- **Slots.** Each compute entry point is a pipeline of its own, so two of them may bind different resources to one
  slot: a WGSL or SPIR-V module may declare several resources with one binding, as long as no entry point uses two of
  them (WGSL, "Resource Interface of a Shader"). The entry points of the other stages belong to one pipeline and share
  its slots. A resource declared at module scope may be bound by every pipeline.

The importers and passes that declare a kernel's parameters at module scope mark each with the kernel it came from
(:mod:`.hlsl_entry_arguments`). :func:`separate_entry_resources` reads those marks, the entry points' own parameters
and the variables of their stages, and records the pipelines of each resource on its node, where
:func:`resources_meet` finds them.
"""

from __future__ import annotations

from copy import deepcopy

from .ast_walk import walk_ast_values
from .hlsl_entry_arguments import (
    GRAPHICS_ARGUMENT_ANNOTATION,
    GRAPHICS_ENTRIES_ANNOTATION,
    entry_argument_owners,
    rename_module_references,
    rename_references,
    separate_entry_argument_names,
)
from .stage_utils import declaration_signature, structural_signature

__all__ = [
    "EntryResources",
    "entry_pipelines",
    "resource_signature",
    "resources_meet",
    "resources_of_different_entries",
    "separate_entry_resources",
]

_GRAPHICS = ("graphics",)
_PIPELINES_ANNOTATION = "entry_pipelines"
_ENTRIES_ANNOTATION = "entry_points"


class EntryResources:
    """The module declarations made from entry-point parameters, and the pipelines that bind each, by name."""

    def __init__(self, ast):
        self.ast = ast
        self.pipelines = {}
        self.used = None

    def _program_names(self) -> set:
        """Every name the program spells, which a renamed resource must not be mistaken for."""
        if self.used is None:
            self.used = {
                name
                for node in walk_ast_values(self.ast)
                for name in (getattr(node, "name", None), getattr(node, "member", None))
                if isinstance(name, str)
            }
        return self.used

    def rename(self, entry, node, helpers=None) -> None:
        """Give ``node``, declared for ``entry``, a name no other declaration has.

        ``node`` stands for a parameter of ``entry``, or for a variable of its stage, whose functions ``helpers`` may
        name it too.
        """
        base = candidate = f"{entry.name}_{node.name}"
        used, suffix = self._program_names(), 1
        while candidate in used:
            candidate, suffix = f"{base}_{suffix}", suffix + 1
        used.add(candidate)
        old, node.name = node.name, candidate
        if helpers is None:
            rename_references(entry, {old: candidate})
            return
        for function in (entry, *helpers):
            rename_module_references(function, {old: candidate})

    def add_marked(self, blocks) -> None:
        """Record the module declarations marked with the kernel they belong to, and keep one of each."""
        kept, names = [], set()
        variables = getattr(self.ast, "global_variables", None) or []
        for node in variables:
            owners = entry_argument_owners(node)
            if owners:
                self.pipelines.setdefault(node.name, set()).update(owners)
                if node.name in names:
                    continue
                names.add(node.name)
            elif _annotation(node, GRAPHICS_ARGUMENT_ANNOTATION):
                self.pipelines.setdefault(node.name, set()).add(_GRAPHICS)
            kept.append(node)
        if len(kept) != len(variables):
            self.ast.global_variables = kept
        for block in blocks:
            owners = entry_argument_owners(block)
            if owners:
                self.pipelines.setdefault(block.name, set()).update(owners)
            elif _annotation(block, GRAPHICS_ARGUMENT_ANNOTATION):
                self.pipelines.setdefault(block.name, set()).add(_GRAPHICS)

    def bind(self, pipeline, node) -> None:
        """Record that an entry point of ``pipeline`` binds ``node``."""
        self.pipelines.setdefault(node.name, set()).add(pipeline)

    def annotate(self, node) -> None:
        """Record on ``node`` the pipelines that bind it, for :func:`resources_meet`."""
        pipelines = self.pipelines.get(getattr(node, "name", None))
        if pipelines is not None:
            node.add_annotation(_PIPELINES_ANNOTATION, frozenset(pipelines))

    def meet(self, first, second) -> bool:
        """Whether one pipeline may bind both of the resources named, which then need two slots."""
        first, second = self.pipelines.get(first), self.pipelines.get(second)
        return first is None or second is None or bool(first & second)


def entry_pipelines(entries):
    """``(entry point, pipeline)`` for each of the ``(stage name, entry point)`` pairs.

    A compute shader is a pipeline of its own, called by its name, or by its name and number when several entry points
    are called ``main``. All stages of a graphics program share one.
    """
    names = set()
    for number, (stage_name, entry) in enumerate(entries):
        pipeline = _GRAPHICS
        if stage_name == "compute":
            pipeline = entry.name if entry.name not in names else (entry.name, number)
            names.add(entry.name)
        yield entry, pipeline


def resource_signature(node):
    """What two declarations of one resource, in different entry points, have in common."""
    # Memory qualifiers can live on the parameter itself, outside its type and binding
    # attributes. Two kernels can use the same slot and name with different access rules.
    return declaration_signature(node), structural_signature(
        getattr(node, "resource_qualifiers", None) or ()
    )


def _module_signatures(ast) -> dict:
    """The signature of each module variable by name, and ``None`` for the other names of the module."""
    names = {}
    for block in getattr(ast, "cbuffers", None) or []:
        for node in (block, *(getattr(block, "members", None) or [])):
            names[getattr(node, "name", None)] = None
    for field in ("constants", "structs", "functions"):
        for node in getattr(ast, field, None) or []:
            names[getattr(node, "name", None)] = None
    for variable in getattr(ast, "global_variables", None) or []:
        names[getattr(variable, "name", None)] = resource_signature(variable)
    return names


def _bound_resources(ast, entries, is_resource) -> list:
    """``(pipeline, entry point, helpers, node)`` for each resource among the parameters of an entry point, and among
    the variables of its stage, whose functions ``helpers`` may name it too."""
    stages = [
        (stage_name, stage)
        for stage_name, stage in entries(ast)
        if stage.entry_point is not None
    ]
    pipelines = entry_pipelines((name, stage.entry_point) for name, stage in stages)
    return [
        (pipeline, entry, helpers, node)
        for (_stage_name, stage), (entry, pipeline) in zip(stages, pipelines)
        for helpers, declarations in (
            (None, getattr(entry, "parameters", None)),
            (
                getattr(stage, "local_functions", None) or [],
                getattr(stage, "local_variables", None),
            ),
        )
        for node in declarations or []
        if is_resource(node)
    ]


def _stage_blocks(ast, entries) -> list:
    """``(pipeline, block)`` for each constant block that only one stage declares."""
    shared = {
        getattr(block, "name", None) for block in getattr(ast, "cbuffers", None) or []
    }
    stages = [
        (stage_name, stage)
        for stage_name, stage in entries(ast)
        if stage.entry_point is not None
    ]
    pipelines = entry_pipelines((name, stage.entry_point) for name, stage in stages)
    return [
        (pipeline, block)
        for (_stage_name, stage), (_entry, pipeline) in zip(stages, pipelines)
        for block in getattr(stage, "local_cbuffers", None) or []
        if getattr(block, "name", None) not in shared
    ]


def _clashes(ast, bound):
    """The ``bound`` resources that share a name with a different declaration."""
    declared = _module_signatures(ast) if bound else {}
    for resource in bound:
        node = resource[-1]
        signature = resource_signature(node)
        if declared.setdefault(node.name, signature) != signature:
            yield resource


def separate_entry_resources(ast, entries=None, is_resource=None):
    """``(ast, resources)``: ``ast``, or a copy, in which every resource has one name, and its :class:`EntryResources`.

    ``entries(ast)`` gives the ``(stage name, stage)`` pairs of the entry points whose parameters, and whose stage's
    own variables, the target declares at module scope, and ``is_resource`` tells which of those are resources.
    """
    ast = separate_entry_argument_names(ast)
    bound = _bound_resources(ast, entries, is_resource) if entries else []
    if any(_clashes(ast, bound)):
        ast = deepcopy(ast)
        bound = _bound_resources(ast, entries, is_resource)
    resources = EntryResources(ast)
    for _pipeline, entry, helpers, node in _clashes(ast, bound):
        resources.rename(entry, node, helpers)
    entry_points = {}
    for pipeline, entry, _helpers, node in bound:
        resources.bind(pipeline, node)
        entry_points.setdefault(node.name, set()).add(id(entry))

    stage_blocks = _stage_blocks(ast, entries) if entries else []
    for pipeline, block in stage_blocks:
        resources.bind(pipeline, block)
    blocks = list(getattr(ast, "cbuffers", None) or [])
    resources.add_marked(blocks)
    blocks += [block for _pipeline, block in stage_blocks]
    for node in (*(getattr(ast, "global_variables", None) or []), *blocks):
        resources.annotate(node)
    for _pipeline, _entry, _helpers, node in bound:
        resources.annotate(node)
        node.add_annotation(_ENTRIES_ANNOTATION, frozenset(entry_points[node.name]))
    for node in (*(getattr(ast, "global_variables", None) or []), *blocks):
        names = _annotation(node, GRAPHICS_ENTRIES_ANNOTATION)
        if names and entries:
            node.add_annotation(
                _ENTRIES_ANNOTATION,
                frozenset(
                    id(stage.entry_point)
                    for _stage_name, stage in entries(ast)
                    if getattr(stage.entry_point, "name", None) in names
                ),
            )
    return ast, resources


def _annotation(node, key):
    get_annotation = getattr(node, "get_annotation", None)
    return get_annotation(key) if callable(get_annotation) else None


def resources_meet(first, second) -> bool:
    """Whether one pipeline may bind both resources, which then need two slots."""
    first = _annotation(first, _PIPELINES_ANNOTATION)
    second = _annotation(second, _PIPELINES_ANNOTATION)
    return first is None or second is None or bool(first & second)


def resources_of_different_entries(first, second) -> bool:
    """Whether the resources are parameters of entry points that share none, such as a vertex and a fragment one."""
    first = _annotation(first, _ENTRIES_ANNOTATION)
    second = _annotation(second, _ENTRIES_ANNOTATION)
    return first is not None and second is not None and not first & second
