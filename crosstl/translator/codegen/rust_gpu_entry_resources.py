"""One Vulkan slot for each resource that an entry point takes as a parameter.

:mod:`.rust_gpu_entry_buffers` declares the buffers, constant references, textures, images and samplers of an entry
point's parameter list at module scope, where the rust-gpu output binds resources. This module gives those declarations
names and numbers that do not collide:

- A CUDA, HIP, OpenCL C or Metal source numbers the resources of each kernel from 0, and its kernels often reuse a
  parameter name. Each compute entry point is a pipeline of its own, so two of them may bind different resources to one
  slot, as the SPIR-V output does. The entry points of the other stages belong to one pipeline and share its slots.
  A resource that two entry points declare alike is declared once; another one of the same name is renamed to
  ``<entry>_<name>``. The OpenCL C importer declares a kernel's resources at module scope itself, and marks each with
  the kernel (:mod:`.hlsl_entry_arguments`).
- MSL numbers buffers, textures and samplers in separate tables, and a Vulkan descriptor set has one range. The slots
  follow the rule of the SPIR-V output (:mod:`.spirv_argument_tables`): buffers, then textures, then samplers, each at
  its index when that slot is free in the pipeline and at the next free one otherwise.
"""

from __future__ import annotations

from ..ast import AttributeNode, LiteralNode, PrimitiveType
from .ast_walk import walk_ast_values
from .hlsl_entry_arguments import entry_argument_owner, rename_references

__all__ = ["RustEntryResources", "pipeline_of"]

_GRAPHICS = ("graphics",)
# MSL's argument tables in the order their resources take slots (:mod:`.spirv_argument_tables`).
_TABLES = {"buffer": 0, "texture": 1, "sampler": 2}
_INDEXED_ELSEWHERE = frozenset({"register", "vk_binding"})


def _attribute_names(node) -> set:
    return {
        str(getattr(attribute, "name", "")).lower()
        for attribute in getattr(node, "attributes", None) or []
    }


class RustEntryResources:
    """The module declarations made from entry-point parameters, and the pipelines that bind each."""

    def __init__(self, generator, ast):
        self.generator = generator
        self.ast = ast
        self.pipelines = {}
        self.entry_pipelines = {}
        self.entries = []
        self.used = None
        # The names of parameters, which a helper cannot mean: the same name there is its own.
        self.parameters = set()

    # -- names ----------------------------------------------------------------------------------------------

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

    def rename(self, function, node) -> None:
        """Give ``node``, declared from a parameter of ``function``, a name no other declaration has."""
        base = candidate = f"{function.name}_{node.name}"
        used, suffix = self._program_names(), 1
        while candidate in used:
            candidate, suffix = f"{base}_{suffix}", suffix + 1
        used.add(candidate)
        old, node.name = node.name, candidate
        rename_references(function, {old: candidate})

    # -- slots ----------------------------------------------------------------------------------------------

    def add_marked(self) -> None:
        """Record the module declarations marked with the kernel they belong to, and keep one of each."""
        kept, names = [], set()
        for node in self.ast.global_variables:
            owner = entry_argument_owner(node)
            if owner is not None:
                self.pipelines.setdefault(node.name, set()).add(owner)
                if node.name in names:
                    continue
                names.add(node.name)
            kept.append(node)
        self.ast.global_variables = kept
        for block in self.generator.get_cbuffer_nodes(self.ast):
            owner = entry_argument_owner(block)
            if owner is not None:
                self.pipelines.setdefault(block.name, set()).add(owner)

    def alias(self, name, spelled) -> None:
        """Let ``spelled`` name the resource ``name``."""
        if name in self.pipelines:
            self.pipelines[spelled] = self.pipelines[name]
        if name in self.parameters:
            self.parameters.add(spelled)

    def add(self, entry, pipeline, node) -> None:
        """Record that entry point ``entry`` of ``pipeline`` binds ``node``."""
        self.pipelines.setdefault(node.name, set()).add(pipeline)
        self.parameters.add(node.name)
        if not self.entries or self.entries[-1][0] is not entry:
            self.entries.append((entry, []))
        self.entries[-1][1].append(node)

    def meet(self, first, second) -> bool:
        """Whether one pipeline may bind both resources, which then need two slots."""
        first, second = self.pipelines.get(first), self.pipelines.get(second)
        return first is None or second is None or bool(first & second)

    def takes(self, entry, name) -> bool:
        """Whether entry point ``entry`` may bind the resource ``name``, which another entry's parameter may be."""
        pipelines = self.pipelines.get(name)
        return pipelines is None or self.entry_pipelines.get(entry.name) in pipelines

    def _table_index(self, node):
        """``(table order, index)`` of an MSL index, ``None`` for a resource without a number, or ``False`` for one
        that another rule places."""
        names = _attribute_names(node)
        if names & _INDEXED_ELSEWHERE or "binding" in names:
            return False
        for attribute in getattr(node, "attributes", None) or []:
            table = _TABLES.get(str(getattr(attribute, "name", "")).lower())
            if table is None:
                continue
            index = self.generator.explicit_rust_resource_binding_index(node)
            return False if index is None else (table, index)
        return None

    def place(self) -> None:
        """Write the slot of every resource without a Vulkan binding as its ``@ binding``."""
        generator = self.generator
        taken = []
        for node in self._declarations():
            if "binding" in _attribute_names(node):
                index = generator.explicit_rust_resource_binding_index(node)
                if index is not None:
                    taken.append(
                        (generator.explicit_rust_resource_set_index(node), index, node)
                    )
        for _entry, nodes in self.entries:
            claims = []
            for order, node in enumerate(nodes):
                index = self._table_index(node)
                if index is not False:
                    claims.append((index is None, index or (0, 0), order, node))
            for *_rank, index, _order, node in sorted(claims, key=lambda c: c[:3]):
                descriptor_set = generator.explicit_rust_resource_set_index(node)
                slot = index[1]
                while any(
                    (descriptor_set, slot) == (other_set, other_slot)
                    and self.meet(node.name, other.name)
                    for other_set, other_slot, other in taken
                ):
                    slot += 1
                taken.append((descriptor_set, slot, node))
                node.attributes = [
                    attribute
                    for attribute in node.attributes
                    if str(getattr(attribute, "name", "")).lower() not in _TABLES
                ] + [
                    AttributeNode("binding", [LiteralNode(slot, PrimitiveType("int"))])
                ]

    def _declarations(self):
        ast = self.ast
        yield from getattr(ast, "global_variables", None) or []
        yield from self.generator.get_cbuffer_nodes(ast)
        for stage in (getattr(ast, "stages", None) or {}).values():
            yield from getattr(stage, "local_variables", None) or []
            yield from getattr(stage, "local_cbuffers", None) or []


def pipeline_of(stage_name, entry):
    """The pipeline of an entry point: its own for a compute shader, and one for all stages of a graphics program."""
    return entry.name if stage_name == "compute" else _GRAPHICS
