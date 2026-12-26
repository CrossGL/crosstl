"""One Vulkan slot for each resource that an entry point takes as a parameter.

:mod:`.rust_gpu_entry_buffers` declares the buffers, constant references, textures, images and samplers of an entry
point's parameter list at module scope, where the rust-gpu output binds resources. This module gives those declarations
numbers that do not collide within a pipeline (:mod:`.entry_resources` tells which resources may share a slot).

MSL numbers buffers, textures and samplers in separate tables, and a Vulkan descriptor set has one range. The slots
follow the rule of the SPIR-V output (:mod:`.spirv_argument_tables`): buffers, then textures, then samplers, each at
its index when that slot is free in the pipeline and at the next free one otherwise.
"""

from __future__ import annotations

from ..ast import AttributeNode, LiteralNode, PrimitiveType
from .entry_resources import EntryResources

__all__ = ["RustEntryResources"]

# MSL's argument tables in the order their resources take slots (:mod:`.spirv_argument_tables`).
_TABLES = {"buffer": 0, "texture": 1, "sampler": 2}
_INDEXED_ELSEWHERE = frozenset({"register", "vk_binding"})
_PIPELINE_ANNOTATION = "rust_entry_pipeline"


def _attribute_names(node) -> set:
    return {
        str(getattr(attribute, "name", "")).lower()
        for attribute in getattr(node, "attributes", None) or []
    }


class RustEntryResources(EntryResources):
    """The module declarations made from entry-point parameters, and the slots they take."""

    def __init__(self, generator, ast):
        super().__init__(ast)
        self.generator = generator
        self.entries = []
        # The names of parameters, which a helper cannot mean: the same name there is its own.
        self.parameters = set()

    def alias(self, name, spelled) -> None:
        """Let ``spelled`` name the resource ``name``."""
        if name in self.pipelines:
            self.pipelines[spelled] = self.pipelines[name]
        if name in self.parameters:
            self.parameters.add(spelled)

    def add(self, entry, pipeline, node) -> None:
        """Record that entry point ``entry`` of ``pipeline`` binds ``node``."""
        self.bind(pipeline, node)
        self.parameters.add(node.name)
        if not self.entries or self.entries[-1][0] is not entry:
            self.entries.append((entry, []))
        self.entries[-1][1].append(node)

    def takes(self, entry, name) -> bool:
        """Whether entry point ``entry`` may bind the resource ``name``, which another entry's parameter may be."""
        pipelines = self.pipelines.get(name)
        return (
            pipelines is None or entry.get_annotation(_PIPELINE_ANNOTATION) in pipelines
        )

    def place_entry(self, entry, pipeline) -> None:
        """Record that ``entry`` belongs to ``pipeline``."""
        entry.add_annotation(_PIPELINE_ANNOTATION, pipeline)

    def pipeline_of(self, entry):
        """The pipeline that :meth:`place_entry` recorded for ``entry``, or ``None``."""
        return entry.get_annotation(_PIPELINE_ANNOTATION) if entry is not None else None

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
