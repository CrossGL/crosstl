"""One set of Vulkan descriptor slots for the stages of a graphics pipeline.

Each Metal function numbers its buffers, textures and samplers from 0, and the vertex and the fragment function of one
pipeline have argument tables of their own. A Vulkan pipeline has one layout, in which a ``(set, binding)`` names one
descriptor whatever stage reads it, so a vertex function's ``[[buffer(0)]]`` and a fragment function's need two slots,
as they have in the other targets (:mod:`.entry_resources`).

:class:`PipelineSlots` remembers which slots the parameters of the graphics entry points hold. A parameter goes around
the slots of the other stages, unless one of them declares the same resource there: the two are then one descriptor.
Entry points of one stage are never in one pipeline and may use the same slots, and a compute kernel is a pipeline of
its own.
"""

from __future__ import annotations

from .entry_resources import resource_signature

__all__ = ["GRAPHICS_MODELS", "PipelineSlots"]

GRAPHICS_MODELS = frozenset(
    {
        "Vertex",
        "Fragment",
        "Geometry",
        "TessellationControl",
        "TessellationEvaluation",
        "MeshEXT",
        "TaskEXT",
        "MeshNV",
        "TaskNV",
    }
)


class PipelineSlots:
    """The slots that entry point parameters hold, by the execution model of the entry point."""

    def __init__(self):
        self.model = None
        self.holders = {}

    def enter(self, model) -> None:
        """The parameters asked for and recorded next belong to an entry point of ``model``."""
        self.model = model if model in GRAPHICS_MODELS else None

    def leave(self) -> None:
        self.model = None

    def others(self) -> frozenset:
        """The slots that entry points of the other stages of a pipeline hold."""
        if self.model is None:
            return frozenset()
        return frozenset(
            slot
            for slot, held in self.holders.items()
            if any(model != self.model for model, _signature in held)
        )

    def closed(self, slot, node) -> bool:
        """Whether an entry point of another stage holds another resource than ``node`` at ``slot``."""
        if self.model is None or slot not in self.holders:
            return False
        signature = resource_signature(node)
        return any(
            model != self.model and held != signature
            for model, held in self.holders[slot]
        )

    def shared(self, node):
        """The slot where another stage holds the resource that ``node`` declares too, or ``None``."""
        if self.model is None or not self.holders:
            return None
        signature = resource_signature(node)
        for slot, held in self.holders.items():
            if any(
                model != self.model and other == signature for model, other in held
            ) and not self.closed(slot, node):
                return slot
        return None

    def record(self, slot, node) -> None:
        if self.model is not None:
            self.holders.setdefault(slot, []).append(
                (self.model, resource_signature(node))
            )
