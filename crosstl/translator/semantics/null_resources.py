"""Metal's tests for acceleration structures that the host left unbound.

``is_null_instance_acceleration_structure(s)`` tells whether the host set the argument (MSL 4 section 6.18.1). No other
target can ask about an acceleration structure: Vulkan's is valid, or rays miss everything in it, so the test is false.
Textures have an answer from the host (:mod:`.buffer_identity`).
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, iter_functions
from .overloaded_functions import fitting_overloads
from .rewrite import child_slot_list, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["lower_null_resource_tests"]

_TARGETS = frozenset({"opengl", "slang", "spirv", "vulkan", "wgsl"})
_SCENES = frozenset(
    {
        "is_null_acceleration_structure",
        "is_null_instance_acceleration_structure",
        "is_null_primitive_acceleration_structure",
    }
)

_SCENE_TYPES = frozenset(
    {
        "accelerationStructureEXT",
        "accelerationStructureNV",
        "accelerationStructure",
        "RaytracingAccelerationStructure",
        "acceleration_structure",
        "instance_acceleration_structure",
        "primitive_acceleration_structure",
    }
)


def lower_null_resource_tests(program, target) -> None:
    """Write the null tests of ``program`` for a ``target`` that has none."""
    if target in _TARGETS and isinstance(program, A.ShaderNode):
        _Tests(program).run_program()


class _Tests(ScopedWalker):
    def __init__(self, program):
        super().__init__(program)
        self.overloads = {}
        if not _SCENES.isdisjoint(self.scope.functions):
            for function in iter_functions(program):
                if function.name in _SCENES:
                    self.overloads.setdefault(function.name, []).append(function)

    def _builtin(self, call):
        name = call_name(call)
        if name not in _SCENES:
            return False
        overloads = self.overloads.get(name)
        if not overloads:
            return True
        # Metal imports both raytracing::is_null_...(scene) and is_null_...(value)
        # without the namespace. Only fold a known scene that no user overload accepts.
        argument = self.scope.node_type(call.arguments[0])
        kind = (
            argument if isinstance(argument, str) else getattr(argument, "name", None)
        )
        return kind in _SCENE_TYPES and not fitting_overloads(
            overloads, call, self.scope
        )

    def visit(self, node):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if (
                isinstance(child, A.FunctionCallNode)
                and len(child.arguments) == 1
                and self._builtin(child)
            ):
                answer = A.LiteralNode(False, A.PrimitiveType("bool"))
                set_child(node, field, key, answer)

    def visit_declaration(self, node):
        self.visit(node)
