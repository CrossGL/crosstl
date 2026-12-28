"""Method calls that name elements: the unchecked accesses of arrays, and the ``map`` of glam's vectors.

``unsafe { textures.index(i) }`` of a ``RuntimeArray`` and ``unsafe { values.index_unchecked(i) }`` of a slice are
references to the element (rust-gpu 0.11, ``runtime_array.rs`` and ``arch.rs`` of ``crates/spirv-std/src``). They import
as ``textures[i]`` and ``values[i]``, which read, write and sample as any other element. ``v.map(|x| x * k)`` imports as the
vector of the closure's results, ``vec3((v.x * k), (v.y * k), (v.z * k))``. The closure may use the values around it.
"""

from __future__ import annotations

from .non_uniform_images import is_sampled_array
from .RustAst import ArrayAccessNode, BlockNode, ClosureNode, MemberAccessNode
from .variant_values import PLACE

__all__ = ["RustElementAccessMixin"]

_ARRAY_METHODS = frozenset({"index", "index_mut"})
_SLICE_METHODS = frozenset(
    {"index_unchecked", "index_unchecked_mut", "get_unchecked", "get_unchecked_mut"}
)


class RustElementAccessMixin:
    """Members of ``RustToCrossGLConverter`` for calls that name elements (module docstring)."""

    non_uniform_samples = False

    def element_index(self, node):
        """Mark sampled descriptor arrays, leaving ordinary memory indices alone."""
        index = self.generate_expression(node.index)
        if self.non_uniform_samples and not index.isdecimal():
            array_type = self.map_type(self.infer_value_type(node.array) or "")
            if is_sampled_array(array_type):
                return f"NonUniformResourceIndex({index})"
        return index

    def indexed_element(self, node):
        """The element that the method call ``node`` refers to, as an ``ArrayAccessNode``, or ``None``."""
        callee = getattr(node, "name", None)
        if (
            not isinstance(callee, MemberAccessNode)
            or callee.member not in _ARRAY_METHODS | _SLICE_METHODS
            or len(node.args) != 1
        ):
            return None
        receiver = self.infer_value_type(callee.object)
        if not isinstance(receiver, str):
            return None
        base = self.strip_reference_type(self.strip_lifetime_type_syntax(receiver))
        base = base.strip()
        name = base.partition("<")[0].rsplit("::", 1)[-1]
        # A ``RuntimeArray`` or a slice that is a resource has the type of the CrossGL buffer.
        if (
            name in {"RuntimeArray", "StructuredBuffer", "RWStructuredBuffer"}
            or base.startswith("[")
            and callee.member in _SLICE_METHODS
        ):
            return ArrayAccessNode(callee.object, node.args[0])
        return None

    def format_vector_map(self, node):
        """The CrossGL of ``v.map(|x| ..)`` for a glam vector ``v``, or ``None``."""
        callee = node.name
        if callee.member != "map" or len(node.args) != 1:
            return None
        closure = node.args[0]
        vector = self.map_type(self.infer_value_type(callee.object) or "")
        width = self.VECTOR_COMPONENT_COUNTS.get(vector)
        if (
            width is None
            or not isinstance(closure, ClosureNode)
            or len(closure.params) != 1
            or not isinstance(closure.params[0].pattern, str)
            or isinstance(closure.body, BlockNode)
            or self.expression_has_side_effects(callee.object)
        ):
            return None
        value = self.generate_expression(callee.object)
        if not PLACE.fullmatch(value):
            value = f"({value})"
        parameter = closure.params[0].pattern
        elements = []
        for component in "xyzw"[:width]:
            with self.inference_scope():
                self.add_value_type(
                    parameter, self.vector_element_scalar_type(vector) or "double"
                )
                scope = self.current_name_alias_scope()
                scope[parameter] = f"{value}.{component}"
                elements.append(self.generate_expression(closure.body))
        return f"{vector}({', '.join(elements)})"
