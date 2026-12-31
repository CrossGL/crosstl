"""Scalars where a vector is expected, written as vector constructors for the targets that convert nothing.

MSL and HLSL repeat a scalar over the components of the vector it initializes, is stored in, returned as or passed
as. The generators repeat most scalars themselves, but three kinds reached the output unrepeated:

- the result of a depth comparison, which looks like the four components of a sampled colour, and one component of
  a sample: ``return shadow.sample_compare(s, uv, ref);`` from a function that returns ``float4``;
- a scalar stored in several components, ``colour.xyz = 1.0``, which SPIR-V output refused;
- a scalar shifted by a vector, ``1 << counts``. GLSL, SPIR-V, WGSL and OpenCL C shift a scalar by a scalar only.

A texel is four components of the image's type, and HLSL converts what is stored: ``image[p] = 1``,
``image[p] = id.xyzx`` of an unsigned ``id``. The generators refused an integer stored in a ``float`` image.

:func:`repeat_scalar_stores` writes all of them as ``vecN(value)``. MSL and HLSL repeat a scalar themselves, so only
texels are converted for them.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, iter_functions, type_from_node
from .lane_reads import type_spelling
from .memory_places import literal_int
from .rewrite import call
from .scoped_walk import ScopedWalker, parameter_type

__all__ = ["repeat_scalar_stores"]

_KEEPING_TARGETS = frozenset({"", "cgl", "crossgl"})
# Targets that repeat the scalars themselves; their generators still need converted texels.
_REPEATING_TARGETS = frozenset({"directx", "hlsl", "metal"})
_CONSTRUCTORS = {
    ("f", 32): ("float", "vec"),
    ("i", 32): ("int", "ivec"),
    ("u", 32): ("uint", "uvec"),
    ("b", 1): ("bool", "bvec"),
}


def repeat_scalar_stores(program, target) -> None:
    """Repeat the scalars of ``program`` that ``target``'s generator would write where a vector belongs."""
    target = str(target or "").lower()
    if target not in _KEEPING_TARGETS and isinstance(program, A.ShaderNode):
        _ScalarStores(program, repeats=target not in _REPEATING_TARGETS).run_program()


class _ScalarStores(ScopedWalker):
    def __init__(self, program, repeats):
        super().__init__(program)
        self.repeats = repeats
        self.result = None
        self.parameters = {}
        for function in iter_functions(program):
            known = self.parameters.get(function.name)
            types = [
                type_from_node(parameter_type(p)) for p in function.parameters or []
            ]
            # An overloaded function's parameters depend on the call.
            self.parameters[function.name] = types if known is None else []

    def run(self, function, stage):
        self.result = type_from_node(getattr(function, "return_type", None))
        super().run(function, stage)

    def _walk(self, node):
        super()._walk(node)
        if isinstance(node, A.VariableNode) and self._is_sampled_scalar(
            node.initial_value
        ):
            node.initial_value = self._repeated(
                node.initial_value, type_from_node(node.var_type)
            )

    def visit(self, node):
        if isinstance(node, A.ReturnNode):
            if self._is_sampled_scalar(node.value):
                node.value = self._repeated(node.value, self.result)
        elif isinstance(node, A.AssignmentNode):
            if self._is_sampled_scalar(node.value) or (
                self.repeats
                and node.operator == "="
                and _stores_components(node.target)
            ):
                node.value = self._repeated(node.value, self.scope.infer(node.target))
                node.right = node.value
        elif isinstance(node, A.BinaryOpNode) and node.operator in ("<<", ">>"):
            if self.repeats:
                self._repeat_shifted_scalar(node)
        elif isinstance(node, A.BinaryOpNode):
            if self._is_sampled_scalar(node.left):
                node.left = self._repeated(node.left, self.scope.infer(node.right))
            if self._is_sampled_scalar(node.right):
                node.right = self._repeated(node.right, self.scope.infer(node.left))
        elif isinstance(node, A.FunctionCallNode):
            if call_name(node) == "imageStore" and len(node.arguments or []) == 3:
                self._convert_texel(node)
                return
            expected = self.parameters.get(call_name(node), [])
            for index, argument in enumerate(node.arguments or []):
                if index < len(expected) and self._is_sampled_scalar(argument):
                    # ``arguments`` and its ``args`` alias share one list.
                    node.arguments[index] = self._repeated(argument, expected[index])

    def _repeat_shifted_scalar(self, node):
        counts = self.scope.infer(node.right)
        if counts is None or counts.lanes == 1:
            return
        value = self.scope.infer(node.left)
        if value is not None and value.lanes == 1:
            vector = type_spelling(value.with_lanes(counts.lanes))
            if vector is not None:
                node.left = call(vector, [node.left])

    def _convert_texel(self, node):
        if "imageStore" in self.scope.functions:
            return
        texel = self.scope.infer(call("imageLoad", node.arguments[:2]))
        value = self.scope.infer(node.arguments[2])
        if texel is None or value is None:
            return
        if value.scalar == texel.scalar:
            # The generators repeat a scalar of the image's own type, where the format has more than one channel.
            return
        if value.lanes == 1:
            node.arguments[2] = self._repeated(node.arguments[2], texel)
        elif value.lanes == texel.lanes and value.kind in "iub" and value.bits <= 32:
            _scalar, vector = _CONSTRUCTORS[texel.kind, texel.bits]
            node.arguments[2] = call(f"{vector}{texel.lanes}", [node.arguments[2]])

    def _is_sampled_scalar(self, node):
        """Whether ``node`` is a depth comparison's result, or one component of a sample, as of a depth texture."""
        return self.repeats and self._is_sample(node, "textureCompare")

    def _is_sample(self, node, prefix):
        """Whether ``node`` is a call of a function whose name starts with ``prefix``, or chooses the result of one."""
        if isinstance(node, (A.MemberAccessNode, A.SwizzleNode)):
            components = _components(node)
            if components is None or len(components) != 1:
                return False
            node, prefix = _object(node), "texture"
        if isinstance(node, A.TernaryOpNode):
            arms = [node.true_expr, node.false_expr]
        elif isinstance(node, A.FunctionCallNode) and call_name(node) == "select":
            arms = (node.arguments or [])[:2]
        else:
            arms = []
        if arms and "select" not in self.scope.functions:
            return any(self._is_sample(arm, prefix) for arm in arms)
        name = call_name(node) if isinstance(node, A.FunctionCallNode) else None
        return (
            isinstance(name, str)
            and name.startswith(prefix)
            and name not in self.scope.functions
        )

    def _repeated(self, node, expected):
        """``node`` as ``expected``'s vector type when it is a scalar, else ``node`` itself."""
        value = self.scope.infer(node)
        if value is None and _components(node) is not None:
            sample = self.scope.infer(_object(node))
            value = sample.scalar if sample is not None else None
        if value is None or expected is None or value.lanes > 1 or expected.lanes == 1:
            return node
        names = _CONSTRUCTORS.get((expected.kind, expected.bits))
        if names is None:
            return node
        scalar, vector = names
        literal = literal_int(node) if expected.kind == "f" else None
        if literal is not None:
            node = A.LiteralNode(float(literal), A.PrimitiveType(scalar))
        elif value.scalar != expected.scalar:
            node = call(scalar, [node])
        return call(f"{vector}{expected.lanes}", [node])


def _object(node):
    return node.vector_expr if isinstance(node, A.SwizzleNode) else node.object_expr


def _components(node):
    """The vector components a swizzle or member access names, or ``None``."""
    if isinstance(node, A.SwizzleNode):
        names = node.components
    else:
        names = getattr(node, "member", None)
    if not isinstance(names, str) or not 1 <= len(names) <= 4:
        return None
    return names if any(set(names) <= set(s) for s in ("xyzw", "rgba")) else None


def _stores_components(target):
    """Whether ``target`` names several components of a vector, as ``v.xyz`` does."""
    components = _components(target)
    return components is not None and len(components) > 1
