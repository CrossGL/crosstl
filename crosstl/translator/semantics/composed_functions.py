"""Built-ins of HLSL and Slang that a target lacks, written as the conversions and tests they stand for.

* ``clip(x)`` discards the fragment when a component of ``x`` is below zero.
* ``asint16`` and ``asuint16`` of 16-bit integers convert between them, which keeps the bits, and ``asfloat16`` of a
  half is its operand.
* ``unpack_s8s16`` and ``unpack_u8u16`` are ``unpack_s8s32`` and ``unpack_u8u32`` in 16-bit integers.
* ``NonUniformResourceIndex(i)`` marks an index that differs between invocations. WGSL has no such mark: an index is
  used as it is.
* ``textureSamples`` of a storage image, which HLSL's ``GetDimensions`` imports as, is ``imageSamples``.

``clip`` reads the components of its operand, so it becomes a CrossGL helper function for the operand type. A call
whose operand type is not known stays as it is, and so does a function the program defines itself.
"""

from __future__ import annotations

import functools
import re

from .. import ast as A
from .helpers import HELPER_MARK, _parse, is_helper
from .hub_types import HubType, call_name, iter_functions
from .rewrite import call, child_slot_list, clone, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["PREFIX", "lower_composed_functions"]

PREFIX = "cgl_rule_composed_"
_MARK = "composed_functions"
_KEEPING_TARGETS = frozenset({"", "cgl", "crossgl"})
_BIT_CASTS = {"asint16": "i", "asuint16": "u"}
_UNPACKS = {
    "unpack_s8s16": ("unpack_s8s32", "i"),
    "unpack_u8u16": ("unpack_u8u32", "u"),
}
# The functions each target has, under the same name or one that its generator writes.
_NARROW = frozenset(_BIT_CASTS) | frozenset(_UNPACKS) | {"asfloat16"}
_NATIVE = {
    "directx": _NARROW,
    "hlsl": _NARROW,
    "slang": _NARROW,
    "opengl": frozenset(_UNPACKS),
    "metal": frozenset(_UNPACKS),
    "wgsl": frozenset(_UNPACKS),
}
_WITHOUT_CLIP = frozenset({"wgsl", "rust"})
_WITHOUT_INDEX_MARK = frozenset({"wgsl"})
_SCALARS = {
    ("i", 16): ("int16_t", "i16vec"),
    ("u", 16): ("uint16_t", "u16vec"),
    ("f", 16): ("float16_t", "f16vec"),
    ("f", 32): ("float", "vec"),
    ("f", 64): ("double", "dvec"),
}


def _spelling(value: HubType):
    names = _SCALARS.get((value.kind, value.bits))
    if names is None:
        return None
    return names[0] if value.lanes == 1 else f"{names[1]}{value.lanes}"


@functools.lru_cache(maxsize=None)
def _clip(value):
    """The parsed helper of ``clip`` for operands of the type ``value``."""
    spelling, zero = _spelling(value), f"{_spelling(value.scalar)}(0.0)"
    parts = ["cgl_x"]
    if value.lanes > 1:
        parts = [f"cgl_x.{lane}" for lane in "xyzw"[: value.lanes]]
    below = " || ".join(f"{part} < {zero}" for part in parts)
    (function,) = _parse(
        "shader __cgl_rule_helpers {\n"
        f"void {PREFIX}clip_{spelling}({spelling} cgl_x) {{ if ({below}) {{ discard; }} }}"
        "\n}\n"
    )
    return function


class _Composed(ScopedWalker):
    def __init__(self, program, target):
        super().__init__(program)
        self.target = target
        self.native = _NATIVE.get(target, frozenset()) | frozenset(self.scope.functions)
        self.needed = {}

    def _walk(self, node):
        super()._walk(node)
        if isinstance(node, A.VariableNode):
            self.visit(node)

    def visit(self, node):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if not isinstance(child, A.FunctionCallNode):
                continue
            replacement = self._replacement(child)
            if replacement is not None:
                replacement.source_location = child.source_location
                set_child(node, field, key, replacement)

    def _replacement(self, node):
        name, arguments = call_name(node), list(node.arguments or [])
        if name in self.native:
            return None
        if name in _UNPACKS and len(arguments) == 1:
            wide, kind = _UNPACKS[name]
            result = HubType(kind, 16, 4)
            return _mark(call(_spelling(result), [call(wide, arguments)]), result)
        if len(arguments) != 1:
            return None
        if name == "clip" and self.target in _WITHOUT_CLIP:
            return self._clip(arguments[0])
        if name == "NonUniformResourceIndex" and self.target in _WITHOUT_INDEX_MARK:
            return arguments[0]
        if name == "textureSamples":
            declared = getattr(self.scope.node_type(arguments[0]), "name", None)
            is_image = re.fullmatch(r"[iu]?image\w+", str(declared))
            return call("imageSamples", arguments) if is_image else None
        value = self.scope.infer(arguments[0])
        if value is None or value.bits != 16:
            return None
        if name in _BIT_CASTS and value.kind in "iu":
            result = HubType(_BIT_CASTS[name], 16, value.lanes)
            return _mark(call(_spelling(result), arguments), result)
        if name == "asfloat16" and value.kind == "f":
            return arguments[0]
        return None

    def _clip(self, operand):
        value = self.scope.infer(operand)
        if value is None or value.kind != "f" or _spelling(value) is None:
            return None
        helper = _clip(value)
        self.needed.setdefault(helper.name, helper)
        return call(helper.name, [operand])


def _mark(node, value: HubType):
    node.annotations["cgl_rule_type"] = value
    return node


def lower_composed_functions(program, target) -> None:
    """Rewrite these calls of ``program`` in place for ``target``."""
    target = str(target or "").lower()
    if target in _KEEPING_TARGETS or not isinstance(program, A.ShaderNode):
        return
    walker = _Composed(program, target)
    walker.run_program()
    defined = {
        function.name for function in iter_functions(program) if is_helper(function)
    }
    added = []
    for name, definition in sorted(walker.needed.items()):
        if name not in defined:
            function = clone(definition)
            function.annotations[HELPER_MARK] = _MARK
            added.append(function)
    program.functions[0:0] = added
