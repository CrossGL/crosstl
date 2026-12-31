"""The texel format of images with atomic operations, where the source leaves it to the host.

An atomic operation needs an image in the format ``r32i`` or ``r32ui`` (GLSL 4.60 section 8.12; ``RWTexture2D<uint>`` in
HLSL and Slang). Metal states no format: ``texture2d<uint, access::read_write>`` may have any with unsigned integers,
and a kernel that calls ``atomic_fetch_add`` on it requires ``MTLPixelFormatR32Uint`` of the host.
:func:`state_atomic_image_formats` writes that format on each image that such an operation reaches, through the
parameters of functions too, and tells WGSL output which images need naga's access ``atomic``.
"""

from __future__ import annotations

import re

from .. import ast as A
from ..wide_image_types import WIDE_IMAGE_FORMATS
from .hub_types import call_name, iter_functions, resource_declarations
from .scoped_walk import ScopedWalker, parameter_type

__all__ = [
    "ATOMIC_TEXELS",
    "named_resource_type",
    "state_atomic_image_formats",
]

# The attribute, in WGSL output only, of an image whose texels atomic operations change.
ATOMIC_TEXELS = "atomic_texels"

_IMAGE = re.compile(r"(?P<kind>[iu](?:64)?)image(?:1D|1DArray|2D|2DArray|3D|Buffer)")
_FORMAT = re.compile(r"r(?:g|gb|gba)?(?:8|16|32|64|10|11|9).*")
_ATOMIC = "imageAtomic"
_ELEMENT_TYPES = frozenset({"directx", "slang"})
_TARGETS = frozenset({"directx", "opengl", "slang", "spirv", "vulkan", "wgsl"})


def state_atomic_image_formats(program, target) -> None:
    """Write ``@r32i`` or ``@r32ui`` on the images of ``program`` that atomic operations use, for a ``target`` that asks."""
    if target not in _TARGETS or not isinstance(program, A.ShaderNode):
        return
    images = []
    for declaration in resource_declarations(program):
        named = named_resource_type(parameter_type(declaration), _IMAGE)
        if named is not None:
            images.append((declaration, named))
    if not images:
        return
    uses = _Uses(program)
    uses.run_program()
    atomic = uses.atomic
    size = -1
    while len(atomic) != size:
        size = len(atomic)
        for argument, parameter in uses.passed:
            if argument in atomic or parameter in atomic:
                atomic.update((argument, parameter))
    for declaration, named in images:
        if id(named) not in atomic:
            continue
        if target == "wgsl" and not named.name.endswith("Buffer"):
            declaration.attributes = [
                *(getattr(declaration, "attributes", None) or []),
                A.AttributeNode(ATOMIC_TEXELS, []),
            ]
        if not _states_format(declaration, target):
            kind = _IMAGE.fullmatch(named.name)["kind"]
            name = WIDE_IMAGE_FORMATS.get(kind) or f"r32{'i' if kind == 'i' else 'ui'}"
            attributes = getattr(declaration, "attributes", None) or []
            # What is left says that the host chooses the format.
            kept = [other for other in attributes if other.name != "format"]
            declaration.attributes = [*kept, A.AttributeNode(name, [])]


def named_resource_type(node, names):
    """The type node under arrays and references whose name the pattern ``names`` matches, or ``None``."""
    while node is not None and not isinstance(node, str):
        inner = getattr(node, "element_type", None) or getattr(
            node, "referenced_type", None
        )
        if inner is None:
            name = getattr(node, "name", None)
            return node if isinstance(name, str) and names.fullmatch(name) else None
        node = inner
    return None


def _states_format(declaration, target):
    for attribute in getattr(declaration, "attributes", None) or []:
        names = [attribute.name]
        if attribute.name == "format":
            names = [getattr(value, "name", value) for value in attribute.arguments]
        if any(_FORMAT.fullmatch(str(name)) for name in names):
            return True
        # HLSL's element type says the same where the target has it.
        if attribute.name == "texel" and target in _ELEMENT_TYPES:
            return True
    return False


class _Uses(ScopedWalker):
    """Which images atomic operations use, and which are passed to which parameters, by their type nodes."""

    def __init__(self, program):
        super().__init__(program)
        self.atomic = set()
        self.passed = []
        self.parameters = {}
        for function in iter_functions(program):
            for position, parameter in enumerate(function.parameters or []):
                named = named_resource_type(parameter_type(parameter), _IMAGE)
                if named is not None:
                    key = (function.name, len(function.parameters), position)
                    self.parameters.setdefault(key, []).append(id(named))

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        name = str(call_name(node))
        for position, argument in enumerate(node.arguments):
            named = named_resource_type(self.scope.node_type(argument), _IMAGE)
            if named is None:
                continue
            if name.startswith(_ATOMIC):
                self.atomic.add(id(named))
            key = (name, len(node.arguments), position)
            for parameter in self.parameters.get(key, ()):
                self.passed.append((id(named), parameter))
