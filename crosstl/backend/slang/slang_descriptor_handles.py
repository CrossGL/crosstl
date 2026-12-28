"""Slang's ``DescriptorHandle<T>``: an index into a descriptor heap that can be stored anywhere.

.. code-block:: slang

    struct Material { DescriptorHandle<Texture2D> albedo; SamplerState.Handle samp; float scale; }
    ... material.albedo.Sample(material.samp, uv) ...

A handle is a ``uint2`` whose first number is the index (Slang User's Guide, "DescriptorHandle for Bindless Descriptor
Access"), and Slang converts it to the resource wherever one is needed. The importer declares the ``uint2`` and writes
the conversion as the element of the heap that HLSL has for it::

    ((Texture2D<float4>)ResourceDescriptorHeap[material.albedo.x]).Sample(...)

``nonuniform(handle)`` becomes ``NonUniformResourceIndex`` around the index.
"""

from __future__ import annotations

import re

from ..import_refusals import SlangImportRefused
from .slang_object_nodes import ObjectProblem, map_texts, nodes_below, reference, texts
from .slang_type_names import split_generic
from .SlangAst import (
    ArrayAccessNode,
    ASTNode,
    FunctionCallNode,
    MemberAccessNode,
    MethodCallNode,
    UnaryOpNode,
    VectorConstructorNode,
)

__all__ = [
    "DescriptorHandles",
    "TYPED_HANDLE_CALLS",
    "handle_element",
    "handle_type",
    "uses_handles",
]

HANDLE = "DescriptorHandle"
TYPED_HANDLE_CALLS = frozenset(
    {
        "defaultGetDescriptorFromHandle",
        "getDescriptorFromDynamicResourceHeap",
    }
)
_SHORT = ".Handle"
_COMBINED = re.compile(r"Sampler\dD|Sampler\dDArray|SamplerCube")
_WRITTEN = re.compile(rf"\b{HANDLE}<")
_HEAPS = {"SamplerDescriptorHeap", "ResourceDescriptorHeap"}


def handle_element(kind):
    """``T`` for ``DescriptorHandle<T>``, else ``None``."""
    base, arguments = split_generic(kind)
    return arguments[0] if base == HANDLE and arguments else None


def handle_type(text):
    """``Texture2D.Handle`` spelled ``DescriptorHandle<Texture2D>``, inside the arguments of a type too."""
    while _SHORT in text:
        end = text.index(_SHORT)
        start, depth = end, 0
        while start > 0:
            character = text[start - 1]
            depth += (character == ">") - (character == "<")
            if depth < 0 or depth == 0 and not re.match(r"[\w<]", character):
                break
            start -= 1
        text = f"{text[:start]}{HANDLE}<{text[start:end]}>{text[end + len(_SHORT):]}"
    return text


def _stored(text):
    """``text`` with every handle type replaced by the ``uint2`` that holds one."""
    while (found := _WRITTEN.search(text)) is not None:
        start = found.start()
        depth, end = 0, start + len(HANDLE)
        while end < len(text):
            depth += (text[end] == "<") - (text[end] == ">")
            end += 1
            if depth == 0:
                break
        text = f"{text[:start]}uint2{text[end:]}"
    return text


def uses_handles(ast):
    """Whether a type of the module is a handle or a call requires a typed handle."""
    return any(
        _WRITTEN.search(text) or split_generic(text)[0] in TYPED_HANDLE_CALLS
        for text in texts([vars(ast)], set())
    )


class DescriptorHandles:
    """The part of the object import that knows handles; ``type_of`` and ``expression`` come from the others."""

    has_handles = False

    def store_handles(self, ast):
        if not self.has_handles:
            return
        kept = [
            (node, node.name)
            for node in nodes_below(ast)
            if isinstance(node, FunctionCallNode)
            and getattr(node, "keep_handle_type", False)
        ]
        map_texts(ast, _stored, set())
        for node, name in kept:
            node.name = name

    def _preserved_handle(self, element, operand):
        """Wrap the two-word storage of ``operand`` back into ``DescriptorHandle<element>``."""
        if (
            isinstance(operand, FunctionCallNode)
            and handle_element(operand.name) is not None
            and len(operand.args) == 1
        ):
            words = self.expression(operand.args[0])
        else:
            words = self.expression(operand)
        made = FunctionCallNode(f"{HANDLE}<{self.lower_type(element)}>", [words])
        made.keep_handle_type = True
        return self.made(made)

    def typed_handle_call(self, node):
        """Preserve the typed ``DescriptorHandle<T>`` operand on calls that specialize ``T`` from it."""
        base, explicit = split_generic(str(node.name))
        if base not in TYPED_HANDLE_CALLS or base in self.functions:
            return None
        if base == "getDescriptorFromDynamicResourceHeap":
            if len(node.args) != 2:
                raise SlangImportRefused(
                    [f"Slang {base}: requires 2 arguments, got {len(node.args)}"]
                )
        elif not (1 <= len(node.args) <= 2):
            raise SlangImportRefused(
                [f"Slang {base}: requires 1 or 2 arguments, got {len(node.args)}"]
            )
        arg0 = self.dereferenced(node.args[0])
        arg_type = self.type_of(arg0)
        element = handle_element(arg_type)
        if (
            element is None
            and explicit
            and len(explicit) == 1
            and isinstance(arg0, ArrayAccessNode)
            and getattr(arg0.array, "name", None) in _HEAPS
        ):
            element = self.resolved(explicit[0])
            arg0 = FunctionCallNode("uint2", [arg0.index, "0"])
        if element is None:
            raise SlangImportRefused(
                [
                    f"Slang {base}: requires a typed DescriptorHandle<T> argument, "
                    f"got '{arg_type or 'untyped value'}'"
                ]
            )
        if _COMBINED.match(element) and self.target not in (
            None,
            "cgl",
            "slang",
            "vulkan",
            "spirv",
        ):
            raise ObjectProblem(
                f"a handle of a texture combined with its sampler, '{element}'"
            )
        if (
            isinstance(arg0, FunctionCallNode)
            and arg0.name == "nonuniform"
            and len(arg0.args) == 1
        ):
            inner = self.dereferenced(arg0.args[0])
            first_arg = FunctionCallNode(
                "nonuniform", [self._preserved_handle(element, inner)]
            )
        else:
            first_arg = self._preserved_handle(element, arg0)
        node.name = self.lower_generic_call(str(node.name))
        node.args = [first_arg, *(self.expression(item) for item in node.args[1:])]
        return node

    def opened(self, node):
        """The resource behind ``node`` when it is a handle, else ``node`` itself."""
        element = handle_element(self.type_of(node))
        if element is None:
            return node
        if _COMBINED.match(element) and self.target not in ("vulkan", "spirv"):
            raise ObjectProblem(
                f"a handle of a texture combined with its sampler, '{element}'"
            )
        marked = isinstance(node, FunctionCallNode) and node.name == "nonuniform"
        index = MemberAccessNode(node.args[0] if marked else node, "x")
        index.is_handle_index = True
        if marked:
            index = FunctionCallNode("NonUniformResourceIndex", [index])
        heap = "Sampler" if element.startswith("SamplerState") else "Resource"
        heap = "Sampler" if element == "SamplerComparisonState" else heap
        access = ArrayAccessNode(reference(f"{heap}DescriptorHeap"), index)
        return VectorConstructorNode(element, [access])

    def open_operands(self, node):
        """Open the handles that ``node`` reaches through: a receiver, an indexed value, what ``*`` reads."""
        if isinstance(node, UnaryOpNode) and node.op == "*":
            opened = self.opened(node.operand)
            return node if opened is node.operand else opened
        if getattr(node, "is_handle_index", False):
            return node
        if isinstance(node, (MemberAccessNode, MethodCallNode)):
            node.object = self.opened(self.dereferenced(node.object))
        elif isinstance(node, ArrayAccessNode):
            node.array = self.opened(self.dereferenced(node.array))
        if (
            isinstance(node, MethodCallNode)
            and self.struct_of(self.type_of(node.object)) is None
        ):
            node.args = [
                (
                    self.opened(self.dereferenced(item))
                    if isinstance(item, ASTNode)
                    else item
                )
                for item in node.args
            ]
        return node

    def dereferenced(self, node):
        """``h`` for ``*h``, whose handle :meth:`opened` then opens."""
        if isinstance(node, UnaryOpNode) and node.op == "*":
            if handle_element(self.type_of(node.operand)) is not None:
                return node.operand
        return node

    def converted_handle(self, node, expected):
        """``node`` where Slang expects the type ``expected``: a handle for its resource, or an index for a handle."""
        if not self.has_handles or expected is None or not isinstance(node, ASTNode):
            return node
        if handle_element(expected) is None:
            element = handle_element(self.type_of(node))
            return self.opened(node) if element is not None else node
        if isinstance(node, ArrayAccessNode) and (
            getattr(node.array, "name", None) in _HEAPS
        ):
            return FunctionCallNode("uint2", [node.index, "0"])
        return node
