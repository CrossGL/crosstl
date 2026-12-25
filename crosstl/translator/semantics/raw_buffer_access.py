"""HLSL's reads and writes of device memory at a 64-bit address, written as buffer references.

.. code-block:: hlsl

    Item item = vk::RawBufferLoad<Item>(address + 16, 4);
    vk::RawBufferStore<Item>(address, item);

Both take ``T`` (``uint`` when it is left out) and the alignment of the address, 4 unless given
(https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/SPIR-V.rst, "RawBufferLoad and RawBufferStore"). The
members of ``T`` lie as in a structured buffer. DXC gives a matrix that is ``T`` itself no layout, which leaves its
bytes undefined; here it lies as a matrix member does. Each ``T`` and alignment get a block of one member (see
:mod:`.device_pointers`), and the calls become ``cgl_raw_Item_4(address + 16).value``. So does
``vk::BufferPointer<Item, 4>(address).Get()``, the form in which the HLSL reader writes what a typed pointer points at.
"""

from __future__ import annotations

import re

from .. import ast as A
from .device_addresses import _Layouts
from .device_pointers import DevicePointerError, declare_block, reference_block
from .rewrite import call, child_slots, get_child, set_child

__all__ = ["spells_buffer_pointer", "write_raw_buffer_access_as_references"]

# DXC compiles the calls themselves, and CrossGL text keeps them for it.
_KEEPING = frozenset({"directx", "hlsl", "cgl", "crossgl", ""})
_CALL = re.compile(r"vk::RawBuffer(Load|Store)(?:<\s*(.+?)\s*>)?")
_POINTER = re.compile(r"vk::BufferPointer<\s*(.+?)\s*(?:,\s*(\d+)\s*)?>")
_MATRIX = re.compile(r"(half|float|double)([2-4])x([2-4])")


def _pointee(type_name):
    """The type node of ``T`` in ``vk::RawBufferLoad<T>``, which keeps HLSL's spelling."""
    matrix = _MATRIX.fullmatch(type_name)
    if matrix is not None:
        # HLSL names the rows first, CrossGL the columns.
        prefix = {"float": "mat", "double": "dmat", "half": "f16mat"}[matrix[1]]
        type_name = f"{prefix}{matrix[3]}x{matrix[2]}"
    return A.NamedType(type_name)


def spells_buffer_pointer(call):
    """Whether ``call`` is ``vk::BufferPointer<T>(address)`` or its ``Get()``, which change nothing."""
    function = getattr(call, "function", None)
    if getattr(function, "member", None) == "Get":
        function = getattr(function.object, "function", None)
    return _POINTER.fullmatch(str(getattr(function, "name", ""))) is not None


def write_raw_buffer_access_as_references(program, target) -> None:
    """Replace the raw buffer reads and writes of ``program`` by accesses through buffer references."""
    if str(target or "").lower() in _KEEPING or not isinstance(program, A.ShaderNode):
        return
    names = {struct.name for struct in program.structs}

    def natural(type_name):
        """The alignment of a pointer that states none: that of the largest component of ``type_name``."""
        layouts = _Layouts(program, {})
        return layouts.of(_pointee(type_name), "scalar").alignment

    def reference(type_name, address, alignment, node):
        value = getattr(alignment, "value", alignment)
        if not isinstance(value, int) or value < 1:
            raise DevicePointerError(
                "a raw buffer access whose alignment is not a literal",
                target=target,
                node=node,
            )
        held = _pointee(type_name)
        name = f"cgl_raw_{re.sub(r'[^0-9A-Za-z_]', '_', type_name)}_{value}"
        if name not in names:
            names.add(name)
            declare_block(program, reference_block(name, held, value))
        address = call("uint64_t", [address])
        return A.MemberAccessNode(call(name, [address]), "value")

    def rewrite(node):
        for field, key in list(child_slots(node)):
            child = get_child(node, field, key)
            rewrite(child)
            function = getattr(child, "function", None)
            if getattr(function, "member", None) == "Get":
                if spells_buffer_pointer(child):
                    pointer = function.object
                    match = _POINTER.fullmatch(pointer.function.name)
                    alignment = int(match[2]) if match[2] else natural(match[1])
                    made = reference(match[1], pointer.arguments[0], alignment, child)
                    set_child(node, field, key, made)
                continue
            name = getattr(function, "name", None)
            match = _CALL.fullmatch(str(name))
            if match is None or not isinstance(child, A.FunctionCallNode):
                continue
            verb, type_name = match[1], match[2] or "uint"
            address, *rest = child.arguments
            if verb == "Load":
                made = reference(type_name, address, rest[0] if rest else 4, child)
            else:
                alignment = rest[1] if len(rest) > 1 else 4
                place = reference(type_name, address, alignment, child)
                made = A.AssignmentNode(place, rest[0])
            set_child(node, field, key, made)

    rewrite(program)
