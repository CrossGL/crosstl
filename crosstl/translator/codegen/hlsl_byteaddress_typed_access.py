"""Byte-address access to GLSL buffer members whose components are 16 or 64 bits wide.

A std140, std430 or scalar block lowered to a ``ByteAddressBuffer`` reads a 32-bit member with ``Load``/``Load2``/...,
which return ``uint`` words. Those methods cannot read an ``int16_t``, ``float16_t`` or ``int64_t`` member: a
``Load`` at the member's offset returns 32 bits whatever the member's width, and ``Load2`` of a ``u64vec2``
returns its first component split into two words, as it does for a ``double``. The templated forms ``Load<T>`` and ``Store<T>`` (HLSL 2018,
Shader Model 6.0; 16-bit ``T`` needs Shader Model 6.2 and ``-enable-16bit-types``) move exactly ``sizeof(T)``
bytes, so each member is read and written at its own width.

A ``float16_t`` member moves as ``uint16_t`` bits and is reinterpreted with ``asfloat16``/``asuint16``: the D3D11.3
functional specification lets every operation except a raw move change the bit pattern of a NaN (section 3.1.3.2),
which is how ``hlsl_half_storage`` keeps binary16 structured-buffer elements too.

HLSL has no 8-bit load or store, so its 8-bit members go through the functions of ``hlsl_byte_members``. Slang's ``ByteAddressBuffer`` has the same
templated methods, so the Slang generator uses these helpers too. slangc loads and stores 8-bit types with them.
"""

from __future__ import annotations

import re

from .glsl_buffer_layout import glsl_buffer_member_leaves
from .hlsl_byte_members import BYTE_COMPONENTS

__all__ = [
    "hlsl_byteaddress_component_refusal",
    "hlsl_byteaddress_is_typed_access",
    "hlsl_byteaddress_typed_load",
    "hlsl_byteaddress_typed_store",
    "hlsl_byteaddress_wide_column",
    "hlsl_byteaddress_word_value",
    "is_stored_value_path",
]

# CrossGL component type -> the HLSL scalar its bytes move as.
_STORAGE_SCALARS = {
    "int8_t": "int8_t",
    "uint8_t": "uint8_t",
    "int16_t": "int16_t",
    "uint16_t": "uint16_t",
    "float16_t": "uint16_t",
    "int64_t": "int64_t",
    "uint64_t": "uint64_t",
    "double": "double",
}
_VALUE_PATH = re.compile(r"[A-Za-z_]\w*(?:\.\w+|\[\d+\])*")
_SIXTEEN_BIT = frozenset({"int16_t", "uint16_t", "float16_t"})


def hlsl_byteaddress_is_typed_access(access):
    """Whether ``access`` is a scalar or vector whose components move with ``Load<T>``/``Store<T>``."""
    return (
        not access.get("matrix_columns")
        and access.get("component_size", 4) != 4
        and access.get("component_type") in _STORAGE_SCALARS
    )


def hlsl_byteaddress_component_refusal(codegen, member_info):
    """Why the HLSL generator cannot read or write the components of ``member_info``, or ``None``."""
    for leaf in glsl_buffer_member_leaves(member_info):
        size = leaf.get("component_size", 4)
        component_type = leaf.get("component_type")
        if size == 4:
            continue
        if component_type not in _STORAGE_SCALARS:
            return (
                f"{size * 8}-bit {component_type} components have no ByteAddressBuffer "
                "load or store"
            )
        if component_type in BYTE_COMPONENTS and hasattr(codegen, "hlsl_byte_members"):
            continue
        if getattr(codegen, "target_profile", None) == "dx11":
            return (
                f"{size * 8}-bit {component_type} components need templated "
                "ByteAddressBuffer Load<T> and Store<T>, which Shader Model 5 lacks; "
                "use the directx-12 profile"
            )
        if component_type == "float16_t" and getattr(
            codegen, "widen_native_float16", False
        ):
            return (
                "float16_t components keep their binary16 bits through uint16_t, which "
                "widen_native_float16 does not compute in"
            )
    return None


_INTEGERS = frozenset({"int", "uint", "int16_t", "uint16_t", "bool"})
# The value types whose bits are those of the member's component, for an assignment and for a compound assignment,
# which computes in the common type of the member and the value.
_KEPT_BITS = {
    ("float", False): frozenset({"float"}),
    ("float", True): _INTEGERS | {"float", "half", "float16_t", "int64_t", "uint64_t"},
    ("int", False): frozenset({"int", "uint"}),
    ("int", True): _INTEGERS,
}


def _typed_name(scalar, components):
    return scalar if components == 1 else f"{scalar}{components}"


def _require_native_16_bit(codegen, access):
    # DXC compiles 16-bit types only with -enable-16bit-types; slangc needs no flag.
    if access["component_type"] in _SIXTEEN_BIT and hasattr(
        codegen, "requires_hlsl_native_16_bit_types"
    ):
        codegen.requires_hlsl_native_16_bit_types = True


def _slang_three_component_access(codegen, access):
    """The Slang emitter's three-component accessor for a ``T3`` access, or ``None`` (slang_byte_address_words)."""
    if access["components"] != 3:
        return None
    return getattr(codegen, "slang_three_component_access", None)


def hlsl_byteaddress_typed_load(codegen, buffer_name, offset, access):
    """``buffer.Load<T>(offset)`` of a 16- or 64-bit scalar or vector member."""
    byte_members = getattr(codegen, "hlsl_byte_members", None)
    if byte_members is not None and access["component_type"] in BYTE_COMPONENTS:
        return byte_members.load(buffer_name, offset, access)
    _require_native_16_bit(codegen, access)
    scalar = _STORAGE_SCALARS[access["component_type"]]
    storage = _typed_name(scalar, access["components"])
    three_components = _slang_three_component_access(codegen, access)
    if three_components is not None:
        load = three_components.load(buffer_name, offset, storage=scalar)
    else:
        load = f"{buffer_name}.Load<{storage}>({offset})"
    if access["component_type"] == "float16_t":
        return f"asfloat16({load})"
    return load


def hlsl_byteaddress_typed_store(codegen, buffer_name, offset, value, access):
    """``buffer.Store<T>(offset, value)`` of a 16- or 64-bit scalar or vector member."""
    byte_members = getattr(codegen, "hlsl_byte_members", None)
    if byte_members is not None and access["component_type"] in BYTE_COMPONENTS:
        return byte_members.store(buffer_name, offset, value, access)
    _require_native_16_bit(codegen, access)
    components = access["components"]
    component_type = access["component_type"]
    storage = _typed_name(_STORAGE_SCALARS[component_type], components)
    value_type = _typed_name(component_type, components)
    stored = f"{value_type}({value})"
    if component_type == "float16_t":
        stored = f"asuint16({stored})"
    three_components = _slang_three_component_access(codegen, access)
    if three_components is not None:
        return three_components.store(
            buffer_name, offset, stored, storage=_STORAGE_SCALARS[component_type]
        )
    return f"{buffer_name}.Store<{storage}>({offset}, {stored})"


def hlsl_byteaddress_wide_column(access):
    """The access of one column of the ``double`` matrix ``access``, or ``None`` for a matrix of 32-bit components."""
    if access["component_type"] not in _STORAGE_SCALARS:
        return None
    return {
        "component_type": access["component_type"],
        "components": access["matrix_rows"],
    }


def is_stored_value_path(value):
    """Whether ``value`` names a variable, a member of it or a constant element, which is read again at no cost.

    A matrix is stored a column at a time. Any other value is stored through a temporary: ``m[0] = transpose(m[0])``
    evaluated once for each column would read the columns it has already written.
    """
    return _VALUE_PATH.fullmatch(str(value)) is not None


def hlsl_byteaddress_word_value(codegen, value, rendered, access, op="="):
    """``rendered``, which stores ``value`` with ``op``, converted to the 32-bit type whose bits ``access`` stores.

    HLSL and Slang convert ``f = i`` of an ``int`` to a ``float``, but ``asuint(i)``, which a raw buffer stores, keeps
    the bits of the integer. ``asuint(float(i))`` holds the number. A value whose type is unknown is converted too.
    """
    component = access["component_type"]
    kept = _KEPT_BITS.get((component, op != "="))
    if kept is None or access.get("matrix_columns"):
        return rendered
    declared = codegen.expression_result_type(value)
    if declared and re.sub("[1-4]$", "", str(codegen.map_type(declared))) in kept:
        return rendered
    return f"{_typed_name(component, access['components'])}({rendered})"
