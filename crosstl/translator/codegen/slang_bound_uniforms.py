"""Declare a structure uniform that names its descriptor as a Slang ``ConstantBuffer``.

``uniform Params params @set(1) @binding(3);``, which the WGSL importer writes for ``var<uniform>``, is one uniform
block. Slang's ``uniform Params params;`` instead makes ``params`` a member of the module's global parameter block,
which has one binding of its own for all such variables: the declared set and binding were lost, and two uniforms
shared a block. ``ConstantBuffer<Params> params`` has a descriptor of its own and is read the same way.
"""

from __future__ import annotations

from ..ast import NamedType

__all__ = ["bind_uniform_structures", "constant_buffer_structure"]

_DESCRIPTOR_ATTRIBUTES = frozenset({"set", "binding", "group"})


def constant_buffer_structure(type_name):
    """``T`` of the type name ``ConstantBuffer<T>``, whose members its variable reads directly, else ``None``."""
    prefix = "ConstantBuffer<"
    if (
        isinstance(type_name, str)
        and type_name.startswith(prefix)
        and type_name.endswith(">")
    ):
        return type_name[len(prefix) : -1].strip()
    return None


def bind_uniform_structures(program):
    """Rewrite the bound structure uniforms of ``program`` in place."""
    structs = {struct.name for struct in getattr(program, "structs", None) or []}
    for node in getattr(program, "global_variables", None) or []:
        qualifiers = [
            str(value).lower() for value in getattr(node, "qualifiers", None) or []
        ]
        attributes = {
            str(getattr(attribute, "name", "")).lower()
            for attribute in getattr(node, "attributes", None) or []
        }
        declared = getattr(node, "var_type", None)
        if (
            "uniform" not in qualifiers
            or not attributes & _DESCRIPTOR_ATTRIBUTES
            or not isinstance(declared, NamedType)
            or declared.name not in structs
        ):
            continue
        node.var_type = NamedType("ConstantBuffer", [declared])
        node.qualifiers = [
            value for value in node.qualifiers if str(value).lower() != "uniform"
        ]
