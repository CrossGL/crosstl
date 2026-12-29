"""HLSL: group-shared memory that a function takes by reference.

An ``inout`` parameter of HLSL is a copy that the call writes back whole. A Metal helper with a parameter
``threadgroup float mem[8]`` or ``threadgroup S& s`` sees what the other threads write and leaves alone what it does
not write, and neither holds for a copy: each thread writes the array back over the values of the others.
DXC's SPIR-V hides this, since it passes the memory itself. Its DXIL makes the copies.

:mod:`..semantics.memory_pointers` writes such a parameter as the memory it names, so none reaches the generator in the
programs it can lower. :func:`refuse_copied_references` refuses the others.
"""

from __future__ import annotations

from .directx_values import DirectXWorkgroupPointerError
from .hlsl_groupshared_atomics import is_hlsl_groupshared_atomic_target

__all__ = ["refuse_copied_references"]

_SHARED = frozenset({"groupshared", "shared", "threadgroup", "workgroup"})


def refuse_copied_references(codegen, function_name, arguments, parameters) -> None:
    """Refuse a call that would copy a group-shared variable into a parameter that names shared memory."""
    for argument, parameter in zip(arguments, parameters):
        qualifiers = {
            str(getattr(qualifier, "name", qualifier)).lower()
            for qualifier in parameter.qualifiers or []
        }
        if (
            "inout" in qualifiers
            and qualifiers & _SHARED
            and is_hlsl_groupshared_atomic_target(codegen, argument)
        ):
            raise DirectXWorkgroupPointerError(
                f"DirectX cannot pass group-shared memory by reference to '{function_name}.{parameter.name}': HLSL "
                "copies the argument and writes it back over what other threads wrote",
                function_name=function_name,
                parameter_name=parameter.name,
                reason="shared-reference-copied",
                source_location=getattr(argument, "source_location", None),
            )
