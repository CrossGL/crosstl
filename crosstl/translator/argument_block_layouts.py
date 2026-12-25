"""The byte layout of the plain values that a CUDA or HIP kernel takes, which its host passes as one C structure.

``cuLaunchKernel`` and ``hipModuleLaunchKernel`` read the arguments of a kernel from memory in which each one lies at its C
offset: ``float3`` takes 12 bytes at an alignment of four, and a structure has no 16-byte alignment. The constant blocks
of the graphics targets have std140's offsets unless they are told otherwise, so an importer whose arguments std140
moves marks each plain value ``@buffer_layout(metal)``, and those that MSL would pad ``@packed`` as well.

:func:`hold_argument_marks` turns these attributes into an annotation once the program is parsed: they say nothing about
the value itself, and a target that passes it as it is has no use for them. :func:`take_argument_marks` gives them to the
constant block that a target makes of the values.
"""

from __future__ import annotations

from . import ast as A
from .host_workgroup_size import is_compute_function_entry

__all__ = ["has_argument_marks", "hold_argument_marks", "take_argument_marks"]

_LAYOUT = "buffer_layout"
_PACKED = "packed"
_ANNOTATION = "argument_marks"


def _name(attribute):
    return str(getattr(attribute, "name", "") or "").lower()


def _is_marked_value(parameter):
    """Whether ``parameter`` is a value, not a buffer, whose only attributes place it among the arguments."""
    attributes = getattr(parameter, "attributes", None)
    kind = getattr(parameter, "param_type", None)
    return (
        bool(attributes)
        and all(_name(attribute) in (_LAYOUT, _PACKED) for attribute in attributes)
        and not getattr(parameter, "resource_qualifiers", None)
        and not isinstance(kind, (A.PointerType, A.ReferenceType))
        and not (isinstance(kind, A.ArrayType) and kind.size is None)
        and not getattr(kind, "generic_args", None)
    )


def hold_argument_marks(program):
    """Annotate the plain values of the compute entries of ``program`` with their marks; returns ``program``."""
    for function in getattr(program, "functions", None) or []:
        if not is_compute_function_entry(function):
            continue
        for parameter in getattr(function, "parameters", None) or []:
            if _is_marked_value(parameter):
                parameter.add_annotation(_ANNOTATION, parameter.attributes)
                parameter.attributes = []
    return program


def has_argument_marks(parameter):
    """Whether the host places the value of ``parameter`` by C's rules where std140 would not."""
    return bool(parameter.get_annotation(_ANNOTATION))


def take_argument_marks(parameters, members):
    """Mark ``members`` packed as their ``parameters`` are; returns the attributes of the block that holds them."""
    layout = []
    for parameter, member in zip(parameters, members, strict=True):
        if not isinstance(parameter, A.ParameterNode):
            continue
        for attribute in parameter.get_annotation(_ANNOTATION) or []:
            if _name(attribute) == _PACKED:
                member.attributes = [*(member.attributes or []), attribute]
            else:
                layout = [A.AttributeNode(_LAYOUT, list(attribute.arguments or []))]
    return layout
