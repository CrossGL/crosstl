"""Buffer blocks in WGSL whose last member is an array that a specialization constant sizes.

GLSL and SPIR-V size the arrays of a block with specialization constants. The offsets of the block's members follow
from the constants' default values and stay as they are when the host specializes them (GL_KHR_vulkan_glsl, "Specialization
Constants"). WGSL takes an ``override`` as an element count for ``var<workgroup>`` only (WGSL, Array Types).

The last member of a storage buffer needs no count in WGSL: an array without one reaches as far as the host's binding.
:func:`open_specialization_sized_tails` drops the count there, after ``length()`` has been replaced by it
(:mod:`.array_length`). An array in front of other members, or in a uniform block, stays refused.
"""

from __future__ import annotations

import copy

from .. import ast as A
from ..codegen.global_specialization_constants import (
    specialization_constant_declarations,
)
from ..codegen.specialization_constants import (
    declares_specialization_id,
    identifier_names,
    specialization_dependent_constants,
)
from .hub_types import resource_declarations
from .scoped_walk import parameter_type

__all__ = ["open_specialization_sized_tails"]

_BLOCK = "glsl_buffer_block"


def open_specialization_sized_tails(program, target) -> None:
    """Drop the element count of the arrays that end storage blocks of ``program``, for WGSL."""
    if target != "wgsl" or not isinstance(program, A.ShaderNode):
        return
    dependent = specialization_dependent_constants(
        specialization_constant_declarations(program), declares_specialization_id
    )
    if not dependent:
        return
    blocks, others = set(), set()
    for declaration in resource_declarations(program):
        name = getattr(parameter_type(declaration), "name", None)
        attributes = getattr(declaration, "attributes", None) or []
        is_block = any(str(entry.name).lower() == _BLOCK for entry in attributes)
        (blocks if is_block else others).add(name)
    for struct in program.structs:
        if struct.name not in blocks - others or not struct.members:
            continue
        last = struct.members[-1]
        tail = getattr(last, "member_type", None)
        if isinstance(tail, A.ArrayType) and identifier_names(tail.size) & dependent:
            last.member_type = copy.copy(tail)
            last.member_type.size = None
