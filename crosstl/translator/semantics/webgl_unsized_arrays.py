"""Lengths of unsized texture arrays for WebGL 2.

A Vulkan or Direct3D program indexes ``uniform sampler2D textures[]`` with any value, and the host decides how many
textures it binds. GLSL ES 3.00 needs a length, and a constant index for each element (:mod:`.webgl_sampler_arrays`
writes the selection), so the length has to be a number. :func:`size_webgl_texture_arrays` takes the one that the range
of every index proves (``textures[i & 3]`` has 4). An array with an index of any value gets the texture units that a
WebGL 2 implementation has at least, 16 for each stage (OpenGL ES 3.0 table 6.31, ``MAX_TEXTURE_IMAGE_UNITS``), less
one for each other texture of the program. An element beyond them, which the host could not bind either, reads zero or
the first texture.

An array that a function takes whole, and a second array without a bound, stay unsized and are refused by the generator.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import iter_functions
from .stage_varyings import literal_int, stages
from .webgl_sampler_arrays import array_size, is_resource_type

__all__ = ["TEXTURE_UNITS", "size_webgl_texture_arrays", "texture_array_sizes"]

TEXTURE_UNITS = 16


def _texture_variables(program):
    variables = list(getattr(program, "global_variables", None) or [])
    for stage in stages(program):
        variables += getattr(stage, "local_variables", None) or []
    found = []
    for variable in variables:
        kind = getattr(variable, "var_type", None)
        element = kind.element_type if isinstance(kind, A.ArrayType) else kind
        if is_resource_type(element) and _is_sampled(element):
            found.append((variable, kind))
    return found


def _is_sampled(kind):
    return str(kind.name).lower() not in ("sampler", "samplerstate", "sampler_state")


def _only_indexed(program, names):
    """The arrays among ``names`` that every use indexes."""
    indexed, uses = set(), []
    for node in program.walk():
        if isinstance(node, A.ArrayAccessNode):
            indexed.add(id(node.array_expr))
        elif isinstance(node, A.IdentifierNode) and node.name in names:
            uses.append(node)
    return names - {node.name for node in uses if id(node) not in indexed}


def _constants(program):
    values = {}
    for constant in [
        *(getattr(program, "constants", None) or []),
        *(getattr(program, "global_variables", None) or []),
    ]:
        qualifiers = {
            str(q).lower() for q in getattr(constant, "qualifiers", None) or []
        }
        if isinstance(constant, A.VariableNode) and "const" not in qualifiers:
            continue
        value = getattr(constant, "value", None) or getattr(
            constant, "initial_value", None
        )
        if (number := literal_int(value)) is not None:
            values[constant.name] = number
    return values


def texture_array_sizes(program, target, chosen=None):
    """``(unsized, sizes, unbounded)`` of the texture arrays without a length, or of those in ``chosen``.

    ``unsized`` maps each to its type, ``sizes`` those whose every index has a range to the length it proves, and
    ``unbounded`` names the others.
    """
    unsized = {
        variable.name: kind
        for variable, kind in _texture_variables(program)
        if isinstance(kind, A.ArrayType)
        and kind.size is None
        and (chosen is None or variable.name in chosen)
    }
    names = _only_indexed(program, set(unsized)) if unsized else set()
    if not names:
        return unsized, {}, set()
    # Imported here: the code generators import the passes.
    from ..codegen.resource_array_bounds import DynamicIndexSizes

    constants = _constants(program)
    sizes = DynamicIndexSizes(
        global_arrays=names,
        function_arrays={},
        functions=list(iter_functions(program)),
        constants=lambda _function: dict(constants),
        target=target,
        unbounded=names,
    )
    return unsized, sizes(), set(sizes.unbounded)


def size_webgl_texture_arrays(program, target) -> None:
    """Give the texture arrays of ``program`` that have no length one, for WebGL."""
    if str(target or "").lower() != "webgl" or not isinstance(program, A.ShaderNode):
        return
    unsized, sizes, unbounded = texture_array_sizes(program, target)
    if len(unbounded) == 1:
        (name,) = unbounded
        counts = [
            (
                array_size(kind) or sizes.get(variable.name)
                if isinstance(kind, A.ArrayType)
                else 1
            )
            for variable, kind in _texture_variables(program)
            if variable.name != name
        ]
        if None not in counts and sum(counts) < TEXTURE_UNITS:
            sizes = {**sizes, name: TEXTURE_UNITS - sum(counts)}
    for name in unsized.keys() & sizes.keys():
        unsized[name].size = sizes[name]
