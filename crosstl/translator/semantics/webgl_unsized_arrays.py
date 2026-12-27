"""Lengths of unsized texture arrays for WebGL 2, and of unsized arrays of uniform blocks for GLSL ES.

A Vulkan or Direct3D program indexes ``uniform sampler2D textures[]`` with any value, and the host decides how many
textures it binds. GLSL ES 3.00 needs a length, and a constant index for each element (:mod:`.webgl_sampler_arrays`
writes the selection), so the length has to be a number. :func:`size_webgl_texture_arrays` takes the one that the range
of every index proves (``textures[i & 3]`` has 4). An array with an index of any value gets the texture units that a
WebGL 2 implementation has at least, 16 for each stage (OpenGL ES 3.0 table 6.31, ``MAX_TEXTURE_IMAGE_UNITS``), less
one for each other texture of the program. An element beyond them, which the host could not bind either, reads zero or
the first texture.

An array of uniform blocks (``uniform Weights { ... } weights[]``) gets its length in the same two ways, the second one
from the 12 uniform blocks that each stage of GLSL ES 3.00 to 3.20 has at least (``MAX_FRAGMENT_UNIFORM_BLOCKS``). The
host binds a buffer to every element, since a draw needs one for each active block. A run-time index past the end
selects element 0.

An array that a function takes whole, and a second array without a bound, stay unsized and are refused by the generator.
"""

from __future__ import annotations

from .. import ast as A
from .constant_buffers import constant_buffer_element
from .hub_types import iter_functions
from .stage_varyings import literal_int, stages
from .webgl_sampler_arrays import array_size, is_resource_type

__all__ = [
    "TEXTURE_UNITS",
    "UNIFORM_BLOCKS",
    "size_uniform_block_arrays",
    "size_webgl_texture_arrays",
    "texture_array_sizes",
]

TEXTURE_UNITS = 16
UNIFORM_BLOCKS = 12


def _variables(program):
    yield from getattr(program, "global_variables", None) or []
    for stage in stages(program):
        yield from getattr(stage, "local_variables", None) or []


def _texture_variables(program):
    found = []
    for variable in _variables(program):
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
    return unsized, *_proved_sizes(program, target, set(unsized))


def _proved_sizes(program, target, unsized):
    """The lengths that the indices of the arrays ``unsized`` prove, and the names of those with an index of any value."""
    names = _only_indexed(program, unsized) if unsized else set()
    if not names:
        return {}, set()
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
    return sizes(), set(sizes.unbounded)


def _give_lengths(program, sizes):
    """Give the arrays in ``sizes`` their lengths, and the set that a Vulkan source leaves out.

    A resource array without a length is Vulkan GLSL, where the whole array has one binding and the next resource has
    the next one. In OpenGL each element has a binding point, so a descriptor set tells the generator to move the
    array when its elements meet another resource.
    """
    for variable in _variables(program):
        if variable.name not in sizes:
            continue
        variable.var_type.size = sizes[variable.name]
        names = {
            str(a.name).lower() for a in getattr(variable, "attributes", None) or []
        }
        if "binding" in names and not names & {"set", "space", "register"}:
            zero = A.LiteralNode(0, A.PrimitiveType("int"))
            variable.attributes.append(A.AttributeNode("set", [zero]))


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
    _give_lengths(program, {name: sizes[name] for name in unsized.keys() & sizes})


def size_uniform_block_arrays(program) -> None:
    """Give the arrays of uniform blocks of ``program`` that have no length one, for GLSL ES."""
    if not isinstance(program, A.ShaderNode):
        return
    arrays, blocks = {}, len(getattr(program, "cbuffers", None) or [])
    blocks += sum(
        len(getattr(stage, "local_cbuffers", None) or []) for stage in stages(program)
    )
    for variable in _variables(program):
        kind = getattr(variable, "var_type", None)
        if isinstance(kind, A.ArrayType) and constant_buffer_element(kind.element_type):
            arrays[variable.name] = kind
        elif constant_buffer_element(kind) is not None:
            blocks += 1
    unsized = {name for name, kind in arrays.items() if kind.size is None}
    if not unsized:
        return
    sizes, unbounded = _proved_sizes(program, "webgl", unsized)
    if len(unbounded) == 1:
        (name,) = unbounded
        counts = [
            array_size(kind) or sizes.get(other)
            for other, kind in arrays.items()
            if other != name
        ]
        if None not in counts and blocks + sum(counts) < UNIFORM_BLOCKS:
            sizes = {**sizes, name: UNIFORM_BLOCKS - blocks - sum(counts)}
    _give_lengths(program, {name: sizes[name] for name in unsized & sizes.keys()})
