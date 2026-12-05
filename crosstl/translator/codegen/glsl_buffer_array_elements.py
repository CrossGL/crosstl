"""One buffer of a declared structured-buffer array, passed where GLSL needs a storage pointer.

GLSL declares an array of structured buffers as an array of blocks (``buffer B { T data[]; } bufs[N];``), so buffer
``k`` is ``bufs[k].data``. GLSL has no parameter of buffer type, and an unsized array parameter is not GLSL either
(``'' : array size required``). A helper that takes a ``StructuredBuffer`` therefore becomes a copy that reads the
buffer it is given directly, the form a single buffer already gets. That copy can name ``bufs[k].data`` only when
``k`` is a constant: a run-time index belongs to the caller, so that argument is refused.
"""

from ..ast import ArrayAccessNode, IdentifierNode, VariableNode
from .array_utils import evaluate_literal_int_expression, split_array_type_suffix


def _buffer_array_element(generator, expression, aliases):
    """``(name, member, index)`` for ``bufs[index]`` naming one buffer of a declared buffer array, else ``None``."""
    if not isinstance(expression, ArrayAccessNode):
        return None
    base = getattr(expression, "array", None)
    if not isinstance(base, (IdentifierNode, VariableNode)):
        return None
    name = generator.expression_name(base)
    if not name or name in aliases or name in generator.local_variable_types:
        return None
    member = generator.structured_buffer_instance_members.get(name)
    if member is None:
        return None
    return name, member, getattr(expression, "index", None)


def structured_buffer_array_element_binding(generator, expression, aliases):
    """The storage-pointer binding of ``bufs[k]`` for a constant ``k``, the form of a single buffer, else ``None``."""
    element = _buffer_array_element(generator, expression, aliases)
    if element is None:
        return None
    name, member, index = element
    selected = evaluate_literal_int_expression(
        index, generator.glsl_active_literal_int_constants()
    )
    if not isinstance(selected, int) or isinstance(selected, bool) or selected < 0:
        return None
    array_type, array_suffix = split_array_type_suffix(
        generator.global_variable_types.get(name) or ""
    )
    if not array_suffix or generator.structured_buffer_type_name(array_type) not in {
        "StructuredBuffer",
        "RWStructuredBuffer",
    }:
        return None
    source_element_type = generator.structured_buffer_source_element_type(array_type)
    if source_element_type is None:
        return None
    access = generator.structured_buffer_variable_accesses.get(name)
    if access is None:
        access = (
            "read"
            if generator.structured_buffer_type_name(array_type) == "StructuredBuffer"
            else "read_write"
        )
    root = f"{generator.glsl_global_identifier_name(name)}[{selected}].{member}"
    return {
        "kind": "storage-pointer",
        "domain": "storage-buffer",
        "root": root,
        "expression": root,
        "offset": 0,
        "element_type": generator.map_type(
            generator.structured_buffer_element_type(array_type)
        ),
        "source_element_type": source_element_type,
        "type": array_type,
        "access": access,
        "specializable": True,
        "dynamic_parameters": [],
        "resource_root": True,
    }


def refuse_dynamic_buffer_array_argument(generator, func_name, param_name, arg):
    """Refuse ``bufs[i]`` with a run-time ``i`` as a ``StructuredBuffer`` argument, which GLSL cannot pass."""
    element = _buffer_array_element(generator, arg, {})
    if element is None:
        return
    generator.refuse_lowering(
        f"one buffer of the structured-buffer array '{element[0]}' selected by a "
        f"run-time index, passed to '{func_name}.{param_name}': GLSL has no "
        "buffer-typed or unsized-array parameter, and a copy of the helper can "
        "read the buffer directly only for a constant index"
    )
