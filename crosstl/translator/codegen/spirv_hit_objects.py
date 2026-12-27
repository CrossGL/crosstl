"""SPIR-V output of hit objects, ``OpTypeHitObjectEXT`` (``SPV_EXT_shader_invocation_reorder``).

:mod:`..semantics.glsl_hit_objects` has written the hit objects as GLSL's functions, each of which is one instruction that
takes a pointer to the object. A hit object is a variable, never a value, so a function with a hit object parameter is
written out where it is called, as one with a ray query is.
"""

from __future__ import annotations

from ..semantics.glsl_hit_objects import GLSL_HIT_OBJECT, HIT_OBJECT_QUERY_TYPES
from .spirv_ray_locations import ray_location_variable
from .spirv_values import SpirvId, SpirvType

__all__ = [
    "is_hit_object_type_name",
    "register_hit_object_type",
    "spirv_hit_object_call",
]

# Kind of an operand -> how SpirvRayTracingMixin evaluates it.
_READERS = {
    "uint": "ray_tracing_uint_operand",
    "float": "ray_tracing_float_operand",
    "vec3": "ray_tracing_vec3_operand",
}
_RAY = ("vec3", "float", "vec3", "float")
# GLSL function -> (instruction, kinds of its operands after the object).
_ACTIONS = {
    "hitObjectRecordEmptyEXT": ("OpHitObjectRecordEmptyEXT", ()),
    "hitObjectRecordMissEXT": ("OpHitObjectRecordMissEXT", ("uint", "uint", *_RAY)),
    "hitObjectTraceRayEXT": (
        "OpHitObjectTraceRayEXT",
        ("scene", *("uint",) * 5, *_RAY, "payload"),
    ),
    "hitObjectExecuteShaderEXT": ("OpHitObjectExecuteShaderEXT", ("payload",)),
    "hitObjectGetAttributesEXT": ("OpHitObjectGetAttributesEXT", ("attributes",)),
    "hitObjectSetShaderBindingTableRecordIndexEXT": (
        "OpHitObjectSetShaderBindingTableRecordIndexEXT",
        ("uint",),
    ),
    "reorderThreadEXT": ("OpReorderThreadWithHitObjectEXT", ("uint", "uint")),
}
_STORAGE = {
    "payload": "RayPayloadKHR",
    "attributes": "HitObjectAttributeEXT",
}


def is_hit_object_type_name(type_name) -> bool:
    return str(type_name).strip() == GLSL_HIT_OBJECT


def _require(codegen):
    codegen.require_capability("ShaderInvocationReorderEXT")
    codegen.require_extension("SPV_EXT_shader_invocation_reorder")


def register_hit_object_type(codegen):
    """The module's one ``OpTypeHitObjectEXT``."""
    if codegen.hit_object_type is None:
        _require(codegen)
        identifier = codegen.get_id()
        codegen.emit(f"%{identifier} = OpTypeHitObjectEXT")
        codegen.hit_object_type = SpirvId(
            identifier, SpirvType(GLSL_HIT_OBJECT), GLSL_HIT_OBJECT
        )
    return codegen.hit_object_type


def _object_pointer(codegen, expression, name):
    pointer = codegen.variable_pointer_from_expression(expression)
    pointee = pointer and codegen.pointer_pointee_type(pointer)
    if not pointee or not is_hit_object_type_name(pointee.type.base_type):
        codegen.refuse_lowering(
            f"SPIR-V {name} takes a hit object variable as its first operand"
        )
        return None
    if pointer.type.storage_class != "Function":
        codegen.mark_function_interface_variable(pointer)
    return pointer


def _operand(codegen, expression, kind, name):
    """``(operand, variable to copy it back to)``."""
    if kind == "scene":
        read = codegen.ray_tracing_acceleration_structure_value_from_expression
        return read(expression, name), None
    storage = _STORAGE.get(kind)
    if storage is None:
        return getattr(codegen, _READERS[kind])(expression, name, "operand"), None
    variable = ray_location_variable(expression, codegen.ray_storage_locations, storage)
    return codegen.ray_tracing_storage_pointer(
        variable or expression, storage, name, kind
    )


def spirv_hit_object_call(codegen, name, arguments):
    """``(handled, value)``: the instruction of the hit object function ``name``."""
    if name not in _ACTIONS and name not in HIT_OBJECT_QUERY_TYPES:
        return False, None
    _require(codegen)
    result = HIT_OBJECT_QUERY_TYPES.get(name)
    if result is not None and len(arguments) == 1:
        pointer = _object_pointer(codegen, arguments[0], name)
        if pointer is None:
            return True, None
        kind = codegen.map_crossgl_type(result)
        identifier = codegen.get_id()
        codegen.emit(
            f"%{identifier} = Op{name[0].upper()}{name[1:]} %{kind.id} %{pointer.id}"
        )
        codegen.value_types[identifier] = kind
        return True, SpirvId(identifier, kind.type)
    instruction, kinds = _ACTIONS.get(name, (None, ()))
    # The hint of a reordering is optional.
    optional = name == "reorderThreadEXT" and len(arguments) == 1
    if instruction is None or (len(arguments) != len(kinds) + 1 and not optional):
        codegen.refuse_lowering(
            f"SPIR-V {name} has no form of {len(arguments)} operands"
        )
        return True, None
    pointer = _object_pointer(codegen, arguments[0], name)
    operands = [
        _operand(codegen, argument, kind, name)
        for argument, kind in zip(arguments[1:], kinds)
    ]
    if pointer is None or any(value is None for value, _ in operands):
        return True, None
    codegen.emit(
        " ".join([instruction, f"%{pointer.id}", *(f"%{v.id}" for v, _ in operands)])
    )
    for value, destination in operands:
        codegen.copy_ray_tracing_storage_back(value, destination)
    return True, None
