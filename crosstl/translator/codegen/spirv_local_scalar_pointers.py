"""Lower a SPIR-V pointer parameter that receives a whole function-local scalar to ``inout``.

Vulkan's logical addressing cannot index a ``Function`` pointer to a scalar (``OpPtrAccessChain`` needs
``VariablePointers``), so the SPIR-V emitter refuses a helper whose ``thread`` pointer parameter receives the
address of a function-local scalar, such as ``tsum(&mean, ...)`` from Metal or ``minmax(x, y, &lo, &hi)`` from
OpenCL C and CUDA. HLSL lowers such a parameter to ``inout`` instead, and the same lowering covers SPIR-V: the
callee is inlined, so at each call the argument gets its own ``Function`` variable of the pointee type, the
caller's value is copied in, the inlined body reads and writes the variable (an index into it selects the
variable itself, as an index into a scalar pointer can only address the scalar), and the final value is copied
back to the caller's variable when the call returns. That is the value-result semantics GLSL 4.60 section 6.1.1
and HLSL give ``inout`` parameters, so a later argument that writes the same variable still sees the value the
call started with, as a direct binding to the caller's variable would not.

The lowering is fail-closed: it applies only when the argument is the address of a whole local variable
(``&identifier``), the caller's pointer names ``Function`` storage, the declared pointee is a scalar primitive
that matches the caller's variable exactly, and the parameter is not ``const``. Anything else keeps the
caller's own refusal, including an address of an array element, a member, a global, or a pointer-typed value.
"""

from __future__ import annotations

from ..ast import IdentifierNode, UnaryOpNode
from .spirv_value_result_arguments import prepare_value_result_binding

#: Binding-dict key marking a value-result binding of a pointer parameter lowered to ``inout`` (see below).
#: The inliner records the names under this key so a dereference of such a parameter in the callee body
#: (``*a``) loads from the parameter's own ``Function`` variable instead of requiring storage-buffer provenance.
LOCAL_SCALAR_POINTER_BINDING = "local_scalar_pointer"


def prepare_local_scalar_pointer_binding(
    gen,
    func_name: str,
    param,
    param_name: str,
    arg,
    storage_buffer_type_name,
) -> dict | None:
    """An ``inout`` value-result binding for ``arg`` when it is the address of a whole local scalar.

    Returns None when the argument is not such an address-of, leaving the caller's own diagnostics in place.
    """
    if not (isinstance(arg, UnaryOpNode) and gen.is_address_of_unary(arg)):
        return None
    operand = getattr(arg, "operand", None)
    if not isinstance(operand, IdentifierNode):
        return None
    if "const" in gen.parameter_qualifier_names(param):
        return None
    pointee_raw = gen.pointer_pointee_type_name_from_string(storage_buffer_type_name)
    if pointee_raw is None:
        return None
    # Frontends spell the same scalar differently (`float` from Metal, `f32`
    # from OpenCL C); try the declared spelling first, then its normalized key.
    pointee_type = gen.primitive_types.get(pointee_raw)
    if pointee_type is None:
        pointee_name = gen.normalize_primitive_name(pointee_raw)
        pointee_type = gen.primitive_types.get(pointee_name)
    if pointee_type is None:
        return None
    pointer_arg = gen.assignable_pointer_from_expression(operand)
    if pointer_arg is None or pointer_arg.type.storage_class != "Function":
        return None
    source_value_type = gen.pointer_pointee_type(pointer_arg)
    if source_value_type is None or source_value_type.id != pointee_type.id:
        return None
    binding = prepare_value_result_binding(
        gen,
        param,
        param_name,
        pointer_arg,
        source_value_type,
        source_value_type,
        qualifier="inout",
    )
    if binding is None:
        return None
    binding[LOCAL_SCALAR_POINTER_BINDING] = True
    return binding
