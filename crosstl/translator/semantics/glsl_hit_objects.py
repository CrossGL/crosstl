"""Hit objects of HLSL Shader Model 6.9 in the form of GL_EXT_shader_invocation_reorder, for GLSL and SPIR-V.

HLSL returns a ``dx::HitObject`` from static functions and reads it by methods (:mod:`.hit_objects`). A GLSL
``hitObjectEXT`` is opaque, as ``OpTypeHitObjectEXT`` is: it has no value, only a variable that functions take first::

    dx::HitObject h = dx::HitObject::MakeNop();          hitObjectEXT h; hitObjectRecordEmptyEXT(h);
    h = dx::HitObject::TraceRay(as, ..., payload);       hitObjectTraceRayEXT(h, as, ..., payload);
    dx::HitObject::Invoke(h, payload);                   hitObjectExecuteShaderEXT(h, payload);
    uint(h.GetInstanceIndex())                           uint(hitObjectGetInstanceIdEXT(h))

:func:`split_hit_object_declarations` runs before :mod:`.dxr_ray_interfaces`, whose :func:`lower_hit_object_operands`
gives a call its four ray operands and its payload or attribute variable; :func:`lower_hit_objects` then writes the
functions. A copy of a hit object and the functions that have no counterpart here are
refused.
"""

from __future__ import annotations

import copy

from .. import ast as A
from .hit_objects import HIT_OBJECT_TYPE, HitObjectUnsupportedError
from .hub_types import call_name, iter_functions
from .rewrite import child_slot_list, get_child, set_child
from .stage_varyings import GLSL_TARGETS, SPIRV_TARGETS

__all__ = [
    "GLSL_HIT_OBJECT",
    "HIT_OBJECT_QUERY_TYPES",
    "names_glsl_hit_object",
    "is_dxr_hit_object_call",
    "lower_hit_object_operands",
    "lower_hit_objects",
    "split_hit_object_declarations",
]

GLSL_HIT_OBJECT = "hitObjectEXT"
TARGETS = GLSL_TARGETS | SPIRV_TARGETS
_STATIC = f"{HIT_OBJECT_TYPE}::"
_REORDER = "dx::MaybeReorderThread"
# Static function that makes a hit object -> (its GLSL function, its operands without the object).
_MAKERS = {
    "MakeNop": ("hitObjectRecordEmptyEXT", 0),
    "MakeMiss": ("hitObjectRecordMissEXT", 6),
    "TraceRay": ("hitObjectTraceRayEXT", 11),
}
# Method -> (GLSL query, the HLSL type of its value where GLSL's differs).
_QUERIES = {
    "IsNop": ("hitObjectIsEmptyEXT", None),
    "IsMiss": ("hitObjectIsMissEXT", None),
    "IsHit": ("hitObjectIsHitEXT", None),
    "GetRayTMin": ("hitObjectGetRayTMinEXT", None),
    "GetRayTCurrent": ("hitObjectGetRayTMaxEXT", None),
    "GetRayFlags": ("hitObjectGetRayFlagsEXT", None),
    "GetWorldRayOrigin": ("hitObjectGetWorldRayOriginEXT", None),
    "GetWorldRayDirection": ("hitObjectGetWorldRayDirectionEXT", None),
    "GetObjectRayOrigin": ("hitObjectGetObjectRayOriginEXT", None),
    "GetObjectRayDirection": ("hitObjectGetObjectRayDirectionEXT", None),
    "GetObjectToWorld3x4": ("hitObjectGetObjectToWorldEXT", None),
    "GetWorldToObject3x4": ("hitObjectGetWorldToObjectEXT", None),
    "GetObjectToWorld4x3": ("hitObjectGetObjectToWorldEXT", "transpose"),
    "GetWorldToObject4x3": ("hitObjectGetWorldToObjectEXT", "transpose"),
    "GetInstanceIndex": ("hitObjectGetInstanceIdEXT", "uint"),
    "GetInstanceID": ("hitObjectGetInstanceCustomIndexEXT", "uint"),
    "GetGeometryIndex": ("hitObjectGetGeometryIndexEXT", "uint"),
    "GetPrimitiveIndex": ("hitObjectGetPrimitiveIndexEXT", "uint"),
    "GetHitKind": ("hitObjectGetHitKindEXT", None),
    "GetShaderTableIndex": ("hitObjectGetShaderBindingTableRecordIndexEXT", None),
}
# GLSL query -> the CrossGL type of its result. Its SPIR-V instruction is ``Op`` and the capitalized name.
HIT_OBJECT_QUERY_TYPES = {
    "hitObjectIsEmptyEXT": "bool",
    "hitObjectIsMissEXT": "bool",
    "hitObjectIsHitEXT": "bool",
    "hitObjectGetRayTMinEXT": "float",
    "hitObjectGetRayTMaxEXT": "float",
    "hitObjectGetRayFlagsEXT": "uint",
    "hitObjectGetWorldRayOriginEXT": "vec3",
    "hitObjectGetWorldRayDirectionEXT": "vec3",
    "hitObjectGetObjectRayOriginEXT": "vec3",
    "hitObjectGetObjectRayDirectionEXT": "vec3",
    "hitObjectGetObjectToWorldEXT": "mat4x3",
    "hitObjectGetWorldToObjectEXT": "mat4x3",
    "hitObjectGetInstanceIdEXT": "int",
    "hitObjectGetInstanceCustomIndexEXT": "int",
    "hitObjectGetGeometryIndexEXT": "int",
    "hitObjectGetPrimitiveIndexEXT": "int",
    "hitObjectGetHitKindEXT": "uint",
    "hitObjectGetShaderBindingTableRecordIndexEXT": "uint",
}
# Method that is a statement -> its GLSL function; each has one operand.
_STATEMENTS = {
    "SetShaderTableIndex": "hitObjectSetShaderBindingTableRecordIndexEXT",
    "GetAttributes": "hitObjectGetAttributesEXT",
}
# HLSL form of a call that names a ray description, a payload or attributes: (operands, ray operand, variable operand).
_DXR_OPERANDS = {
    "TraceRay": (8, 6, 7),
    "MakeMiss": (3, 2, None),
    "Invoke": (2, None, 1),
}


def _static_function(node):
    name = str(call_name(node)) if isinstance(node, A.FunctionCallNode) else ""
    return name[len(_STATIC) :] if name.startswith(_STATIC) else None


def _is_hit_object(type_node):
    return isinstance(type_node, A.NamedType) and type_node.name == HIT_OBJECT_TYPE


def _method(node):
    """The name of the method that ``node`` calls on a variable, or ``None``."""
    function = getattr(node, "function", None)
    if isinstance(node, A.FunctionCallNode) and isinstance(
        function, A.MemberAccessNode
    ):
        return function.member
    return None


def names_glsl_hit_object(node) -> bool:
    """Whether ``node`` is the type of a hit object in GLSL's form."""
    return isinstance(node, A.NamedType) and node.name == GLSL_HIT_OBJECT


def split_hit_object_declarations(program, target) -> bool:
    """Write ``dx::HitObject h = value;`` as a declaration and an assignment; returns whether there was one.

    A function that returns a hit object writes it to a parameter instead.
    """
    if str(target or "").lower() not in TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return False
    split = False
    for function in iter_functions(program):
        for block in list(function.walk()):
            if not isinstance(block, A.BlockNode):
                continue
            statements = []
            for statement in block.statements:
                inner = getattr(statement, "expression", None)
                if (
                    isinstance(inner, A.AssignmentNode)
                    and _static_function(inner.value) is not None
                ):
                    statement = inner
                statements.append(statement)
                if (
                    isinstance(statement, A.VariableNode)
                    and _is_hit_object(statement.var_type)
                    and statement.initial_value is not None
                ):
                    value, statement.initial_value = statement.initial_value, None
                    statements.append(
                        A.AssignmentNode(A.IdentifierNode(statement.name), value)
                    )
                    split = True
            block.statements[:] = statements
    _write_results(program)
    return split


def _returned_variable(function, returns):
    """The declaration of the one variable that every return of ``function`` returns, or ``None``."""
    names = {getattr(node.value, "name", None) for node in returns}
    if len(names) != 1 or not all(
        isinstance(node.value, A.IdentifierNode) for node in returns
    ):
        return None
    for statement in function.body.statements:
        if isinstance(statement, A.VariableNode) and {statement.name} == names:
            return statement
    return None


def _write_result(function, result):
    """Let ``function``, which returned a hit object, write it to its last parameter ``result``."""
    returns = [node for node in function.body.walk() if isinstance(node, A.ReturnNode)]
    declared = _returned_variable(function, returns)
    if declared is not None:
        function.body.statements.remove(declared)
        result = declared.name
    for block in list(function.body.walk()):
        for field, key in child_slot_list(block):
            node = get_child(block, field, key)
            if not isinstance(node, A.ReturnNode) or node.value is None:
                continue
            value, node.value = node.value, None
            if declared is None:
                stored = A.AssignmentNode(A.IdentifierNode(result), value)
                set_child(block, field, key, A.BlockNode([stored, node]))
    kind, function.return_type = function.return_type, A.PrimitiveType("void")
    # An opaque parameter is the caller's variable. GLSL lets no ``out`` or ``inout`` stand before one.
    function.parameters.append(A.ParameterNode(result, kind))


def _write_results(program):
    """Give every function that returns a hit object a parameter for it, and its calls the variable they assign."""
    returning = {
        function.name
        for function in iter_functions(program)
        if _is_hit_object(function.return_type) and function.body is not None
    }
    if not returning:
        return
    for function in list(iter_functions(program)):
        if function.name in returning and _is_hit_object(function.return_type):
            taken = {getattr(node, "name", None) for node in function.walk()}
            result = "crossgl_hit_object"
            while result in taken:
                result += "_"
            _write_result(function, result)
    for block in list(program.walk()):
        if isinstance(block, A.ExpressionStatementNode):
            continue
        for field, key in child_slot_list(block):
            node = get_child(block, field, key)
            inner = getattr(node, "expression", None)
            assigned = inner if isinstance(inner, A.AssignmentNode) else node
            if (
                isinstance(assigned, A.AssignmentNode)
                and isinstance(assigned.value, A.FunctionCallNode)
                and call_name(assigned.value) in returning
            ):
                call = assigned.value
                call.arguments = call.args = [*call.arguments, assigned.target]
                set_child(block, field, key, A.ExpressionStatementNode(call))


def is_dxr_hit_object_call(node) -> bool:
    """Whether ``node`` is a hit object call whose ray, payload or attributes are written as HLSL writes them."""
    form = _DXR_OPERANDS.get(_static_function(node))
    if form is not None:
        count, _, variable = form
        return len(node.arguments) == count and not (
            variable is not None and isinstance(node.arguments[variable], A.LiteralNode)
        )
    return (
        _method(node) == "GetAttributes"
        and len(node.arguments) == 1
        and not isinstance(node.arguments[0], A.LiteralNode)
    )


def lower_hit_object_operands(lowering, statement):
    """``statement`` with the operands of its hit object call as GLSL takes them, or ``None`` when it has no such call.

    ``lowering`` is the :class:`~.dxr_ray_interfaces._Lowering` at work, which declares the variables.
    """
    if isinstance(statement, A.ExpressionStatementNode):
        call = statement.expression
    elif isinstance(statement, A.AssignmentNode):
        call = statement.value
    else:
        return None
    if not is_dxr_hit_object_call(call):
        return None
    function = _static_function(call)
    if function is None:
        storage, what, function = "hitObjectAttributeEXT", "attributes", _method(call)
        ray, passed = None, 0
    else:
        storage, what = "rayPayloadEXT", "payload"
        _, ray, passed = _DXR_OPERANDS[function]
    arguments, before, after = list(call.arguments), [], []
    if passed is not None:
        place = arguments[passed]
        struct = lowering.argument_type(place, what, f"{HIT_OBJECT_TYPE}::{function}")
        name, location = lowering.outgoing_variable(storage, struct)
        arguments[passed] = lowering.payload_operand(name, location)
        if storage == "rayPayloadEXT":
            before.append(
                A.AssignmentNode(A.IdentifierNode(name), copy.deepcopy(place))
            )
        after.append(A.AssignmentNode(copy.deepcopy(place), A.IdentifierNode(name)))
    if ray is not None:
        members, prefix = lowering.ray_operands(arguments[ray])
        before[:0] = prefix
        arguments[ray : ray + 1] = members
    call.arguments = call.args = arguments
    return A.BlockNode([*before, statement, *after])


class _Writer:
    def __init__(self, target):
        self.target = target

    def refuse(self, node, what):
        error = HitObjectUnsupportedError(
            self.target,
            detail=what,
            source_location=getattr(node, "source_location", None),
        )
        raise error

    def statement(self, node):
        """The GLSL call of an assignment that makes a hit object, or ``None``."""
        inner = node.expression if isinstance(node, A.ExpressionStatementNode) else node
        if not isinstance(inner, A.AssignmentNode):
            return None
        function = _static_function(inner.value)
        maker = _MAKERS.get(function)
        if maker is None or len(inner.value.arguments) != maker[1]:
            return None
        return A.ExpressionStatementNode(
            _call(maker[0], [inner.target, *inner.value.arguments])
        )

    def expression(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return None
        arguments = list(node.arguments)
        if _static_function(node) == "Invoke" and len(arguments) == 2:
            return _call("hitObjectExecuteShaderEXT", arguments)
        if call_name(node) == _REORDER and len(arguments) in (1, 3):
            return _call("reorderThreadEXT", arguments)
        method = _method(node)
        if method in _QUERIES and not arguments:
            name, converted = _QUERIES[method]
            value = _call(name, [node.function.object])
            return _call(converted, [value]) if converted else value
        if method in _STATEMENTS and len(arguments) == 1:
            return _call(_STATEMENTS[method], [node.function.object, *arguments])
        return None

    def rewrite(self, node, objects):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            new = self.statement(child)
            if new is not None:
                set_child(node, field, key, new)
                child = new
            self.rewrite(child, objects)
            if (
                _method(child) is not None
                and getattr(child.function.object, "name", None) not in objects
            ):
                continue
            new = self.expression(child)
            if new is not None:
                set_child(node, field, key, new)

    def check(self, program):
        for function in iter_functions(program):
            if _is_hit_object(function.return_type):
                self.refuse(function, f"function '{function.name}' returns one")
        for node in program.walk():
            if (
                isinstance(node, A.FunctionCallNode)
                and call_name(node) == _REORDER
                and len(node.arguments) != 2
            ):
                self.refuse(node, f"{_REORDER} takes a variable of its type first")
            name = _static_function(node)
            if name is not None:
                self.refuse(
                    node,
                    f"{_STATIC}{name} with {len(node.arguments)} operands is not the whole value of an assignment "
                    "or has no counterpart",
                )


def _call(name, arguments):
    return A.FunctionCallNode(A.IdentifierNode(name), arguments)


def _hit_object_names(nodes):
    return {
        node.name
        for node in nodes
        if (isinstance(node, A.VariableNode) and _is_hit_object(node.var_type))
        or (isinstance(node, A.ParameterNode) and _is_hit_object(node.param_type))
    }


def lower_hit_objects(program, target) -> bool:
    """Write the hit objects of ``program`` as GLSL's functions, in place; returns whether there were any."""
    target = str(target or "").lower()
    if target not in TARGETS or not isinstance(program, A.ShaderNode):
        return False
    types = [node for node in program.walk() if _is_hit_object(node)]
    writer = _Writer(target)
    if not types:
        writer.check(program)
        return False
    for function in iter_functions(program):
        objects = _hit_object_names([*(function.parameters or []), *function.walk()])
        if function.body is None:
            continue
        for node in function.body.walk():
            value = getattr(node, "value", None)
            if (
                isinstance(node, A.AssignmentNode)
                and isinstance(value, A.IdentifierNode)
                and value.name in objects
            ):
                writer.refuse(node, f"'{value.name}' is copied")
        writer.rewrite(function, objects)
    writer.check(program)
    for node in program.walk():
        if isinstance(node, A.ParameterNode) and _is_hit_object(node.param_type):
            node.qualifiers = []
            node.attributes = []
    for node in types:
        node.name = GLSL_HIT_OBJECT
    return True
