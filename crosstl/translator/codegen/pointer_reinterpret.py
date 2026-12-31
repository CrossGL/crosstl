"""Shared contracts for storage-backed pointer reinterpretation."""

import re
from dataclasses import dataclass

from ..ast import IdentifierNode, MemberAccessNode, UnaryOpNode
from .pointer_view_uses import metal_pointer_view_is_read_only_use


@dataclass(frozen=True)
class ScalarStorageLayout:
    """Logical scalar layout retained across a pointer view change."""

    name: str
    kind: str
    bit_width: int
    signed: bool = False

    @property
    def byte_width(self):
        return self.bit_width // 8


_SCALAR_LAYOUTS = {
    "char": ScalarStorageLayout("int8", "integer", 8, True),
    "i8": ScalarStorageLayout("int8", "integer", 8, True),
    "int8": ScalarStorageLayout("int8", "integer", 8, True),
    "int8_t": ScalarStorageLayout("int8", "integer", 8, True),
    "uchar": ScalarStorageLayout("uint8", "integer", 8),
    "u8": ScalarStorageLayout("uint8", "integer", 8),
    "uint8": ScalarStorageLayout("uint8", "integer", 8),
    "uint8_t": ScalarStorageLayout("uint8", "integer", 8),
    "short": ScalarStorageLayout("int16", "integer", 16, True),
    "i16": ScalarStorageLayout("int16", "integer", 16, True),
    "int16": ScalarStorageLayout("int16", "integer", 16, True),
    "int16_t": ScalarStorageLayout("int16", "integer", 16, True),
    "ushort": ScalarStorageLayout("uint16", "integer", 16),
    "u16": ScalarStorageLayout("uint16", "integer", 16),
    "uint16": ScalarStorageLayout("uint16", "integer", 16),
    "uint16_t": ScalarStorageLayout("uint16", "integer", 16),
    "int": ScalarStorageLayout("int", "integer", 32, True),
    "i32": ScalarStorageLayout("int", "integer", 32, True),
    "int32": ScalarStorageLayout("int", "integer", 32, True),
    "int32_t": ScalarStorageLayout("int", "integer", 32, True),
    "uint": ScalarStorageLayout("uint", "integer", 32),
    "u32": ScalarStorageLayout("uint", "integer", 32),
    "uint32": ScalarStorageLayout("uint", "integer", 32),
    "uint32_t": ScalarStorageLayout("uint", "integer", 32),
    "half": ScalarStorageLayout("float16", "floating", 16),
    "f16": ScalarStorageLayout("float16", "floating", 16),
    "float16": ScalarStorageLayout("float16", "floating", 16),
    "float16_t": ScalarStorageLayout("float16", "floating", 16),
    "bfloat": ScalarStorageLayout("bfloat16", "floating", 16),
    "bfloat16": ScalarStorageLayout("bfloat16", "floating", 16),
    "bfloat16_t": ScalarStorageLayout("bfloat16", "floating", 16),
    "float": ScalarStorageLayout("float", "floating", 32),
    "float32": ScalarStorageLayout("float", "floating", 32),
    "float32_t": ScalarStorageLayout("float", "floating", 32),
    "long": ScalarStorageLayout("int64", "integer", 64, True),
    "i64": ScalarStorageLayout("int64", "integer", 64, True),
    "int64": ScalarStorageLayout("int64", "integer", 64, True),
    "int64_t": ScalarStorageLayout("int64", "integer", 64, True),
    "ulong": ScalarStorageLayout("uint64", "integer", 64),
    "u64": ScalarStorageLayout("uint64", "integer", 64),
    "uint64": ScalarStorageLayout("uint64", "integer", 64),
    "uint64_t": ScalarStorageLayout("uint64", "integer", 64),
    "double": ScalarStorageLayout("double", "floating", 64),
}


_LANE_VIEW_SPELLING = re.compile(r"(?:metal::)?([A-Za-z_][A-Za-z0-9_]*?)([234])")
# CrossGL spells narrow vectors with a lane-type prefix, for example ``f16vec4``.
_CROSSGL_LANE_VIEW_COMPONENTS = {
    "f16vec": "float16",
    "bfloat16vec": "bfloat16",
    "i8vec": "int8",
    "u8vec": "uint8",
    "i16vec": "int16",
    "u16vec": "uint16",
}


def same_scalar_lane_view(target_type, source_layout):
    """Return ``(lanes, component)`` when a view gathers source scalars as lanes.

    ``*reinterpret_cast<const device vec<T, N>*>(p)`` over a ``T`` buffer reads
    the N consecutive ``T`` elements at ``p`` as one vector. A target that keeps
    one physical element per logical ``T`` element can gather those lanes
    element by element, which needs no bit-level reinterpretation of the
    backing words. ``component`` is the source spelling of the lane type.
    """

    from ..ast import VectorType

    if source_layout is None or target_type is None:
        return None
    generic_args = list(getattr(target_type, "generic_args", None) or [])
    if isinstance(target_type, VectorType):
        component = getattr(getattr(target_type, "element_type", None), "name", None)
        lanes = getattr(target_type, "size", None)
    elif generic_args:
        # ``vec<T, N>`` whose lane type the frontend could not resolve.
        name = str(getattr(target_type, "name", "")).rsplit("::", 1)[-1]
        if name not in {"vec", "vector"} or len(generic_args) != 2:
            return None
        component = getattr(generic_args[0], "name", None)
        lanes = getattr(generic_args[1], "value", None)
        if isinstance(lanes, str) and lanes.isdigit():
            lanes = int(lanes)
    else:
        spelling = getattr(target_type, "name", target_type)
        if not isinstance(spelling, str):
            return None
        match = _LANE_VIEW_SPELLING.fullmatch(spelling.strip())
        if match is None:
            return None
        component, lanes = match.group(1), int(match.group(2))
        # ``f16vec4`` names its lane type by a prefix; ``half4`` names it by the scalar type itself, which
        # ``scalar_storage_layout`` checks below.
        if component in _CROSSGL_LANE_VIEW_COMPONENTS:
            component = _CROSSGL_LANE_VIEW_COMPONENTS[component]
    if (
        not isinstance(component, str)
        or isinstance(lanes, bool)
        or lanes not in {2, 3, 4}
        or scalar_storage_layout(component) != source_layout
    ):
        return None
    return lanes, component


def scalar_storage_layout(type_name):
    """Return the logical scalar layout for a source type spelling."""

    normalized = str(type_name or "").strip()
    while normalized.endswith(("*", "&")):
        normalized = normalized[:-1].strip()
    if normalized.startswith("metal::"):
        normalized = normalized[len("metal::") :]
    qualifiers = {
        "const",
        "constant",
        "device",
        "thread",
        "threadgroup",
        "volatile",
        "restrict",
    }
    parts = normalized.split()
    while parts and parts[0].lower() in qualifiers:
        parts.pop(0)
    return _SCALAR_LAYOUTS.get(" ".join(parts).lower())


class PointerReinterpretationError(ValueError):
    """Raised when a target cannot preserve a storage pointer view change."""

    project_diagnostic_code = "project.translate.pointer-reinterpret-unsupported"
    missing_capabilities = ("pointer.reinterpretation",)

    def __init__(
        self,
        message,
        *,
        source_type=None,
        target_type=None,
        address_space=None,
        alignment=None,
        access=None,
        target_backend=None,
        reason=None,
        source_location=None,
    ):
        super().__init__(message)
        self.source_type = source_type
        self.target_type = target_type
        self.address_space = address_space
        self.alignment = alignment
        self.access = access
        self.target_backend = target_backend
        self.reason = reason
        self.source_location = source_location


METAL_LOCAL_SINGLE_FIELD_READ_ANNOTATION = "metalLocalSingleFieldReinterpretRead"
METAL_STORAGE_POINTER_REINTERPRET_ANNOTATION = "metalStoragePointerReinterpret"
# Enough parents to see a view through nested pointer arithmetic to its use.
_VIEW_USE_ANCESTOR_DEPTH = 15


def metal_local_single_field_reinterpret_contract(expression):
    """Return the validated Metal-local value-view contract, if present."""

    annotations = getattr(expression, "annotations", None) or {}
    return annotations.get(METAL_LOCAL_SINGLE_FIELD_READ_ANNOTATION)


def metal_storage_pointer_reinterpret_contract(expression):
    """Return the validated same-address-space Metal storage-view contract."""

    annotations = getattr(expression, "annotations", None) or {}
    return annotations.get(METAL_STORAGE_POINTER_REINTERPRET_ANNOTATION)


def _crossgl_type_identity(type_node):
    if type_node is None:
        return None
    name = getattr(type_node, "name", None)
    if name is not None:
        generic_args = tuple(
            _crossgl_type_identity(argument)
            for argument in getattr(type_node, "generic_args", ()) or ()
        )
        return (type(type_node).__name__, str(name), generic_args)
    element_type = getattr(type_node, "element_type", None)
    if element_type is not None:
        return (
            type(type_node).__name__,
            _crossgl_type_identity(element_type),
            getattr(type_node, "size", None),
        )
    return (type(type_node).__name__, str(type_node))


def _node_operator(node):
    return getattr(node, "operator", getattr(node, "op", None))


def _metal_local_single_field_read_contract(
    expression,
    parent,
    grandparent,
    function,
    structs_by_name,
):
    from ..ast import AssignmentNode, IdentifierNode, PointerType, UnaryOpNode

    if not (
        isinstance(parent, UnaryOpNode)
        and _node_operator(parent) == "*"
        and getattr(parent, "operand", None) is expression
    ):
        return None
    if (
        isinstance(grandparent, AssignmentNode)
        and getattr(grandparent, "target", None) is parent
    ):
        return None
    if isinstance(grandparent, UnaryOpNode) and _node_operator(grandparent) in {
        "&",
        "++",
        "--",
    }:
        return None

    target_pointer = getattr(expression, "target_type", None)
    if not isinstance(target_pointer, PointerType) or getattr(
        target_pointer, "address_space", None
    ) not in {None, "thread"}:
        return None
    pointee = getattr(target_pointer, "pointee_type", None)
    target_name = getattr(pointee, "name", None)
    target_struct = structs_by_name.get(target_name)
    if target_struct is None:
        return None
    if (
        getattr(target_struct, "generic_params", None)
        or getattr(target_struct, "attributes", None)
        or getattr(target_struct, "inheritance", None)
    ):
        return None
    members = list(getattr(target_struct, "members", ()) or ())
    if len(members) != 1:
        return None

    address = getattr(expression, "expression", None)
    if not isinstance(address, UnaryOpNode) or _node_operator(address) != "&":
        return None
    source = getattr(address, "operand", None)
    if not isinstance(source, IdentifierNode) or function is None:
        return None
    source_name = getattr(source, "name", None)
    parameters = [
        parameter
        for parameter in getattr(function, "parameters", ()) or ()
        if getattr(parameter, "name", None) == source_name
    ]
    if len(parameters) != 1:
        return None
    source_type = getattr(parameters[0], "param_type", None)
    member_type = getattr(members[0], "member_type", None)
    if _crossgl_type_identity(source_type) != _crossgl_type_identity(member_type):
        return None
    if isinstance(source_type, PointerType) or getattr(
        source_type, "address_space", None
    ):
        return None

    return {
        "sourceName": source_name,
        "sourceType": source_type,
        "targetType": pointee,
        "targetTypeName": target_name,
    }


def crossgl_literal_positive_integer(expression):
    value = getattr(expression, "value", None)
    if isinstance(value, int) and not isinstance(value, bool):
        return value if value > 0 else None
    if isinstance(value, str):
        try:
            parsed = int(value, 0)
        except ValueError:
            parsed = None
        if parsed is not None:
            return parsed if parsed > 0 else None

    operator = _node_operator(expression)
    if operator not in {"+", "*"}:
        return None
    left = crossgl_literal_positive_integer(getattr(expression, "left", None))
    right = crossgl_literal_positive_integer(getattr(expression, "right", None))
    if left is None or right is None:
        return None
    result = left + right if operator == "+" else left * right
    return result if result > 0 else None


def _metal_aligned_byte_view_struct_contract(struct_node):
    struct_attributes = list(getattr(struct_node, "attributes", ()) or ())
    attributes = [
        attribute
        for attribute in struct_attributes
        if str(getattr(attribute, "name", "")).lower() == "metal_alignas"
    ]
    if len(struct_attributes) != 1 or len(attributes) != 1:
        return None
    arguments = list(getattr(attributes[0], "arguments", ()) or ())
    if len(arguments) != 1:
        return None
    alignment = crossgl_literal_positive_integer(arguments[0])
    if alignment is None or alignment & (alignment - 1):
        return None
    if getattr(struct_node, "generic_params", None) or getattr(
        struct_node, "inheritance", None
    ):
        return None

    members = [
        member
        for member in getattr(struct_node, "members", ()) or ()
        if "static" not in {
            str(getattr(item, "name", item)).lower()
            for item in [
                *(getattr(member, "qualifiers", ()) or ()),
                *(getattr(member, "attributes", ()) or ()),
            ]
        }
    ]
    if len(members) != 1:
        return None
    member_type = getattr(members[0], "member_type", None)
    if member_type is None or member_type.__class__.__name__ != "ArrayType":
        return None
    element_type = getattr(member_type, "element_type", None)
    element_name = str(getattr(element_type, "name", "")).lower()
    if element_name not in {"uchar", "u8", "uint8", "uint8_t"}:
        return None
    byte_width = crossgl_literal_positive_integer(getattr(member_type, "size", None))
    if byte_width is None or alignment > byte_width or byte_width % alignment:
        return None
    return {"alignment": alignment, "byteWidth": byte_width}


def _metal_immediate_aggregate_value_read(expression, parent, grandparent):
    """Return whether a cast is consumed only by an immediate value load."""

    from ..ast import AssignmentNode, UnaryOpNode

    return (
        isinstance(parent, UnaryOpNode)
        and _node_operator(parent) == "*"
        and getattr(parent, "operand", None) is expression
        and isinstance(grandparent, AssignmentNode)
        and getattr(grandparent, "value", None) is parent
        and getattr(grandparent, "operator", None) == "="
    )


_METAL_RECORD_ATTRIBUTES = frozenset({"metal_alignas", "union_layout"})


def _metal_record_view_is_declared_storage(struct_node):
    """Whether ``struct_node`` is a concrete record whose layout the Metal renderer can compute.

    Metal output keeps the record's declaration and the cast, so a view reads the same bytes as in the source when the
    declared layout is Metal's own. The renderer computes that layout, because it depends on how members are spelled.
    """
    if getattr(struct_node, "generic_params", None) or getattr(
        struct_node, "inheritance", None
    ):
        return False
    return bool(getattr(struct_node, "members", None)) and all(
        str(getattr(attribute, "name", attribute)).lower() in _METAL_RECORD_ATTRIBUTES
        for attribute in getattr(struct_node, "attributes", ()) or ()
    )


def _metal_native_pointee_name(pointee):
    """Spell a pointee that is a native Metal vector or matrix without a type name."""

    from ..ast import MatrixType

    if isinstance(pointee, MatrixType):
        element_name = getattr(getattr(pointee, "element_type", None), "name", None)
        # A pointee is the MSL type itself: ``double`` matrices have none, and the type mapping refuses them.
        return f"{element_name}{pointee.cols}x{pointee.rows}" if element_name else None
    return _metal_vector_pointee_name(pointee)


def _metal_vector_pointee_name(pointee):
    """Spell a 2- to 4-lane scalar vector pointee such as ``float4``.

    Metal sources often spell such views as ``metal::vec<T, N>``, which the
    frontend resolves to a structural vector type without a name. The view is a
    native Metal vector, so it needs no record layout proof; the renderer still
    proves the source pointer, address space and constness.
    """

    from ..ast import PrimitiveType, VectorType

    if not isinstance(pointee, VectorType):
        return None
    element = getattr(pointee, "element_type", None)
    size = getattr(pointee, "size", None)
    element_name = getattr(element, "name", None)
    if (
        not isinstance(element, PrimitiveType)
        or not element_name
        or isinstance(size, bool)
        or size not in {2, 3, 4}
    ):
        return None
    return f"{element_name}{size}"


def _metal_storage_pointer_reinterpret_contract(
    expression, structs_by_name, parent=None, grandparent=None, ancestors=()
):
    """Admit only explicitly qualified, layout-proven storage pointer views.

    Source pointer/addressability, exact address-space agreement, source scalar
    layout, and const preservation depend on function-local type state and are
    therefore proved again by the Metal renderer, and so is the layout of a
    record. Keeping those checks late avoids guessing from syntax while this
    early contract rejects unqualified casts and records whose attributes give
    them a layout that is not Metal's own.
    """

    from ..ast import PointerType

    target_pointer = getattr(expression, "target_type", None)
    if not isinstance(target_pointer, PointerType):
        return None

    address_space = getattr(target_pointer, "address_space", None)
    if address_space not in {
        "constant",
        "device",
        "thread",
        "threadgroup",
        "threadgroup_imageblock",
    }:
        return None

    immediate_value_read = _metal_immediate_aggregate_value_read(
        expression, parent, grandparent
    )
    pointee = getattr(target_pointer, "pointee_type", None)
    target_name = getattr(pointee, "name", None) or _metal_native_pointee_name(pointee)
    if not target_name:
        return None
    byte_view_contract = None
    record_view = False
    target_struct = structs_by_name.get(target_name)
    if target_struct is not None:
        byte_view_contract = _metal_aligned_byte_view_struct_contract(target_struct)
        if byte_view_contract is None:
            record_view = _metal_record_view_is_declared_storage(target_struct)
            if not record_view:
                return None

    access_mode = getattr(target_pointer, "access_mode", None)
    if access_mode not in {None, "read", "write", "read_write"}:
        return None
    resource_qualifiers = tuple(
        str(getattr(qualifier, "kind", getattr(qualifier, "name", qualifier)))
        for qualifier in getattr(target_pointer, "resource_qualifiers", ()) or ()
    )
    if resource_qualifiers:
        return None

    is_mutable = bool(getattr(target_pointer, "is_mutable", True))
    if address_space == "constant" and is_mutable:
        if access_mode not in {None, "read"}:
            return None
        # ``constant`` storage is read-only without a ``const``: ``(constant uchar*)table`` is a read-only view.
        is_mutable = False
    if access_mode == "read" and is_mutable:
        return None
    if access_mode in {"write", "read_write"} and not is_mutable:
        return None

    if immediate_value_read:
        usage = "immediate-value-read"
    elif any(
        candidate is not None
        and candidate.__class__.__name__ in {"FunctionCallNode", "MethodCallNode"}
        for candidate in (parent, grandparent)
    ):
        usage = "call-argument"
    else:
        usage = "general"
    contract = {
        "targetType": pointee,
        "targetTypeName": str(target_name),
        "addressSpace": address_space,
        "isMutable": is_mutable,
        "accessMode": access_mode,
        "usage": usage,
        "readOnlyUse": (
            immediate_value_read
            or metal_pointer_view_is_read_only_use(expression, ancestors)
        ),
    }
    if byte_view_contract is not None:
        contract.update(
            {
                "aggregateByteView": True,
                "alignment": byte_view_contract["alignment"],
                "byteWidth": byte_view_contract["byteWidth"],
            }
        )
    elif record_view:
        contract["recordView"] = True
    return contract


# A pointer of these languages converts to one of another type, and types there are laid out as in the source.
_C_POINTER_TARGETS = frozenset({"cuda", "hip"})
# Their generators convert the pointers whose elements have one layout, and refuse the others.
_CHECKED_BY_GENERATOR = frozenset({"mojo", "opencl"})


def validate_pointer_reinterpretation_target(ast, target):
    """Reject targets that cannot preserve the shared pointer-view contract."""

    if target in {"metal", "directx", "opengl", "vulkan"}:
        from .lane_records import lower_record_byte_copies

        # Byte-view copies between lane-record elements become element copies
        # on every target, which need no alignment proof.
        lower_record_byte_copies(ast)

    if target in {"directx", "opengl", "vulkan"}:
        from .scalar_wrapper_views import normalize_scalar_wrapper_views

        # Metal keeps record views natively; typed-buffer targets reuse their
        # scalar view lowering for one-scalar wrapper records.
        normalize_scalar_wrapper_views(ast)
        return

    if target in _C_POINTER_TARGETS or target in _CHECKED_BY_GENERATOR:
        return

    from ..ast import FunctionNode, PointerReinterpretNode

    structs_by_name = {
        getattr(struct, "name", None): struct
        for struct in getattr(ast, "structs", ()) or ()
        if getattr(struct, "name", None)
    }
    seen = set()
    unsupported = []
    path = []

    def walk(value, parent=None, grandparent=None, function=None):
        if (
            value is None
            or isinstance(value, (str, int, float, bool))
            or (type(value) is list and not value)
        ):
            return
        value_id = id(value)
        if value_id in seen:
            return
        seen.add(value_id)
        if isinstance(value, FunctionNode):
            function = value
        if isinstance(value, PointerReinterpretNode):
            local_contract = None
            storage_contract = None
            if target == "metal" and not getattr(
                value.target_type, "address_space", None
            ):
                # The generator checks the cast again once it knows which memory the pointer designates.
                return walk(value.expression, value, parent, function)
            if target == "metal":
                local_contract = _metal_local_single_field_read_contract(
                    value,
                    parent,
                    grandparent,
                    function,
                    structs_by_name,
                )
                if local_contract is None:
                    # Only a storage view needs its parent and the next
                    # few ancestors, nearest first, to check for writes.
                    ancestors = tuple(reversed(path[-(_VIEW_USE_ANCESTOR_DEPTH + 1) :]))
                    storage_contract = _metal_storage_pointer_reinterpret_contract(
                        value, structs_by_name, parent, grandparent, ancestors
                    )
            if local_contract is not None:
                value.annotations[METAL_LOCAL_SINGLE_FIELD_READ_ANNOTATION] = (
                    local_contract
                )
            elif storage_contract is not None:
                value.annotations[METAL_STORAGE_POINTER_REINTERPRET_ANNOTATION] = (
                    storage_contract
                )
            else:
                unsupported.append(value)
        if isinstance(value, dict):
            children = value.values()
        elif isinstance(value, (list, tuple, set)):
            children = value
        else:
            # Preserve field order, including extension fields. Most nodes
            # also hold unset fields or text which cannot contain a view.
            fields = getattr(value, "__dict__", None)
            if fields is not None:
                path.append(value)
                for key, child in fields.items():
                    if (
                        child is not None
                        and type(child) is not str
                        and key not in {"parent", "annotations"}
                    ):
                        walk(child, value, parent, function)
                path.pop()
            return
        path.append(value)
        for child in children:
            walk(child, value, parent, function)
        path.pop()

    walk(ast)
    if not unsupported:
        return
    expression = unsupported[0]
    pointee_type = getattr(expression.target_type, "pointee_type", None)
    target_type = getattr(pointee_type, "name", str(pointee_type))
    raise PointerReinterpretationError(
        f"{target} does not implement storage-backed pointer reinterpretation",
        target_type=target_type,
        target_backend=target,
        reason="target-lowering-unavailable",
        source_location=getattr(expression, "source_location", None),
    )


def addresses_one_variable(node):
    """Whether ``node`` is ``&v`` or ``&v.member``, behind which no further element of the type lies.

    The components of a three-component vector lie together, so a pointer to them is right there, although a target
    pads the vector to four in an array.
    """
    if not isinstance(node, UnaryOpNode) or str(node.operator) != "&":
        return False
    place = node.operand
    while isinstance(place, MemberAccessNode):
        place = place.object_expr
    return isinstance(place, IdentifierNode)
