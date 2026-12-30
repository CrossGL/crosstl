"""Constants the host supplies, in the types that a target can specialize.

MSL gives a function constant any scalar or vector type, and ``is_function_constant_defined(name)`` says whether the
host set it (MSL 3.2 section 5.8.1). Elsewhere a specialization constant is one scalar: SPIR-V's ``OpSpecConstant``,
GLSL's ``constant_id``, WGSL's ``override`` and Slang's ``[vk::constant_id]``. WGSL and rust-gpu have none of 64 bits,
and rust-gpu's have exactly 32. :func:`lower_host_constant_types` therefore

- declares a constant for each lane of a vector: ``constant float2 v [[function_constant(4)]];`` becomes ``v_x`` with
  the id 4, ``v_y`` with the first id that the program does not use, and ``constant vec2 v = vec2(v_x, v_y);``. An
  integer of 64 bits becomes ``n_low`` and ``n_high`` the same way;
- reads ``name_is_defined``, a ``bool`` constant that is false unless the host sets it, for
  ``is_function_constant_defined(name)``. The constant itself then has the default zero;
- computes a constant that follows one where it is read, if it is a vector or no 32-bit number. The initializers of a
  module do less than its functions do: WGSL has no ``override`` of such a type, slangc writes invalid SPIR-V for a
  ``static bool2`` that follows a constant, and GLSL and SPIR-V output convert to ``half`` with several statements.

In Metal output the declaration is the one of the source, but the program computes 8-bit and 16-bit integers as 32-bit
ones. Metal refuses to give a ``uint`` constant the ``uchar`` that the host has for it, so the function constant keeps
its type and the program reads ``name_value``, which is converted from it.
"""

from __future__ import annotations

import struct

from .. import ast as A
from ..codegen.specialization_constants import (
    SpecializationConstantError,
    array_sizes_reading,
    case_labels_reading,
    declares_specialization_id,
    identifier_names,
    module_constant_names,
    walk_nodes,
)
from .binding_constants import SPECIALIZATION_INDEX_ATTRIBUTES
from .constant_calls import (
    _convert,
    _literal_node,
    _supported,
    _Unresolved,
    _Value,
    program_evaluators,
)
from .host_constant_queries import DEFINED_QUERY, supplied_constants
from .host_constants import _constructed_type, _constructor, _followers, _Inliner
from .hub_types import (
    BOOL,
    FLOAT32,
    INT32,
    UINT32,
    HubType,
    call_name,
    type_from_name,
    type_from_node,
)
from .rewrite import call, child_slots, clone, get_child, set_child
from .static_locals import _declared_names, _fresh_name

__all__ = ["lower_host_constant_types"]

_METAL = frozenset({"metal"})
# Targets whose specialization constants are scalars. The others declare variables of any type, which the host writes.
_SCALAR_TARGETS = frozenset(
    {"vulkan", "spirv", "directx", "hlsl", "opengl", "glsl", "wgsl", "slang", "rust"}
)
_NO_64_BITS = frozenset({"wgsl", "rust"})
_ONLY_32_BITS = frozenset({"rust"})
# Targets that need a default value as a literal.
_LITERAL_DEFAULTS = frozenset({"vulkan", "spirv", "rust"})
_SPIRV = frozenset({"vulkan", "spirv"})
_WGSL = frozenset({"wgsl"})
_GLSL = frozenset({"opengl", "glsl"})
_HLSL = frozenset({"directx", "hlsl"})
# HLSL's constants are macros, so any expression of them is an initializer. rust-gpu's are computed later.
_COMPUTED_TARGETS = _SPIRV | _GLSL | {"wgsl", "slang"}
_HALF = HubType("f", 16)
_LITERAL_TYPES = ((bool, BOOL), (int, INT32), (float, FLOAT32))
_BOOLEAN_OPERATORS = frozenset({"==", "!=", "<", "<=", ">", ">=", "&&", "||"})
_LANES = "xyzw"
_COLORS = "rgba"
_SCALAR_NAMES = {
    HubType("b", 1): "bool",
    HubType("i", 8): "int8",
    HubType("u", 8): "uint8",
    HubType("i", 16): "int16",
    HubType("u", 16): "uint16",
    HubType("i", 32): "int",
    HubType("u", 32): "uint",
    HubType("i", 64): "int64",
    HubType("u", 64): "uint64",
    HubType("f", 16): "float16",
    HubType("f", 32): "float",
    HubType("f", 64): "double",
}


def lower_host_constant_types(program, target) -> int:
    """Rewrite the host constants of ``program`` that ``target`` cannot declare as they are; returns how many."""
    if not isinstance(program, A.ShaderNode):
        return 0
    supplied = supplied_constants(program)
    target = str(target or "").lower()
    lowered = _answer_queries(program, supplied, target)
    if not supplied:
        return 0
    _evaluate_defaults(program, supplied, target in _LITERAL_DEFAULTS)
    if target in _METAL:
        return _keep_widths(program, supplied)
    split = []
    if target in _SCALAR_TARGETS:
        split = _split(program, supplied_constants(program), target)
    if target in _SPIRV | _GLSL | _HLSL:
        _check_sizes(program, target)
    if target in _COMPUTED_TARGETS or (split and target in _HLSL):
        _compute_where_read(program, target, split)
    return lowered + len(split)


def _type(node):
    return node.const_type if isinstance(node, A.ConstantNode) else node.var_type


def _value_field(node):
    return "value" if isinstance(node, A.ConstantNode) else "initial_value"


class _Ids:
    """The specialization ids that the program does not use."""

    def __init__(self, supplied):
        self.next = 1 + max((_id(node) or 0 for node in supplied), default=0)

    def take(self):
        self.next += 1
        return self.next - 1


def _id(node):
    for attribute in node.attributes or []:
        if str(attribute.name).lower() in SPECIALIZATION_INDEX_ATTRIBUTES:
            value = getattr((attribute.arguments or [None])[0], "value", None)
            return int(value) if str(value).isdigit() else None
    return None


def _constant(name, type_name, default, identity):
    """The declaration of a specialization constant, as the importers write one with and without a default."""
    literal = A.LiteralNode(identity, A.PrimitiveType("int"))
    if default is None:
        return A.VariableNode(
            name,
            A.PrimitiveType(type_name),
            attributes=[A.AttributeNode("function_constant", [literal])],
            qualifiers=["constant"],
        )
    return A.ConstantNode(
        name,
        A.PrimitiveType(type_name),
        default,
        attributes=[A.AttributeNode("constant_id", [literal])],
    )


def _zero(hub):
    kind = {"b": "bool", "f": "float", "u": "uint"}.get(hub.kind, "int")
    value = {"b": False, "f": 0.0}.get(hub.kind, 0)
    return A.LiteralNode(value, A.PrimitiveType(kind))


# Whether the host set a constant -------------------------------------------------------------------------------------


def _answer_queries(program, supplied, target):
    """Replace the calls of ``is_function_constant_defined``; returns how many constants it declares for that.

    ``is_function_constant_defined(c) ? c : 3`` and ``is_function_constant_defined(c) && c`` read a constant ``c`` with a
    default, if they are all that the program asks about it.
    """
    names = {node.name: node for node in supplied}
    queries = []
    _find_queries(program, queries)
    if not queries:
        return 0
    unanswered = {}
    for query in queries:
        if query.name in names:
            unanswered.setdefault(query.name, []).append(query)
        else:
            # A project gives its constants their values before the translation, which leaves plain ones.
            query.replace(A.LiteralNode(True, A.PrimitiveType("bool")))
    if target in _METAL:
        return 0
    has_defaults = target in _SCALAR_TARGETS
    taken, ids = _declared_names(program), _Ids(supplied)
    declared = []
    for name, node in names.items():
        asked = unanswered.get(name)
        if asked is None:
            continue
        defaults = {_spelling(query.default) for query in asked}
        if has_defaults and len(defaults) == 1 and None not in defaults:
            _set_default(node, asked[0].default)
            for query in asked:
                query.owner_of_form.replace(A.IdentifierNode(name))
            continue
        flag = _fresh_name(f"{name}_is_defined", taken)
        for query in asked:
            query.replace(A.IdentifierNode(flag))
        default = None
        if has_defaults:
            default = A.LiteralNode(False, A.PrimitiveType("bool"))
            if getattr(node, _value_field(node)) is None:
                _set_default(node, _zero_of(_type(node)))
        declared.append(_constant(flag, "bool", default, ids.take()))
    _declare(program, declared)
    return len(declared)


class _Slot:
    def __init__(self, owner, field, key):
        self.owner, self.field, self.key = owner, field, key

    def replace(self, node):
        set_child(self.owner, self.field, self.key, node)


class _Query(_Slot):
    """A call of the function, and what the expression around it reads if the host did not set the constant."""

    def __init__(self, slot, name, form=None, default=None):
        super().__init__(*slot)
        self.name = name
        self.owner_of_form = form
        self.default = default


def _find_queries(node, queries):
    for slot in list(child_slots(node)):
        child = get_child(node, *slot)
        form = _default_form(child)
        if form is not None:
            name, query, default = form
            queries.append(_Query(query, name, _Slot(node, *slot), default))
        elif _asked_name(child) is not None:
            queries.append(_Query((node, *slot), _asked_name(child)))
        else:
            _find_queries(child, queries)


def _asked_name(node):
    if isinstance(node, A.FunctionCallNode) and call_name(node) == DEFINED_QUERY:
        arguments = node.arguments or []
        return getattr(arguments[0], "name", None) if len(arguments) == 1 else None
    return None


def _default_form(node):
    """``(name, slot of the query, default)`` for an expression that is the constant or a literal, or ``None``."""
    if isinstance(node, A.TernaryOpNode):
        name = _asked_name(node.condition)
        if name is not None and _reads(node.true_expr, name):
            if _spelling(node.false_expr) is not None:
                return name, (node, "condition", None), node.false_expr
        return None
    if not isinstance(node, A.BinaryOpNode) or node.operator not in ("&&", "||"):
        return None
    asked, slot = node.left, (node, "left", None)
    if node.operator == "||":
        if not isinstance(asked, A.UnaryOpNode) or asked.operator != "!":
            return None
        asked, slot = asked.operand, (asked, "operand", None)
    name = _asked_name(asked)
    if name is None or not _reads(node.right, name):
        return None
    default = A.LiteralNode(node.operator == "||", A.PrimitiveType("bool"))
    return name, slot, default


def _reads(node, name):
    return isinstance(node, A.IdentifierNode) and node.name == name


def _spelling(default):
    """The text of a default that is a literal, with its sign; ``None`` for any other expression."""
    if isinstance(default, A.LiteralNode):
        return repr(default.value)
    if isinstance(default, A.UnaryOpNode) and default.operator == "-":
        operand = _spelling(default.operand)
        return None if operand is None else f"-{operand}"
    return None


def _set_default(node, default):
    setattr(node, _value_field(node), default)
    node.attributes = [
        (
            A.AttributeNode("constant_id", attribute.arguments)
            if str(attribute.name).lower() in SPECIALIZATION_INDEX_ATTRIBUTES
            else attribute
        )
        for attribute in node.attributes
    ]


def _declare(program, declared):
    program.constants = [
        *(node for node in declared if isinstance(node, A.ConstantNode)),
        *(program.constants or []),
    ]
    program.global_variables = [
        *(node for node in declared if isinstance(node, A.VariableNode)),
        *(program.global_variables or []),
    ]


def _zero_of(type_node):
    hub = type_from_node(type_node)
    if hub is None or hub.lanes == 1:
        return _zero(hub or UINT32)
    return call(_constructor(type_node), [_zero(hub.scalar)] * hub.lanes)


# Constants of a type that a target cannot specialize -----------------------------------------------------------------


def _evaluate_defaults(program, supplied, all_of_them):
    """Replace the defaults that are expressions by their values, where :mod:`.constant_calls` can compute them.

    Unless ``all_of_them`` are wanted, only the ones that read another constant: generators declare the constants of
    the host first.
    """
    evaluator = None
    for node in supplied:
        field = _value_field(node)
        default = getattr(node, field)
        if default is None or isinstance(default, A.LiteralNode):
            continue
        if not all_of_them and not identifier_names(default):
            continue
        if evaluator is None:
            _scope, evaluator = next(iter(program_evaluators(program)))
        try:
            hub = type_from_node(_type(node))
            setattr(node, field, _literal_of(default, hub, evaluator))
        except _Unresolved:
            continue


def _literal_of(node, hub, evaluator):
    """The value of ``node`` as a literal for a constant of the scalar type ``hub``."""
    if hub == _HALF:
        value = _Value(FLOAT32, _half_value(node, evaluator))
    else:
        value = _convert(evaluator.fold(node), _supported(hub))
    return _plain_literal(value)


def _half_value(node, evaluator):
    """The value of a ``half`` constant, whose literals :mod:`.constant_calls` does not evaluate."""
    if isinstance(node, A.UnaryOpNode) and node.operator == "-":
        return -_half_value(node.operand, evaluator)
    if isinstance(node, A.LiteralNode) and type(node.value) in (int, float):
        value = float(node.value)
    elif (
        isinstance(node, A.FunctionCallNode)
        and type_from_name(call_name(node)) in (_HALF, FLOAT32)
        and len(node.arguments) == 1
    ):
        value = _half_value(node.arguments[0], evaluator)
    else:
        value = _convert(evaluator.fold(node), FLOAT32).value
    try:
        return struct.unpack("<e", struct.pack("<e", value))[0]
    except OverflowError:
        raise _Unresolved("the value overflows half") from None


def _plain_literal(value):
    """A literal of ``value`` without the conversion that :func:`_literal_node` gives the small integers."""
    literal = _literal_node(value)
    return literal.arguments[0] if isinstance(literal, A.FunctionCallNode) else literal


def _split(program, supplied, target):
    """Declare the parts of each constant that ``target`` cannot specialize as one; returns the names of these."""
    whole = [(node, _parts(type_from_node(_type(node)), target)) for node in supplied]
    whole = [(node, parts) for node, parts in whole if parts]
    if not whole:
        return []
    taken, ids = _declared_names(program), _Ids(supplied)
    _scope, evaluator = next(iter(program_evaluators(program)))
    declared, values, removed = [], {}, set()
    for node, parts in whole:
        default = getattr(node, _value_field(node))
        try:
            defaults = _part_defaults(node, default, parts, evaluator)
        except _Unresolved:
            continue
        hub = type_from_node(_type(node))
        names = []
        for index, (suffix, type_name) in enumerate(parts):
            names.append(_fresh_name(f"{node.name}{suffix}", taken))
            identity = _id(node) if index == 0 else ids.take()
            declared.append(_constant(names[-1], type_name, defaults[index], identity))
        values[node.name] = A.VariableNode(
            node.name,
            _type(node),
            _whole(hub, _type(node), names, target),
            qualifiers=["constant"],
        )
        removed.add(id(node))
    program.constants = [c for c in program.constants or [] if id(c) not in removed]
    program.global_variables = [
        *values.values(),
        *(v for v in program.global_variables or [] if id(v) not in removed),
    ]
    _declare(program, declared)
    return list(values)


def _parts(hub, target):
    """``(suffix, type name)`` of the constants that stand for one of the type ``hub``, or an empty list."""
    if hub is None:
        return []
    halves = target in _NO_64_BITS and hub.bits == 64
    if halves and hub.kind == "f":
        return []
    narrow = target in _ONLY_32_BITS and hub.bits in (8, 16)
    if hub.lanes == 1 and not halves and not narrow:
        return []
    lanes = [""] if hub.lanes == 1 else [f"_{lane}" for lane in _LANES[: hub.lanes]]
    if halves:
        return [
            (f"{lane}_{part}", "uint") for lane in lanes for part in ("low", "high")
        ]
    scalar = HubType(hub.kind, 32) if narrow else hub.scalar
    return [(lane or "_bits", _SCALAR_NAMES[scalar]) for lane in lanes]


def _part_defaults(node, default, parts, evaluator):
    """The default of each part of ``node``; a part without one has none."""
    if default is None:
        return [None] * len(parts)
    hub = type_from_node(_type(node))
    lanes = [default] if hub.lanes == 1 else _lanes(default, hub, evaluator)
    if len(parts) == 1:
        return _lanes(default, hub, evaluator)
    if len(parts) == hub.lanes:
        return lanes
    halves = []
    for lane in lanes:
        value = _wide_value(lane, hub.scalar, evaluator) % (1 << 64)
        halves += [value & 0xFFFFFFFF, value >> 32]
    return [A.LiteralNode(half, A.PrimitiveType("uint")) for half in halves]


def _wide_value(node, hub, evaluator):
    """The value of a 64-bit default, whose literal may be too large for the ``int`` that its node names."""
    if isinstance(node, A.UnaryOpNode) and node.operator == "-":
        return -_wide_value(node.operand, hub, evaluator)
    if isinstance(node, A.LiteralNode) and type(node.value) is int:
        return node.value
    return _convert(evaluator.fold(node), hub).value


def _lanes(default, hub, evaluator):
    """The scalars that ``default`` gives the lanes of a constant of type ``hub``."""
    arguments = [default]
    if isinstance(default, A.ArrayLiteralNode):
        arguments = default.elements
    elif type_from_node(getattr(default, "constructor_type", None)) is not None or (
        isinstance(default, A.FunctionCallNode)
        and hub.lanes > 1
        and not evaluator.is_user_call(default)
    ):
        arguments = default.arguments
    if len(arguments) == 1:
        arguments = [clone(arguments[0]) for _lane in range(hub.lanes)]
    if len(arguments) != hub.lanes:
        raise _Unresolved("the lanes of the default are not listed")
    lanes = []
    for argument in arguments:
        try:
            lanes.append(_literal_of(argument, hub.scalar, evaluator))
        except _Unresolved:
            if hub.kind != "f":
                raise
            lanes.append(argument)
    return lanes


def _whole(hub, type_node, names, target):
    """The value of the split constant, from the constants ``names``."""
    reads = [A.IdentifierNode(name) for name in names]
    if target in _NO_64_BITS and hub.bits == 64:
        lanes = [
            A.BinaryOpNode(
                call("uint64", [low]),
                "|",
                A.BinaryOpNode(
                    call("uint64", [high]),
                    "<<",
                    A.LiteralNode(32, A.PrimitiveType("uint")),
                ),
            )
            for low, high in zip(reads[::2], reads[1::2])
        ]
        if hub.kind == "i":
            lanes = [call("int64", [lane]) for lane in lanes]
        reads = lanes
    elif hub.lanes > 1 and target in _ONLY_32_BITS and hub.bits < 32:
        reads = [call(_SCALAR_NAMES[hub.scalar], [read]) for read in reads]
    if hub.lanes == 1 and hub.bits == 64:
        return reads[0]
    return call(_constructor(type_node), reads)


# Constants that follow the host's ------------------------------------------------------------------------------------


def _followed(program):
    """The constants that follow one of the host's, as :func:`_followers` has them, and the types of all constants."""
    variables = [
        node
        for node in program.global_variables or []
        if isinstance(getattr(node, "name", None), str)
    ]
    names = {node.name for node in supplied_constants(program)}
    types = {
        node.name: type_from_node(_type(node))
        for node in [*variables, *(program.constants or [])]
    }
    return _followers(names, program, variables), names, types


def _check_sizes(program, target):
    """Refuse an array whose size only a function computes, such as ``float a[int(scale)]`` for a ``float`` constant."""
    followers, names, types = _followed(program)
    for _array, name in array_sizes_reading(program, names | set(followers)):
        read, pending = set(), {name}
        while pending:
            read |= pending
            pending = {
                other
                for follower in pending & set(followers)
                for other in identifier_names(followers[follower][1])
            } - read
        if any(types.get(other) and types[other].kind == "f" for other in read):
            raise SpecializationConstantError(
                f"an array is sized by '{name}', which follows a specialization constant that is a float; the target "
                "has no constant expression for that",
                target=target,
                constant_name=name,
                kind="array-size",
            )


def _compute_where_read(program, target, split):
    """Replace the reads of the constants that follow one of the host's and that ``target`` cannot declare.

    So are the reads of ``split``, whose lanes are constants.
    """
    followers, _names, types = _followed(program)
    # The size of an array and the label of a case are no places to compute something: only a declared constant can be
    # there, and the generators know which.
    declared_only = {
        name
        for places in (array_sizes_reading, case_labels_reading)
        for _node, name in places(program, set(followers) - set(split))
    }
    computable = {
        name: entry
        for name, entry in followers.items()
        if name not in declared_only and _constructor(entry[0])
    }
    computed = {name: computable[name] for name in split if name in computable}
    if target in _WGSL:
        # An override cannot read a variable, which a vector that follows the host's constants is.
        read = set().union(
            *(identifier_names(value) for _type_node, value in followers.values())
        )
        for name in read & set(computable):
            if types[name].lanes > 1:
                computed[name] = computable[name]
    found = target in _COMPUTED_TARGETS and bool(computable)
    while found:
        found = False
        for name, (type_node, value) in computable.items():
            if name not in computed and (
                identifier_names(value) & set(computed)
                or not _is_declared(types[name], value, types, target)
            ):
                computed[name] = (type_node, value)
                found = True
    if target in _GLSL:
        _declare_as_constants(program, set(followers) - set(computed))
    if not computed:
        return
    inliner = _LaneInliner(computed, types)
    inliner.run_program(program)
    for node in list(walk_nodes(program)):
        if isinstance(node, A.ArrayType) and isinstance(node.size, A.ASTNode):
            inliner.run_expression(node, "size")
    for node in [*(program.global_variables or []), *(program.constants or [])]:
        if (
            node.name not in computed
            and getattr(node, _value_field(node), None) is not None
        ):
            inliner.run_expression(node, _value_field(node))
    program.global_variables = [
        v for v in program.global_variables if getattr(v, "name", None) not in computed
    ]
    program.constants = [c for c in program.constants or [] if c.name not in computed]


def _declare_as_constants(program, names):
    """Declare the variables ``names`` as constants, which GLSL output turns into globals when it becomes SPIR-V.

    So are the constants that they read: GLSL output declares the constants before the variables.
    """
    if not names:
        return
    known = module_constant_names(program) | names
    values = {
        v.name: v.initial_value
        for v in program.global_variables or []
        if v.name in known and not declares_specialization_id(v)
    }
    names, pending = set(), names & set(values)
    while pending:
        names |= pending
        read = set().union(*(identifier_names(values[name]) for name in pending))
        pending = read & set(values) - names
    variables = [v for v in program.global_variables or [] if v.name in names]
    program.constants = [
        *(program.constants or []),
        *(
            A.ConstantNode(v.name, v.var_type, v.initial_value, attributes=v.attributes)
            for v in variables
        ),
    ]
    moved = {id(variable) for variable in variables}
    program.global_variables = [
        v for v in program.global_variables or [] if id(v) not in moved
    ]


def _is_declared(hub, value, types, target):
    """Whether ``target`` has module constants of the type ``hub`` that follow the host's as ``value`` does."""
    if hub is None:
        return False
    if target in _SPIRV:
        return _is_converted(_operation_type(value, types), hub, value)
    if hub.kind != "b":
        return hub.bits == 32
    # glslang loses the lane that a specialized ``bvec2`` gives a conditional, and slangc writes invalid SPIR-V.
    return hub.lanes == 1 or target in _WGSL


def _operation_type(node, types):
    """The type of ``node`` if OpSpecConstantOp has its operations in a shader, or ``None``.

    Those are the ones of integers and Booleans, selections, and conversions that keep a number an integer or a float
    (SPIR-V 1.6 section 2.9.1).
    """
    if isinstance(node, A.LiteralNode):
        return next(
            (hub for kind, hub in _LITERAL_TYPES if isinstance(node.value, kind)), None
        )
    if isinstance(node, A.IdentifierNode):
        return types.get(node.name)
    if isinstance(node, A.UnaryOpNode):
        operand = _operation_type(node.operand, types)
        if isinstance(node.operand, A.LiteralNode) or _is_whole(operand):
            return BOOL if node.operator == "!" else operand
    elif isinstance(node, A.BinaryOpNode):
        left = _operation_type(node.left, types)
        right = _operation_type(node.right, types)
        if _is_whole(left) and _is_whole(right):
            return (
                BOOL
                if node.operator in _BOOLEAN_OPERATORS
                else max(left, right, key=lambda hub: (hub.bits, hub.kind))
            )
    elif isinstance(node, A.TernaryOpNode):
        parts = [
            _operation_type(part, types)
            for part in (node.condition, node.true_expr, node.false_expr)
        ]
        return None if None in parts else parts[1]
    elif isinstance(node, A.FunctionCallNode):
        hub = type_from_name(call_name(node))
        if hub is not None and all(
            _is_converted(_operation_type(argument, types), hub, argument)
            for argument in node.arguments
        ):
            return hub
    return None


def _is_whole(hub):
    return hub is not None and hub.kind != "f" and hub.lanes == 1


def _is_converted(source, hub, value):
    """Whether OpSpecConstantOp converts ``value``, of the type ``source``, to the kind and width of ``hub``."""
    if source is None or hub.bits in (8, 16) or source.bits in (8, 16):
        return False
    if isinstance(value, A.LiteralNode):
        return True
    if (source.kind == "f") != (hub.kind == "f"):
        return False
    return source.kind != "u" or hub.bits <= source.bits


class _LaneInliner(_Inliner):
    """Writes ``v_y`` for ``v.y`` where ``v`` is ``vec2(v_x, v_y)``."""

    def __init__(self, followers, types):
        super().__init__(followers, None)
        self.types = types

    def _statement(self, owner, field, key, hidden, expanding):
        node = get_child(owner, field, key)
        if isinstance(node, A.MemberAccessNode):
            lane = self._lane(node, hidden, expanding)
            if lane is not None:
                set_child(owner, field, key, lane)
                return
        super()._statement(owner, field, key, hidden, expanding)

    def _lane(self, node, hidden, expanding):
        name = getattr(node.object_expr, "name", None)
        if (
            not isinstance(node.object_expr, A.IdentifierNode)
            or name not in self.followers
            or name in hidden
            or name in expanding
            or len(node.member) != 1
        ):
            return None
        value, hub = self.followers[name][1], self.types[name]
        index = max(_LANES.find(node.member), _COLORS.find(node.member))
        arguments = getattr(value, "arguments", None) or []
        if (
            not isinstance(value, A.FunctionCallNode)
            or type_from_name(call_name(value)) != hub
            or not 0 <= index < len(arguments) == hub.lanes
        ):
            return None
        holder = call(_SCALAR_NAMES[hub.scalar], [clone(arguments[index])])
        for slot in list(child_slots(holder)):
            self._statement(holder, *slot, set(), expanding | {name})
        lane = holder.arguments[0]
        if self.captured & identifier_names(lane):
            return None
        is_lane = _constructed_type(lane) == hub.scalar or (
            isinstance(lane, (A.IdentifierNode, A.LiteralNode))
            and _operation_type(lane, self.types) == hub.scalar
        )
        return lane if is_lane else holder


# Metal ---------------------------------------------------------------------------------------------------------------


def _keep_widths(program, supplied):
    """Let ``program`` read the 8-bit and 16-bit constants without a default through a converted one."""
    narrow = [
        node
        for node in supplied
        if getattr(node, _value_field(node)) is None and _is_narrow(_type(node))
    ]
    if not narrow:
        return 0
    taken = _declared_names(program)
    names = {node.name: _fresh_name(f"{node.name}_value", taken) for node in narrow}
    renamer = _Renamer(names)
    renamer.run_program(program)
    for node in [*(program.global_variables or []), *(program.constants or [])]:
        if getattr(node, _value_field(node), None) is not None:
            renamer.run_expression(node, _value_field(node))
    values = {
        node.name: A.VariableNode(
            names[node.name],
            _type(node),
            A.IdentifierNode(node.name),
            qualifiers=["constant"],
        )
        for node in narrow
    }
    variables = []
    for node in program.global_variables or []:
        variables.append(node)
        if getattr(node, "name", None) in values:
            variables.append(values[node.name])
    program.global_variables = variables
    return len(narrow)


def _is_narrow(type_node):
    hub = type_from_node(type_node)
    return hub is not None and hub.kind in "iu" and hub.bits < 32


class _Renamer(_Inliner):
    """Replaces the reads of constants by reads of others, but not where the program asks whether one is defined."""

    def __init__(self, names):
        super().__init__(names, None)

    def _statement(self, owner, field, key, hidden, expanding):
        node = get_child(owner, field, key)
        if isinstance(node, A.FunctionCallNode) and call_name(node) == DEFINED_QUERY:
            return
        super()._statement(owner, field, key, hidden, expanding)

    def _reads(self):
        return frozenset()

    def value(self, name, expanding=frozenset()):
        return A.IdentifierNode(self.followers[name])
