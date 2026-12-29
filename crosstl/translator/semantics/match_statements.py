"""``match`` statements and enumerations that carry data, for targets without either.

WGSL has integer constants and ``if``, and neither enumerations nor pattern matching. This pass runs before the other
rules, on the targets in :data:`TARGETS`. The ones in :data:`NATIVE_MATCHES` keep the matches of a program without such
an enumeration:

- An enumeration with data becomes a structure of the variant's number and the data of every variant::

      enum Shape { Circle(float), Rect { w: float, h: float } }
      struct Shape { int variant; float Circle_0; float Rect_w; float Rect_h; };

  and so does the enumeration inside a generic structure (``generic<T, E> struct Result { enum ... variant; }``),
  which stays generic. ``Shape::Circle(r)`` constructs that structure with zero in the members of other variants, and
  each variant's number is an ``int`` constant, ``Shape_Circle``.
- A ``match`` becomes ``if``/``else``. The names a pattern binds are declared in the branch, a guard is tested after
  them, and the last arm of a ``match`` whose arms cover every value has no condition. A ``match`` that is the value of
  a declaration, an assignment or a ``return`` assigns or returns the value of the chosen arm.

``Result::Ok(x)`` does not say what ``E`` is. The type comes from where the value goes: the function's result, the
declared variable, the assigned member, the parameter or the data of another variant. A construction whose type
arguments stay unknown is refused with :class:`MatchUnsupportedError`.
"""

from __future__ import annotations

import copy

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .bfloat16_values import BFLOAT16_WORD_TARGETS, mentions_bfloat16
from .declared_types import _nodes
from .hub_types import (
    HubType,
    TypeScope,
    arithmetic_result,
    element_type_node,
    iter_functions,
    iter_structs,
    type_from_node,
)
from .match_values import guard_changes_variable
from .rewrite import (
    child_slot_list,
    get_child,
    is_pure,
    pure_user_function_names,
    set_child,
)

__all__ = ["TARGETS", "MatchUnsupportedError", "lower_match_statements"]

# The targets whose generator writes a match over numbers and enumerators, but no enumeration with data in every place.
NATIVE_MATCHES = frozenset({"cuda", "hip", "mojo", "rust"})
TARGETS = NATIVE_MATCHES | {"opencl", "wgsl", "slang", "vulkan", "spirv"}
# The targets whose generator makes the concrete structures and functions of generic ones.
GENERIC_TARGETS = frozenset({"wgsl"})
# The targets without generic functions or structures, whose generator does not make the concrete ones either.
CONCRETE_TARGETS = frozenset({"opencl"})
# The targets whose generator does not find every structure that a generic function or a buffer names.
CONCRETE_STRUCTURE_TARGETS = frozenset({"cuda", "hip", "rust"})
# The targets without generic structures in the output, whose generator does not make the concrete ones either.
CONCRETE_ALWAYS_TARGETS = frozenset({"slang"})
# The targets whose generator names an instance after ``vec2`` in a generic function and after ``float2`` outside it,
# or does not find the instances that only the result of a generic function names. They write their own enumerations
# and matches, except where one carries an array.
CONCRETE_SIGNATURE_TARGETS = frozenset(
    {"directx", "gles", "metal", "opengl", "spirv", "vulkan", "wgsl"}
)
# The targets without pointers into buffers: :mod:`.memory_pointers` needs the types their functions point at.
CONCRETE_POINTER_TARGETS = frozenset({"slang", "spirv", "vulkan", "wgsl"})
# The targets that take no array size computed from the value parameters of a generic function.
NUMBER_EXTENT_TARGETS = (
    CONCRETE_TARGETS | CONCRETE_STRUCTURE_TARGETS | {"vulkan", "spirv"}
)
_OPTION_READS = frozenset({"is_Some", "is_None", "unwrap_Some"})


class MatchUnsupportedError(TranslationDiagnostic):
    """A ``match`` or an enumeration value this pass cannot lower."""

    def __init__(self, target, reason, node=None):
        self.source_location = getattr(node, "source_location", None)
        self.missing_capabilities = ()
        super().__init__(
            f"cannot lower {reason}",
            target=target,
            code=f"{CODE_PREFIX}{target}-match-unsupported",
        )


# Types ----------------------------------------------------------------------------------------------------------


def _payload_type(node):
    """The type of a variant's data, which the parser may keep as an identifier."""
    name = getattr(node, "name", node)
    if isinstance(node, (A.PrimitiveType, A.NamedType, A.IdentifierNode, str)):
        if name == "str":
            # A string has no value in a shader; only its variant can be told.
            return A.PrimitiveType("int")
        if not getattr(node, "generic_args", None):
            value = type_from_node(str(name))
            if value is not None and value.lanes == 1:
                return A.PrimitiveType(str(name))
    if isinstance(node, (A.IdentifierNode, str)):
        return A.NamedType(str(name))
    return copy.deepcopy(node)


def substitute_type(node, arguments):
    """A copy of the type ``node`` with the type parameters in ``arguments`` replaced."""
    if node is None or not arguments:
        return node
    if isinstance(node, (A.NamedType, A.PrimitiveType, A.GenericType)):
        if not getattr(node, "generic_args", None):
            return copy.deepcopy(arguments.get(node.name, node))
        return A.NamedType(
            node.name, [substitute_type(item, arguments) for item in node.generic_args]
        )
    result = copy.copy(node)
    for field in ("element_type", "pointee_type", "referenced_type"):
        if getattr(result, field, None) is not None:
            setattr(result, field, substitute_type(getattr(result, field), arguments))
    return result


def bind_type(parameter, argument, names, found):
    """Record in ``found`` the type parameters of ``names`` that make ``parameter`` the type ``argument``."""
    if parameter is None or argument is None:
        return
    if isinstance(parameter, A.ReferenceType):
        parameter = parameter.referenced_type
    pointee = _pointee(parameter)
    if pointee is not None:
        # A buffer or an array passed for a pointer points at its first element.
        bind_type(
            pointee, _pointee(argument) or element_type_node(argument), names, found
        )
        return
    arguments = getattr(parameter, "generic_args", None) or []
    name = getattr(parameter, "name", None)
    if name in names and not arguments:
        found.setdefault(name, argument)
        return
    if name is not None and name == getattr(argument, "name", None):
        for inner, given in zip(
            arguments, getattr(argument, "generic_args", None) or []
        ):
            bind_type(inner, given, names, found)
    elif isinstance(argument, A.ArrayType) and (name == "ptr" and len(arguments) == 1):
        # An array or a buffer passed to a pointer parameter decays to a pointer to its first element.
        bind_type(arguments[0], argument.element_type, names, found)
    elif type(parameter) is type(argument):
        for field in ("element_type", "pointee_type"):
            bind_type(
                getattr(parameter, field, None),
                getattr(argument, field, None),
                names,
                found,
            )


def _pointee(declared):
    """The type that the pointer type ``declared`` (``T*``, ``ptr<T>``) points at, or ``None``."""
    if isinstance(declared, A.PointerType):
        return declared.pointee_type
    if getattr(declared, "name", None) == "ptr":
        arguments = declared.generic_args or []
        return arguments[0] if len(arguments) == 1 else None
    return None


def _has_generic_pointer(function):
    """Whether a parameter of the generic ``function`` is a pointer."""
    return bool(getattr(function, "generic_params", None)) and any(
        _pointee(parameter.param_type) is not None
        for parameter in function.parameters or []
    )


def _names_open_structure(program):
    """Whether a generic function names a generic structure of its own type parameters, as in ``inout Stack<T> s``."""
    structs = {
        item.name
        for item in iter_structs(program)
        if getattr(item, "generic_params", None)
    }
    if not structs:
        return False
    for function in iter_functions(program):
        names = {item.name for item in getattr(function, "generic_params", None) or []}
        if names and any(
            isinstance(node, A.NamedType)
            and node.name in structs
            and any(
                getattr(item, "name", None) in names
                for argument in node.generic_args or []
                for item in _nodes(argument)
            )
            for node in _nodes(function)
        ):
            return True
    return False


def _has_array_data(program):
    """Whether a variant of an enumeration carries an array, which no function of C or HLSL takes by value."""
    enums = filter(None, map(_data_enum, iter_structs(program)))
    return any(
        isinstance(declared, A.ArrayType)
        for enum in enums
        for _name, _member, declared in enum.fields
    )


def _has_generic_structures(program):
    return any(getattr(item, "generic_params", None) for item in iter_structs(program))


def spelling(node):
    """The CrossGL spelling of the type ``node``, or of a number in place of one."""
    if isinstance(node, A.LiteralNode):
        return str(node.value).lower()
    if isinstance(node, A.VectorType):
        return f"vec{node.size}<{spelling(node.element_type)}>"
    if isinstance(node, A.ArrayType):
        size = getattr(node.size, "value", node.size)
        return f"{spelling(node.element_type)}[{'' if size is None else size}]"
    arguments = getattr(node, "generic_args", None)
    if arguments:
        return f"{node.name}<{', '.join(map(spelling, arguments))}>"
    return str(getattr(node, "name", node))


def _type_of_value(value: HubType | None):
    if value is None:
        return None
    if value.kind == "b":
        scalar = "bool"
    else:
        prefix = {"i": "int", "u": "uint", "f": "float"}[value.kind]
        wide = {16: {"f": "half"}.get(value.kind, f"{prefix}16_t"), 32: prefix}
        scalar = wide.get(value.bits, "double" if value.kind == "f" else None)
    if scalar is None:
        return None
    element = A.PrimitiveType(scalar)
    return element if value.lanes == 1 else A.VectorType(element, value.lanes)


# Enumerations ---------------------------------------------------------------------------------------------------


class _Variant:
    def __init__(self, enum, index, node):
        self.enum, self.index, self.name = enum, index, node.name
        self.fields = []
        self.strings = set()
        for position, item in enumerate(
            getattr(node, "fields", None) or getattr(node, "data", None) or []
        ):
            named = isinstance(item, (tuple, list))
            source, declared = item if named else (str(position), item)
            if getattr(declared, "name", declared) == "str":
                self.strings.add(f"{node.name}_{source}")
            self.fields.append(
                (source, f"{node.name}_{source}", _payload_type(declared))
            )
        value = getattr(node, "value", None)
        self.number = value if value is not None else index


class _Enum:
    """An enumeration that becomes a structure; ``parameters`` are the type parameters of the one around it."""

    def __init__(self, name, node, parameters):
        self.name, self.parameters = name, parameters
        self.variants = {
            variant.name: _Variant(self, index, variant)
            for index, variant in enumerate(node.variants or [])
        }
        self.fields = [
            field for variant in self.variants.values() for field in variant.fields
        ]

    def structure(self, source):
        members = [A.StructMemberNode("variant", A.PrimitiveType("int"))]
        members += [
            A.StructMemberNode(member, copy.deepcopy(declared))
            for _name, member, declared in self.fields
        ]
        result = A.StructNode(
            self.name, members, generic_params=getattr(source, "generic_params", None)
        )
        result.source_location = getattr(source, "source_location", None)
        return result

    def constants(self):
        integer = A.PrimitiveType("int")
        for variant in self.variants.values():
            number = variant.number
            if isinstance(number, int):
                number = A.LiteralNode(number, integer)
            yield A.ConstantNode(f"{self.name}_{variant.name}", integer, number)


def _has_data(node):
    return any(
        getattr(variant, "fields", None) or getattr(variant, "data", None)
        for variant in node.variants or []
    )


def _data_enum(node):
    """The enumeration ``node`` stands for when it needs a structure, else None."""
    parameters = [item.name for item in getattr(node, "generic_params", None) or []]
    if isinstance(node, A.EnumNode):
        return _Enum(node.name, node, parameters) if _has_data(node) else None
    if not isinstance(node, A.StructNode):
        return None
    members = list(node.members or [])
    inner = [member for member in members if isinstance(member, A.EnumNode)]
    if len(inner) != 1 or len(members) != 2:
        return None
    other = members[1 - members.index(inner[0])]
    if getattr(getattr(other, "member_type", None), "name", None) != inner[0].name:
        return None
    return _Enum(node.name, inner[0], parameters)


# Lowering -------------------------------------------------------------------------------------------------------


class _Return:
    """The value of a ``match`` is the function's result."""

    def __init__(self, declared):
        self.declared = declared

    def store(self, value):
        return A.ReturnNode(value)


class _Assign:
    """The value of a ``match`` is assigned to ``target``."""

    def __init__(self, target, declared):
        self.target, self.declared = target, declared

    def store(self, value):
        return A.AssignmentNode(copy.deepcopy(self.target), value)


class Lowering:
    def __init__(self, program, target, declared, enums, plain):
        self.program, self.target = program, target
        self.enums, self.plain = enums, plain
        self.structs = {
            item.name: item
            for structs in declared
            for item in structs
            if isinstance(item, A.StructNode)
        }
        self.functions = {}
        for function in iter_functions(program):
            self.functions.setdefault(function.name, []).append(function)
        self.pure = pure_user_function_names(iter_functions(program))
        self.scope = TypeScope(program)
        for item in program.constants or []:
            self.scope.declare(item.name, item.const_type)
        self.declare_module(program.global_variables, program.cbuffers)
        self.result = None
        self.parameters = frozenset()
        self.count = 0
        # The type of each constructed value, by the identity of its node, which is kept.
        self.built = {}

    def declare_module(self, variables, cbuffers):
        for item in variables or []:
            if getattr(item, "name", None) is not None:
                self.scope.declare(item.name, item.var_type)
                self.scope.declare_block_members(item)
        for cbuffer in cbuffers or []:
            self.scope.declare_cbuffer(cbuffer)

    def run_program(self):
        for function in self.program.functions or []:
            self.run(function)
        for stage in (self.program.stages or {}).values():
            self.scope.push()
            self.declare_module(
                getattr(stage, "local_variables", None),
                getattr(stage, "local_cbuffers", None),
            )
            for function in getattr(stage, "local_functions", None) or []:
                self.run(function)
            if getattr(stage, "entry_point", None) is not None:
                self.run(stage.entry_point)
            self.scope.pop()

    def refuse(self, reason, node=None):
        raise MatchUnsupportedError(self.target, reason, node)

    def temporary(self, role):
        name = f"_crosstl_match_{role}_{self.count}"
        self.count += 1
        return name

    def run(self, function):
        if getattr(function, "body", None) is None:
            return
        self.scope.push()
        for parameter in function.parameters or []:
            self.scope.declare(parameter.name, parameter.param_type)
        self.result = function.return_type
        self.parameters = {
            item.name for item in getattr(function, "generic_params", None) or []
        }
        sink = None
        if getattr(self.result, "name", self.result) not in (None, "void"):
            sink = _Return(self.result)
        body = function.body
        if isinstance(body, list):
            function.body = self.statements(body, sink)
        else:
            self.statement(body, sink)
        self.scope.pop()

    # Types of expressions

    def type_of(self, expr):
        if isinstance(expr, A.IdentifierNode) and "::" in expr.name:
            enum_name = expr.name.rsplit("::", 1)[0]
            enum = self.enums.get(enum_name)
            known = enum_name in self.plain or (
                enum is not None and not enum.parameters
            )
            return A.NamedType(enum_name) if known else None
        if isinstance(expr, A.MemberAccessNode):
            declared = self.member_type(self.type_of(expr.object_expr), expr.member)
            if declared is not None:
                return declared
        elif isinstance(expr, A.ConstructorNode):
            declared = expr.constructor_type
            if "::" not in str(getattr(declared, "name", "")):
                return declared
            return self.type_of(A.IdentifierNode(declared.name))
        elif isinstance(expr, A.FunctionCallNode):
            if id(expr) in self.built:
                return self.built[id(expr)][1]
            name = str(getattr(expr.function, "name", ""))
            if "::" in name:
                return self.type_of(A.IdentifierNode(name))
            if name in self.structs:
                return A.NamedType(name)
            declared = self.call_type(name, expr.arguments)
            if declared is not None:
                return declared
        elif isinstance(expr, (A.IdentifierNode, A.ArrayAccessNode)):
            declared = self.scope.node_type(expr)
            if declared is not None:
                return declared
        elif isinstance(expr, A.UnaryOpNode) and expr.operator in ("&", "*"):
            operand = self.type_of(expr.operand)
            if operand is not None and expr.operator == "&":
                return A.PointerType(operand)
            return _pointee(operand) or element_type_node(operand)
        elif isinstance(expr, A.BinaryOpNode) and expr.operator in ("+", "-", "*", "/"):
            # Arithmetic on members of a generic structure, or on values of a type parameter's type.
            operands = [self.type_of(expr.left), self.type_of(expr.right)]
            for declared in operands:
                pointee = _pointee(declared) or element_type_node(declared)
                if pointee is not None:
                    return A.PointerType(pointee)
                if getattr(declared, "name", None) in self.parameters:
                    return declared
            inferred = self.scope.infer(expr) or arithmetic_result(
                *map(type_from_node, operands)
            )
            return _type_of_value(inferred)
        return _type_of_value(self.scope.infer(expr))

    def callee(self, name, arguments):
        base = name.split("<", 1)[0]
        found = [
            function
            for function in self.functions.get(base, [])
            if len(function.parameters or []) == len(arguments)
        ]
        return found[0] if len(found) == 1 else None

    def call_type(self, name, arguments):
        function = self.callee(name, arguments)
        if function is None:
            return None
        names = [item.name for item in getattr(function, "generic_params", None) or []]
        bound = {}
        for parameter, argument in zip(function.parameters, arguments):
            if names:
                bind_type(parameter.param_type, self.type_of(argument), names, bound)
        if name.endswith(">") and "," not in name and len(names) == 1:
            bound = {names[0]: _payload_type(name[name.index("<") + 1 : -1])}
        return substitute_type(function.return_type, bound)

    def member_type(self, declared, member):
        if isinstance(declared, A.ReferenceType):
            declared = declared.referenced_type
        struct = self.structs.get(getattr(declared, "name", None))
        if struct is None:
            return None
        names = [item.name for item in getattr(struct, "generic_params", None) or []]
        bound = dict(zip(names, getattr(declared, "generic_args", None) or []))
        for item in struct.members or []:
            if getattr(item, "name", None) == member:
                return substitute_type(getattr(item, "member_type", None), bound)
        return None

    # Values

    def variant(self, path):
        enum_name, _, name = str(path).rpartition("::")
        enum = self.enums.get(enum_name)
        return None if enum is None else enum.variants.get(name)

    def value(self, expr, expected=None):
        """``expr`` with the enumeration values in it constructed; ``expected`` is the type it is used as."""
        if expr is None or not isinstance(expr, A.ASTNode):
            return expr
        if isinstance(expr, A.MatchNode):
            self.refuse("a match inside a larger expression", expr)
        if isinstance(expr, A.IdentifierNode):
            variant = self.variant(expr.name)
            return (
                expr if variant is None else self.construct(variant, [], expected, expr)
            )
        if isinstance(expr, A.FunctionCallNode):
            name = str(getattr(expr.function, "name", ""))
            variant = self.variant(name)
            if variant is not None:
                return self.construct(variant, expr.arguments, expected, expr)
            if (
                name in _OPTION_READS
                and "Option" in self.enums
                and len(expr.arguments) == 1
            ):
                return self.option_read(name, self.value(expr.arguments[0]))
            function = self.callee(name, expr.arguments)
            declared = [None] * len(expr.arguments)
            if function is not None:
                names = [
                    item.name
                    for item in getattr(function, "generic_params", None) or []
                ]
                declared = [item.param_type for item in function.parameters]
                if names:
                    declared = [None] * len(declared)
            elif name in self.structs:
                declared = [
                    self.member_type(A.NamedType(name), member.name)
                    for member in self.structs[name].members
                ]
                declared += [None] * len(expr.arguments)
            for index, argument in enumerate(expr.arguments):
                expr.arguments[index] = self.value(argument, declared[index])
            expr.args = expr.arguments
            return expr
        if isinstance(expr, A.ConstructorNode):
            return self.constructor(expr, expected)
        if isinstance(expr, A.BinaryOpNode) and expr.operator in ("==", "!="):
            for unit, other in ((expr.left, expr.right), (expr.right, expr.left)):
                variant = self.variant(getattr(unit, "name", ""))
                if variant is not None:
                    tag = A.MemberAccessNode(self.value(other), "variant")
                    return A.BinaryOpNode(tag, expr.operator, self.number(variant))
        if isinstance(expr, A.AssignmentNode):
            set_child(expr, "target", None, self.value(expr.target))
            wanted = self.type_of(expr.target)
            set_child(expr, "value", None, self.value(expr.value, wanted))
            return expr
        for field, key in child_slot_list(expr):
            child = get_child(expr, field, key)
            branch = isinstance(expr, A.TernaryOpNode) and field != "condition"
            replacement = self.value(child, expected if branch else None)
            if replacement is not child:
                set_child(expr, field, key, replacement)
        return expr

    def option_read(self, name, option):
        """``is_Some(o)``, ``is_None(o)`` or ``unwrap_Some(o)`` of the built-in ``Option``."""
        if name == "unwrap_Some":
            return A.MemberAccessNode(option, "Some_0")
        variant = self.variant("Option::" + name[len("is_") :])
        return A.BinaryOpNode(
            A.MemberAccessNode(option, "variant"), "==", self.number(variant)
        )

    def constructor(self, expr, expected):
        declared = expr.constructor_type
        named = getattr(expr, "named_arguments", None) or {}
        variant = self.variant(getattr(declared, "name", ""))
        if variant is not None:
            if not named:
                return self.construct(variant, expr.arguments, expected, expr)
            by_name = {**named}
            sources = [source for source, _member, _type in variant.fields]
            if set(by_name) != set(sources):
                self.refuse(
                    f"'{declared.name}' without exactly its members "
                    f"{', '.join(sources) or '(none)'}",
                    expr,
                )
            return self.construct(
                variant, [by_name[source] for source in sources], expected, expr
            )
        name = getattr(declared, "name", None)
        generic = getattr(self.structs.get(name), "generic_params", None)
        if generic and not getattr(declared, "generic_args", None):
            declared = expr.constructor_type = (
                self.instance(name, [item.name for item in generic], named, expected)
                or declared
            )
        for key, value in named.items():
            named[key] = self.value(value, self.member_type(declared, key))
        members = getattr(self.structs.get(name), "members", None) or []
        for index, value in enumerate(expr.arguments or []):
            wanted = None
            if index < len(members):
                wanted = self.member_type(declared, members[index].name)
            expr.arguments[index] = self.value(value, wanted)
        return expr

    def instance(self, name, parameters, named, expected):
        """The type of the generic structure ``name`` with the members ``named``, or None when it is not certain."""
        if getattr(expected, "name", None) == name and expected.generic_args:
            return copy.deepcopy(expected)
        bound = {}
        for member in self.structs[name].members:
            if member.name in named:
                bind_type(
                    member.member_type,
                    self.type_of(named[member.name]),
                    parameters,
                    bound,
                )
        if set(bound) != set(parameters):
            return None
        return A.NamedType(name, [copy.deepcopy(bound[item]) for item in parameters])

    def zero(self, declared):
        """The value of the members that belong to other variants."""
        return A.ConstructorNode(declared, [])

    def number(self, variant):
        return A.IdentifierNode(f"{variant.enum.name}_{variant.name}")

    def construct(self, variant, arguments, expected, node):
        enum = variant.enum
        if len(arguments) != len(variant.fields):
            self.refuse(
                f"'{enum.name}::{variant.name}' with {len(arguments)} values; it "
                f"carries {len(variant.fields)}",
                node,
            )
        if variant.strings:
            self.refuse(f"'{enum.name}::{variant.name}', which carries a string", node)
        bound = {}
        if getattr(expected, "name", None) == enum.name:
            bound = dict(zip(enum.parameters, expected.generic_args or []))
        for (_name, _member, declared), argument in zip(variant.fields, arguments):
            if len(bound) < len(enum.parameters):
                bind_type(declared, self.type_of(argument), enum.parameters, bound)
        missing = [name for name in enum.parameters if name not in bound]
        if missing:
            self.refuse(
                f"'{enum.name}::{variant.name}' where the type "
                f"argument{'s' if len(missing) > 1 else ''} {', '.join(missing)} cannot be told from its use",
                node,
            )
        given = {
            member: self.value(argument, substitute_type(declared, bound))
            for (_name, member, declared), argument in zip(variant.fields, arguments)
        }
        values = [self.number(variant)]
        for _name, member, declared in enum.fields:
            if member in given:
                values.append(given[member])
            else:
                values.append(
                    self.zero(substitute_type(copy.deepcopy(declared), bound))
                )
        built = A.NamedType(enum.name, [bound[item] for item in enum.parameters])
        result = A.ConstructorNode(copy.deepcopy(built), values)
        self.built[id(result)] = result, built
        result.source_location = getattr(node, "source_location", None)
        return result

    # Statements

    def statements(self, items, sink):
        lowered = []
        for index, item in enumerate(items):
            last = index == len(items) - 1
            lowered.extend(self.statement(item, sink if last else None))
        return lowered

    def block(self, body, sink):
        """``body``, a statement or a block, as a block."""
        self.scope.push()
        items = body.statements if isinstance(body, A.BlockNode) else [body]
        result = A.BlockNode(self.statements(list(items), sink))
        self.scope.pop()
        return result

    def statement(self, node, sink):
        """The statements that replace ``node``. ``sink`` takes the value of a final expression."""
        if isinstance(node, A.BlockNode):
            self.scope.push()
            node.statements = self.statements(list(node.statements or []), sink)
            self.scope.pop()
            return [node]
        if isinstance(node, A.MatchNode):
            return self.match(node, sink)
        if isinstance(node, A.ExpressionStatementNode):
            if isinstance(node.expression, A.MatchNode):
                return self.match(node.expression, sink)
            if isinstance(node.expression, A.AssignmentNode):
                return self.assignment(node, node.expression)
            if sink is not None and getattr(node, "is_tail_expression", False):
                return [sink.store(self.value(node.expression, sink.declared))]
            node.expression = self.value(node.expression)
            return [node]
        if isinstance(node, A.AssignmentNode):
            return self.assignment(node, node)
        if isinstance(node, A.VariableNode):
            return self.declaration(node)
        if isinstance(node, A.ReturnNode):
            if isinstance(node.value, A.MatchNode):
                return self.match(node.value, _Return(self.result))
            node.value = self.value(node.value, self.result)
            return [node]
        if isinstance(node, A.IfNode):
            set_child(node, "condition", None, self.value(node.condition))
            node.if_condition = node.condition
            for field, alias in (
                ("then_branch", "if_body"),
                ("else_branch", "else_body"),
            ):
                branch = getattr(node, field, None)
                if branch is not None:
                    lowered = self.statement(branch, sink)
                    lowered = lowered[0] if len(lowered) == 1 else A.BlockNode(lowered)
                    setattr(node, field, lowered)
                    setattr(node, alias, lowered)
            return [node]
        return [self.other(node)]

    def other(self, node):
        """A loop, ``switch`` or another statement: its expressions and bodies in place."""
        self.scope.push()
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if isinstance(child, A.VariableNode):
                lowered = self.declaration(child)
                if len(lowered) != 1:
                    self.refuse("a match in the head of a loop", child)
                replacement = lowered[0]
            elif isinstance(child, (A.StatementNode, A.BlockNode)):
                lowered = self.statement(child, None)
                replacement = lowered[0] if len(lowered) == 1 else A.BlockNode(lowered)
            elif isinstance(child, (A.CaseNode, list)) or isinstance(node, A.CaseNode):
                replacement = (
                    self.other(child) if isinstance(child, A.ASTNode) else child
                )
            else:
                replacement = self.value(child)
            if replacement is not child:
                set_child(node, field, key, replacement)
        self.scope.pop()
        return node

    def assignment(self, statement, node):
        if not isinstance(node.value, A.MatchNode):
            self.value(node)
            return [statement]
        if node.operator != "=":
            self.refuse(f"a match as the value of '{node.operator}'", node)
        target = self.value(node.target)
        return self.match(node.value, _Assign(target, self.type_of(target)))

    def is_generic_instance(self, declared):
        """Whether ``declared`` is a structure with type arguments, such as ``Result<float, int>``."""
        return bool(getattr(declared, "generic_args", None)) and (
            getattr(declared, "name", None) in self.structs
        )

    def declaration(self, node):
        value = node.initial_value
        if not isinstance(value, A.MatchNode):
            if value is not None:
                declared = (
                    node.var_type if node.var_type is not None else self.type_of(value)
                )
                node.initial_value = self.value(value, declared)
                if node.var_type is None:
                    # The value may name its type arguments only now.
                    declared = self.type_of(node.initial_value) or declared
                    if self.is_generic_instance(declared):
                        # Only this pass knows the result of a function it made concrete.
                        node.var_type = node.vtype = copy.deepcopy(declared)
                self.scope.declare(node.name, declared)
            else:
                self.scope.declare(node.name, node.var_type)
            return [node]
        declared = (
            node.var_type if node.var_type is not None else self.match_type(value)
        )
        if declared is None:
            self.refuse(
                f"the match that initializes '{node.name}': its type is unknown", node
            )
        # The arms may read an outer variable of this name.
        reads = any(getattr(item, "name", None) == node.name for item in value.walk())
        name = self.temporary("value") if reads else node.name
        holder = copy.copy(node)
        holder.name, holder.initial_value, holder.is_mutable = name, None, True
        holder.var_type = holder.vtype = copy.deepcopy(declared)
        lowered = [
            holder,
            *self.match(value, _Assign(A.IdentifierNode(name), declared)),
        ]
        if reads:
            node.initial_value = A.IdentifierNode(name)
            node.var_type = node.vtype = copy.deepcopy(declared)
            lowered.append(node)
        self.scope.declare(node.name, declared)
        return lowered

    def match_type(self, node):
        """The type of the first arm whose value has a known one."""
        subject = self.type_of(node.expression)
        for arm in node.arms or []:
            self.scope.push()
            for name, _path, declared in self.pattern(
                arm.pattern, A.IdentifierNode("_"), subject
            )[1]:
                self.scope.declare(name, declared)
            items = getattr(arm.body, "statements", None) or [arm.body]
            for item in items[:-1]:
                if isinstance(item, A.VariableNode):
                    known = item.var_type
                    if known is None and item.initial_value is not None:
                        known = self.type_of(item.initial_value)
                    self.scope.declare(item.name, known)
            tail = items[-1]
            found = None
            if isinstance(tail, A.MatchNode):
                found = self.match_type(tail)
            elif isinstance(tail, A.ExpressionStatementNode):
                found = self.type_of(tail.expression)
            self.scope.pop()
            if found is not None:
                return found
        return None

    # Patterns

    def match(self, node, sink):
        subject_type = self.type_of(node.expression)
        subject = self.value(node.expression)
        before = []
        place = subject
        while isinstance(place, A.MemberAccessNode):
            place = place.object_expr
        # A pattern may bind the name of the subject.
        bound = {
            item.name
            for arm in node.arms or []
            for item in arm.pattern.walk()
            if isinstance(item, A.IdentifierPatternNode)
        }
        # A function that a guard calls can change the variable that the match goes over.
        held = any(
            arm.guard and not is_pure(arm.guard, self.pure) for arm in node.arms or []
        )
        if held or not isinstance(place, A.IdentifierNode) or place.name in bound:
            name = self.temporary("subject")
            before.append(A.VariableNode(name, copy.deepcopy(subject_type), subject))
            subject = A.IdentifierNode(name)
            self.scope.declare(name, subject_type)
        lowered = self.arms(list(node.arms or []), subject, subject_type, sink)
        if before:
            return [A.BlockNode([*before, *lowered])]
        return lowered

    def arms(self, arms, subject, subject_type, sink, covered=frozenset()):
        if not arms:
            return []
        arm, rest = arms[0], arms[1:]
        condition, bindings = self.pattern(arm.pattern, subject, subject_type)
        if arm.guard is None:
            path = self.whole_variant(arm.pattern)
            covered = covered if path is None else covered | {path}
            if self.is_everything(covered, subject_type):
                # Every other value was taken by the arms before.
                condition = None
            elif sink is not None and not rest:
                if isinstance(arm.pattern, A.LiteralPatternNode):
                    self.refuse(
                        "a match value without an arm for every value, such as a last arm '_'",
                        arm.pattern,
                    )
                # A match with a value has one for every value of its subject.
                condition = None
        self.scope.push()
        body = [
            A.VariableNode(
                name,
                copy.deepcopy(declared),
                path,
                is_mutable=self.is_written(arm.body, name),
            )
            for name, path, declared in bindings
        ]
        for name, _path, declared in bindings:
            self.scope.declare(name, declared)
        if arm.guard is not None:
            if guard_changes_variable(
                arm.guard, {name for name, _path, _type in bindings}, self.pure
            ):
                self.refuse("a guard that changes a variable", arm.guard)
            # The guard decides whether the next arm is tried, so it is part of the condition and reads the members
            # themselves: the names are only declared in the branch.
            guard = _replace_names(
                self.value(arm.guard), {name: path for name, path, _type in bindings}
            )
            condition = _both(condition, guard)
        body += self.block(arm.body, sink).statements
        self.scope.pop()
        if condition is None:
            return [A.BlockNode(body)] if bindings or len(body) != 1 else body
        others = self.arms(rest, subject, subject_type, sink, covered)
        return [_choice(condition, A.BlockNode(body), others)]

    @staticmethod
    def is_written(body, name):
        def root(target):
            while not isinstance(target, A.IdentifierNode):
                target = next(
                    (
                        getattr(target, field)
                        for field in ("object_expr", "array_expr", "vector_expr")
                        if getattr(target, field, None) is not None
                    ),
                    None,
                )
                if target is None:
                    return None
            return target.name

        return any(
            (isinstance(node, A.AssignmentNode) and root(node.target) == name)
            or (
                isinstance(node, A.UnaryOpNode)
                and node.operator in ("++", "--")
                and root(node.operand) == name
            )
            for node in body.walk()
        )

    @staticmethod
    def whole_variant(pattern):
        """What ``pattern`` matches in full: a variant's path, a ``bool`` or None."""
        if isinstance(pattern, A.LiteralPatternNode):
            value = pattern.literal.value
            return str(value) if isinstance(value, bool) else None
        if isinstance(pattern, A.IdentifierPatternNode):
            return pattern.name if "::" in pattern.name else None
        if isinstance(pattern, A.ConstructorPatternNode):
            parts = pattern.arguments or []
        elif isinstance(pattern, A.StructPatternNode):
            parts = list((pattern.field_patterns or {}).values())
        else:
            return None
        free = all(
            isinstance(part, A.WildcardPatternNode)
            or (isinstance(part, A.IdentifierPatternNode) and "::" not in part.name)
            for part in parts
        )
        return pattern.type_name if free and "::" in pattern.type_name else None

    def is_everything(self, whole, subject_type):
        if {"True", "False"} <= whole:
            return True
        name = getattr(subject_type, "name", None)
        enum = self.enums.get(name)
        variants = enum.variants if enum is not None else self.plain.get(name)
        return bool(variants) and {f"{name}::{item}" for item in variants} <= whole

    def pattern(self, pattern, path, declared):
        """``(condition or None, [(name, path, type)])`` of ``pattern`` on the value at ``path``."""
        if isinstance(pattern, A.WildcardPatternNode):
            return None, []
        if isinstance(pattern, A.LiteralPatternNode):
            literal = copy.deepcopy(pattern.literal)
            return A.BinaryOpNode(copy.deepcopy(path), "==", literal), []
        if isinstance(pattern, A.IdentifierPatternNode):
            if "::" in pattern.name:
                return self.tag(pattern.name, path, pattern), []
            return None, [(pattern.name, copy.deepcopy(path), declared)]
        if isinstance(pattern, A.ConstructorPatternNode):
            variant = self.variant(pattern.type_name)
            if variant is None or len(pattern.arguments) != len(variant.fields):
                self.refuse(f"the pattern '{pattern.type_name}(...)'", pattern)
            parts = [
                (member, item)
                for (_name, member, _type), item in zip(
                    variant.fields, pattern.arguments
                )
            ]
        elif isinstance(pattern, A.StructPatternNode):
            variant = self.variant(pattern.type_name)
            members = {}
            if variant is not None:
                members = {name: member for name, member, _type in variant.fields}
            elif pattern.type_name in self.structs:
                members = {
                    item.name: item.name
                    for item in self.structs[pattern.type_name].members
                }
            parts = []
            for name, item in (pattern.field_patterns or {}).items():
                if name not in members:
                    self.refuse(
                        f"the pattern '{pattern.type_name} {{ {name} }}'; the type has "
                        "no such member",
                        pattern,
                    )
                parts.append((members[name], item))
        else:
            self.refuse("a pattern of this form", pattern)
        condition = None
        if variant is not None:
            condition = self.tag(pattern.type_name, path, pattern)
        bindings = []
        for member, item in parts:
            tested, bound = self.pattern(
                item,
                A.MemberAccessNode(copy.deepcopy(path), member),
                self.member_type(declared, member),
            )
            condition = _both(condition, tested)
            bindings += bound
        return condition, bindings

    def tag(self, name, path, node):
        variant = self.variant(name)
        if variant is not None:
            tag = A.MemberAccessNode(copy.deepcopy(path), "variant")
            return A.BinaryOpNode(tag, "==", self.number(variant))
        enum_name, _, plain = name.rpartition("::")
        if plain not in self.plain.get(enum_name, ()):
            self.refuse(f"the pattern '{name}'", node)
        return A.BinaryOpNode(copy.deepcopy(path), "==", A.IdentifierNode(name))


def _both(first, second):
    if first is None or second is None:
        return second if first is None else first
    return A.BinaryOpNode(first, "&&", second)


def _replace_names(expr, paths):
    """``expr`` with every name in ``paths`` replaced by a copy of its path."""
    if isinstance(expr, A.IdentifierNode):
        return copy.deepcopy(paths.get(expr.name, expr))
    for field, key in child_slot_list(expr):
        if not (isinstance(expr, A.FunctionCallNode) and field in ("function", "name")):
            child = get_child(expr, field, key)
            if isinstance(child, A.ASTNode):
                set_child(expr, field, key, _replace_names(child, paths))
    return expr


def _choice(condition, chosen, others):
    otherwise = None
    if len(others) == 1 and isinstance(others[0], (A.IfNode, A.BlockNode)):
        otherwise = others[0]
    elif others:
        otherwise = A.BlockNode(others)
    return A.IfNode(condition, chosen, otherwise)


def lower_match_statements(program, target) -> None:
    """Write ``match`` as ``if``/``else`` and enumerations with data as structures, for :data:`TARGETS`."""
    structures = (
        target in CONCRETE_ALWAYS_TARGETS and _has_generic_structures(program)
    ) or (
        target in CONCRETE_SIGNATURE_TARGETS
        and (_names_open_structure(program) or _has_array_data(program))
    )
    if target not in TARGETS and not structures:
        return
    _declare_builtin_option(program, target)
    enums, plain = {}, {}
    declared = [program.structs or []]
    for stage in (program.stages or {}).values():
        declared.append(getattr(stage, "local_structs", None) or [])
    for structs in declared:
        for index, node in enumerate(structs):
            enum = _data_enum(node)
            if enum is not None:
                enums[enum.name] = enum
                structs[index] = enum.structure(node)
            elif isinstance(node, A.EnumNode):
                plain[node.name] = {variant.name for variant in node.variants or []}
    # Words of bfloat16 values take no type argument: ``x * y`` of a ``T`` would multiply integers. WGSL and Slang
    # output, which holds them in a ``float``, would not round the product.
    words = (
        target in BFLOAT16_WORD_TARGETS | {"slang", "wgsl"}
        and any(
            getattr(item, "generic_params", None) for item in iter_functions(program)
        )
        and mentions_bfloat16(program)
    )
    generic = (
        words
        or structures
        or (target in NUMBER_EXTENT_TARGETS and _sizes_generic_arrays(program, target))
        or (target == "rust" and any(map(_mixes_operands, iter_functions(program))))
        or target in CONCRETE_STRUCTURE_TARGETS
        and any(
            getattr(node, "generic_params", None)
            for structs in declared
            for node in structs
            if isinstance(node, A.StructNode)
        )
    ) or (
        target in CONCRETE_TARGETS
        and any(
            getattr(node, "generic_params", None)
            for node in (*iter_functions(program), *(program.structs or []))
        )
    )
    pointers = target in CONCRETE_POINTER_TARGETS and any(
        map(_has_generic_pointer, iter_functions(program))
    )
    generic = generic or pointers
    if not enums and not generic and target in NATIVE_MATCHES:
        return
    if not (enums or generic) and not any(
        isinstance(node, A.MatchNode)
        for function in iter_functions(program)
        if getattr(function, "body", None) is not None
        for node in _walk_body(function.body)
    ):
        return
    lowering = Lowering
    if pointers or words or structures or target not in GENERIC_TARGETS:
        from .concrete_generics import ConcreteLowering as lowering
    lowering(program, target, declared, enums, plain).run_program()
    program.constants = [
        *(constant for enum in enums.values() for constant in enum.constants()),
        *(program.constants or []),
    ]


_ARITHMETIC = frozenset({"+", "-", "*", "/", "%"})


def _mixes_operands(function):
    """Whether ``function`` computes with a value of its type parameter and one of a number type, as in ``x * t``.

    A Rust function would need a bound such as ``Mul<f32>`` for each operator, which its number types do not meet.
    """
    names = {item.name for item in getattr(function, "generic_params", None) or []}
    if not names or getattr(function, "body", None) is None:
        return False
    types = {item.name: item.param_type for item in function.parameters or []}
    nodes = list(_walk_body(function.body))
    types.update(
        (node.name, node.var_type) for node in nodes if isinstance(node, A.VariableNode)
    )

    def kind(node):
        if isinstance(node, A.UnaryOpNode):
            return kind(node.operand)
        if isinstance(node, A.BinaryOpNode) and node.operator in _ARITHMETIC:
            return max(kind(node.left), kind(node.right))
        if not isinstance(node, A.IdentifierNode):
            return 0
        vtype = types.get(node.name)
        if isinstance(vtype, A.PrimitiveType):
            return 2 if vtype.name in names else 1
        return 2 if getattr(vtype, "name", None) in names else 0

    return any(
        {kind(node.left), kind(node.right)} == {1, 2}
        for node in nodes
        if isinstance(node, A.BinaryOpNode) and node.operator in _ARITHMETIC
    )


def _sizes_generic_arrays(program, target):
    """Whether a generic function sizes an array by its parameters in a form ``target`` does not take.

    Each target in :data:`NUMBER_EXTENT_TARGETS` refuses ``float s[n + 1]``, and Rust ``float s[n]`` too.
    """
    for function in iter_functions(program):
        names = {item.name for item in getattr(function, "generic_params", None) or []}
        if names and any(
            isinstance(node, A.ArrayType)
            and isinstance(node.size, A.ExpressionNode)
            and (target == "rust" or not isinstance(node.size, A.IdentifierNode))
            and any(
                isinstance(item, A.IdentifierNode) and item.name in names
                for item in _nodes(node.size)
            )
            for node in _nodes(function)
        ):
            return True
    return False


def _declare_builtin_option(program, target):
    """Declare CrossGL's built-in ``Option<T>`` when a ``match`` reads one, and qualify ``Some`` and ``None``."""
    names = {item.name for item in program.structs or []}
    names |= {function.name for function in iter_functions(program)}
    if names & {"Option", "Some", "None"}:
        return
    nodes = [
        node
        for function in iter_functions(program)
        if getattr(function, "body", None) is not None
        for node in _walk_body(function.body)
    ]
    variants = {"Some": "Option::Some", "None": "Option::None"}
    fields = {
        A.ConstructorPatternNode: "type_name",
        A.IdentifierPatternNode: "name",
    }
    if target not in GENERIC_TARGETS:
        # WGSL output declares the type itself for a program that matches none.
        fields[A.IdentifierNode] = "name"
    patterns = [node for node in nodes if type(node) in fields]
    if not any(
        getattr(node, fields[type(node)]) in {*variants, *variants.values()}
        for node in patterns
    ):
        return
    fields[A.IdentifierNode] = "name"
    for node in nodes:
        field = fields.get(type(node))
        if field is not None and getattr(node, field) in variants:
            setattr(node, field, variants[getattr(node, field)])
    kinds = [
        A.EnumVariantNode("Some", fields=[A.NamedType("T")]),
        A.EnumVariantNode("None"),
    ]
    program.structs = [
        A.StructNode(
            "Option",
            [
                A.EnumNode("OptionType", kinds),
                A.StructMemberNode("variant", A.NamedType("OptionType")),
            ],
            generic_params=[A.GenericParameterNode("T")],
        ),
        *(program.structs or []),
    ]


def _walk_body(body):
    for item in body if isinstance(body, list) else [body]:
        yield from item.walk()
