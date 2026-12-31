"""Operators, constructors and returned references of the structures in CUDA and HIP programs.

C++ kernels compute with types of their own::

    struct Complex {
        float re, im;
        __device__ Complex(float r) : re(r), im(0) {}
        __device__ Complex operator*(const Complex& o) const { ... }
        __device__ float& operator[](int i) { return i ? im : re; }
    };
    Complex z = 1.0f;
    z = z * w;

CrossGL has neither. :func:`lower_record_operators` writes each use as the call that C++ makes of it
([over.match.oper], [class.conv.ctor]), before :mod:`.struct_methods` makes free functions of the member functions:

* ``z * w`` becomes ``Complex_multiply(z, w)``, with the function chosen by the types of the operands, among the
  member functions and the functions at namespace scope;
* ``Complex(1.0f)``, ``Complex z(1.0f);``, ``Complex z{1.0f};``, ``Complex z = 1.0f;`` and ``Complex z;`` become calls
  of a function that makes the structure. A constructor that only copies its parameters to the members in their order
  is the aggregate initialization that CrossGL has, and stays one;
* a call of a function that returns a reference to an element or a member, ``m.at(i)`` or ``v[i]``, becomes that
  element, so it can be written. Any other returned reference is read as a value, and a write to it is refused;
* a function that returns its left operand for chaining returns nothing. ``v.add(a).add(b)`` calls it twice on ``v``,
  and ``w = (v += a)`` reads ``v`` after the call.

CUDA's vector types have no operators of their own either. A program's ``float3 operator+(float3, float3)`` that works
on each component is CrossGL's own operator, and any other one is called.
"""

from __future__ import annotations

import copy
import re

from ..common_ast import (
    ArrayAccessNode,
    AssignmentNode,
    BinaryOpNode,
    CastNode,
    DesignatedInitializerNode,
    EnumNode,
    FunctionCallNode,
    FunctionNode,
    InitializerListNode,
    MemberAccessNode,
    ReturnNode,
    SwitchNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
)
from .array_extents import (
    fold_integer_constant,
    integral_constant_declaration_value,
)
from .chosen_references import chosen_value, is_place
from .computed_places import ComputedPlaces
from .constant_objects import ConstantObjects, members_for
from .keyword_renames import source_identifier_names
from .parameter_defaults import parameter_default
from .record_ranges import lower_record_ranges, returns_pointer
from .record_sizes import Layouts
from .record_types import (
    RecordTypes,
    best_overload,
    parameter_name,
    parameter_type,
    type_words,
    walk,
)
from .static_members import _strings, is_static_member

__all__ = ["lower_record_operators", "sequence_effects"]

_BINARY = {
    "==": "equal",
    "!=": "not_equal",
    "<": "less",
    ">": "greater",
    "<=": "less_equal",
    ">=": "greater_equal",
    "+": "add",
    "-": "subtract",
    "*": "multiply",
    "/": "divide",
    "%": "modulo",
    "&&": "logical_and",
    "||": "logical_or",
    "&": "bitwise_and",
    "|": "bitwise_or",
    "^": "bitwise_xor",
    "<<": "shift_left",
    ">>": "shift_right",
}
_UNARY = {
    "-": "negate",
    "+": "plus",
    "!": "logical_not",
    "~": "bitwise_not",
    "*": "dereference",
    "++": "increment",
    "--": "decrement",
    "post++": "post_increment",
    "post--": "post_decrement",
}
# The HIP parser's names of the two.
_POSTFIX = {"++_POST": "post++", "--_POST": "post--"}
_VECTOR = re.compile(
    r"(?:u?(?:char|short|int|long|longlong)|float|double|half|__half)[1234]"
)
# The attributes of a node that hold statements.
_STATEMENTS = frozenset(
    {
        "body",
        "if_body",
        "else_body",
        "if_chain",
        "else_if_chain",
        "statements",
        "cases",
        "default",
        "default_case",
        "init",
        "update",
    }
)
_SCALARS = frozenset(
    {
        *(
            "bool",
            "char",
            "short",
            "int",
            "long",
            "float",
            "double",
            "half",
            "unsigned",
        ),
        *("int8_t", "int16_t", "int32_t", "int64_t", "size_t"),
        *("uint8_t", "uint16_t", "uint32_t", "uint64_t"),
    }
)
_MAX_ARRAY = 64
_DEPTH = 16


def lower_record_operators(
    program, refuse, language="CUDA", builtin=(), derived=None
) -> bool:
    """Write the operators and constructors that ``program`` uses as calls; ``refuse(reason)`` records a refusal.

    ``builtin`` names the structures that the importer reads as CrossGL's own types, such as the matrices CrossTL writes.
    ``derived`` gives the bases of the structures that had some, whose objects no longer contain one of the base.
    """
    lower_record_ranges(program)
    structs = getattr(program, "structs", None) or []
    for struct in reversed(structs):
        friends = getattr(struct, "friends", None)
        if friends:
            index = getattr(struct, "function_index", 0) or 0
            program.functions[index:index] = friends
            struct.friends = []
            for later in structs[structs.index(struct) + 1 :]:
                later.function_index = (getattr(later, "function_index", 0) or 0) + len(
                    friends
                )
    named = any(
        getattr(member, "value", None) is not None
        for struct in structs
        for member in getattr(struct, "members", None) or []
        if isinstance(member, VariableNode)
    )
    named = (
        named
        or any(
            getattr(struct, "constructors", None)
            or getattr(struct, "methods", None)
            or getattr(struct, "conversions", None)
            for struct in structs
        )
        or any(
            str(function.name).startswith("operator") or _returns_reference(function)
            for function in getattr(program, "functions", None) or []
        )
    )
    if not named and not derived:
        return False
    return _Operators(program, refuse, language, builtin, derived or {}).run()


def _returns_reference(function):
    return "&" in str(getattr(function, "return_type", "") or "")


def _statements(body):
    return body if isinstance(body, list) else [] if body is None else [body]


class _Name(str):
    """A name in the place of a call. Unlike a ``str`` it can keep the type that the function returns."""


class _Candidate:
    """A function an operator can call, with the receiver of a member function as its first parameter."""

    def __init__(self, function, owner=None):
        self.function = function
        self.owner = owner
        self.params = list(function.params or [])
        self.name = function.name
        self.return_type = function.return_type
        if owner is not None:
            self.params.insert(0, {"name": "this", "type": owner})


class _Operators:
    def __init__(self, program, refuse, language, builtin, derived):
        self.derived = derived
        self.program = program
        self.language = language
        self.reported = refuse
        self.types = RecordTypes(program)
        for name in builtin:
            self.types.records.pop(name, None)
            self.types.fields.pop(name, None)
            self.types.methods.pop(name, None)
        self.functions = list(getattr(program, "functions", None) or [])
        self.used_names = set(source_identifier_names(program))
        self.free = {}
        for function in self.functions:
            self.free.setdefault(str(function.name), []).append(function)
        self.owners = {}
        for owner, methods in self.types.methods.items():
            for method in methods:
                self.owners.setdefault(str(method.name), set()).add(owner)
        self.pending, self.queued = [], set()
        self.computed = ComputedPlaces(self)
        # Functions a call was written for: id -> (function, owner, name of the free function).
        self.called = {}
        # The functions that return a reference whose value some expression reads.
        self.read = set()
        self.implicit = {}
        # The current function and the names it declares.
        self.declared = None
        self.results = {}
        self.changed = False
        # The integral constants that the extents of the arrays in the current block may name.
        self.constants = Layouts(program, language).constants
        self.caller, self.owner, self.scope = None, None, {}
        # Whether a structure has a function for constant objects and one of that name for the others.
        self.asks_for_constness = any(
            len(kinds) > 1
            for methods in self.types.methods.values()
            for kinds in _constness(methods).values()
        )
        self.objects = None

    # The functions of the program -------------------------------------------------------------------------------
    def run(self):
        for function in [
            *self.functions,
            *(getattr(self.program, "kernels", None) or []),
        ]:
            self.enqueue(function, None)
        while self.pending:
            function, owner = self.pending.pop(0)
            self.caller, self.owner = function, owner
            self.scope = self.types.scope(function, owner)
            if self.asks_for_constness:
                self.objects = ConstantObjects(self.types, function, owner, self.scope)
            function.body = self.statement_list(function.body)
        for function, owner, name in self.called.values():
            if owner is None:
                function.name = name
            else:
                function.struct_method_free_name = name
                if getattr(function, "struct_constructor", False) or any(
                    item is function for item in self.conversions(owner)
                ):
                    # Neither is a method that the program names. ``V(...)`` stays an aggregate initialization.
                    function.name = name
                    self.types.records[owner].methods = [
                        *(getattr(self.types.records[owner], "methods", None) or []),
                        function,
                    ]
        self.return_nothing_where_unread()
        for record in self.types.records.values():
            for member in getattr(record, "members", None) or []:
                if isinstance(member, VariableNode) and not is_static_member(member):
                    # The functions that make the structure give it.
                    member.value = None
        return self.changed

    def enqueue(self, function, owner):
        if (
            getattr(function, "body", None) is not None
            and id(function) not in self.queued
        ):
            self.queued.add(id(function))
            self.pending.append((function, owner))

    def refuse(self, reason):
        name = getattr(self.caller, "name", "")
        where = (
            f"member function '{self.owner}::{name}'"
            if self.owner
            else f"function '{name}'"
        )
        self.reported(f"{self.language} {where} {reason}")

    def unused(self, name):
        candidate, suffix = name, 1
        while candidate in self.used_names:
            suffix += 1
            candidate = f"{name}_{suffix}"
        self.used_names.add(candidate)
        return candidate

    def free_name(self, function, owner, name):
        if id(function) not in self.called:
            record = owner or next(
                (
                    re.sub(r"\W+", "_", type_words(parameter_type(item))).strip("_")
                    for item in function.params or []
                    if self.types.record_of(parameter_type(item))
                    or _VECTOR.fullmatch(type_words(parameter_type(item)))
                ),
                "program",
            )
            free = self.unused(f"{record}_{name}")
            self.called[id(function)] = (function, owner, free)
            made = name == "make"
            self.types.returns[free] = [
                function if made else _Candidate(function, owner)
            ]
            self.enqueue(function, owner)
        self.changed = True
        return self.called[id(function)][2]

    # Statements ----------------------------------------------------------------------------------------------------
    def statement_list(self, body):
        if not isinstance(body, list):
            return self.statement(body)
        self.constants.push()
        try:
            written = []
            for item in body:
                made = self.statement(item)
                written += self.effects_before(made)
                written.append(made)
            return written
        finally:
            self.constants.pop()

    @staticmethod
    def effects_before(node):
        """The calls in front of ``node``, ``T& r = v.add(a);``, which binds ``v``, and takes them out of ``node``."""
        if not isinstance(node, VariableNode) or "&" not in str(node.vtype):
            return []
        effects, (node.value,) = _effects([node.value])
        return effects

    def statement(self, node):
        if isinstance(node, tuple) and len(node) == 2:
            # The condition and the body of an ``else if``.
            return self.condition(node[0]), self.statement_list(node[1])
        if isinstance(node, (list, tuple)):
            return type(node)(self.statement(item) for item in node)
        if not hasattr(node, "__dict__"):
            return node
        if isinstance(node, VariableNode):
            self.declaration(node)
            return node
        if isinstance(node, ReturnNode):
            node.value = self.returned(node.value)
            return node
        if isinstance(
            node, (AssignmentNode, UnaryOpNode, FunctionCallNode, BinaryOpNode)
        ) or not (_STATEMENTS & set(vars(node))):
            return self.expression(node, unread=True)
        for field, value in list(vars(node).items()):
            if field in _STATEMENTS:
                setattr(node, field, self.statement_list(value))
            elif field == "condition":
                node.condition = self.condition(value)
            elif isinstance(value, (list, tuple)) or hasattr(value, "__dict__"):
                setattr(node, field, self.expression(value))
            if isinstance(node, SwitchNode) and field == "expression":
                node.expression = self.as_value(node.expression, "int")
        return node

    def condition(self, value):
        return self.as_value(self.expression(value), "bool")

    def declaration(self, node):
        value = getattr(node, "value", None)
        reference = "&" in str(node.vtype)
        if value is not None:
            value = self.expression(value, written=reference)
            if reference and "const" not in str(node.vtype).split():
                self.check_written(_effects([value])[1][0])
        self.check_base(str(node.vtype), value)
        if not reference:
            value = self.as_value(value, str(node.vtype))
        if not reference and "extern" not in (getattr(node, "qualifiers", None) or []):
            value = self.initial_value(str(node.vtype), value)
        node.value = value
        self.constants.declare(
            node.name, integral_constant_declaration_value(node, self.constants)
        )

    def returned(self, value):
        if value is None:
            return None
        reference = _returns_reference(self.caller)
        value = self.expression(value, written=reference)
        self.check_base(str(self.caller.return_type), value)
        if reference:
            return value
        return self.converted(
            self.caller.return_type, self.as_value(value, self.caller.return_type)
        )

    # Conversion functions --------------------------------------------------------------------------------------------
    def conversions(self, record):
        """The conversion functions of the structure ``record``, ``operator float()``."""
        struct = self.types.records.get(record or "")
        return getattr(struct, "conversions", None) or []

    def as_value(self, value, wanted=None):
        """``value``, an object, as the ``wanted`` type through one of its conversion functions; other values as is."""
        if value is None or isinstance(value, InitializerListNode):
            return value
        record = self.types.record_of(self.types.type_of(value, self.scope))
        functions = self.conversions(record)
        if not functions:
            return value
        target = None if wanted is None else self.types.resolved(type_words(wanted))
        if self.types.record_of(target) == record:
            return value
        if target is not None and self.types.record_of(target) is not None:
            functions = [
                item
                for item in functions
                if self.types.resolved(type_words(item.return_type)) == target
            ]
            if not functions:
                return value
        exact = [
            item
            for item in functions
            if self.types.resolved(type_words(item.return_type)) == target
        ]
        chosen = exact or functions
        if len(chosen) != 1:
            self.refuse(
                f"converts a '{record}' to a value, for which several conversion functions fit"
            )
            return value
        name = re.sub(r"\W+", "_", type_words(chosen[0].return_type)).strip("_")
        return self.called_with(
            _Candidate(chosen[0], record), f"as_{name}", [value], False
        )

    # Constructors ----------------------------------------------------------------------------------------------------
    def initial_value(self, vtype, value):
        """``value`` as the initializer of an object of type ``vtype``, or the call that makes one without a value."""
        words = type_words(vtype)
        element = self.types.element(self.types.resolved(words))
        if element is not None:
            if words.endswith("*"):
                return value
            return self.elements(words, element, value)
        if self.constructors(words) is None:
            if value is None:
                return self.implicit_value(words, value)
            if _is_empty_call(value, words):
                return self.aggregate(words, value)
            if isinstance(value, InitializerListNode):
                return self.complete_aggregate(words, value)
            return value
        if value is None:
            constructor = self.default_constructor(words)
            return None if constructor is None else self.construct(words, [], None)
        return self.converted(vtype, value)

    def copied(self, record, value):
        """``value``, a ``record``, where an object is made from it: a copy constructor has to copy the members."""
        for function in self.constructors(record) or []:
            parameters = list(function.params or [])
            if len(parameters) != 1 or (
                self.types.record_of(parameter_type(parameters[0])) != record
            ):
                continue
            name = parameter_name(parameters[0])
            copies = [
                (field, [_spelled(item) for item in arguments])
                for field, arguments in (
                    getattr(function, "member_initializers", None) or []
                )
            ]
            changes = function.body is None or _statements(function.body)
            if (changes or copies) and (
                changes
                or copies != [
                    (field, [f"{name}.{field}"]) for field in self.types.fields[record]
                ]
            ):
                self.refuse(
                    f"copies a '{record}', whose copy constructor does more than copy the members"
                )
        return value

    def implicit_value(self, vtype, value):
        """What the constructor that C++ declares for a structure without one gives an object of type ``vtype``."""
        record = self.types.records.get(self.types.record_of(vtype) or "")
        if record is None or not self.sets_members(record):
            return value
        name = str(record.name)
        if name not in self.implicit:
            function = FunctionNode(name, name, [], [], [], [])
            function.member_initializers = []
            self.implicit[name] = function
        function = self.implicit[name]
        if not self.complete(function, name):
            return value
        return FunctionCallNode(self.free_name(function, name, "make"), [])

    def sets_members(self, record):
        """Whether an object of ``record`` that nothing initializes has members with a value all the same."""
        if getattr(record, "is_union", False):
            return False
        return any(
            getattr(member, "value", None) is not None or self.is_set(str(member.vtype))
            for member in getattr(record, "members", None) or []
            if isinstance(member, VariableNode) and not is_static_member(member)
        )

    def is_set(self, vtype):
        """Whether an object of type ``vtype``, or an element of that array, has a value when nothing initializes it."""
        if "*" in type_words(vtype) or "&" in type_words(vtype):
            return False
        element = self.types.element(self.types.resolved(type_words(vtype)))
        if element is not None:
            return self.is_set(element)
        if self.constructors(vtype) is not None:
            return self.default_constructor(vtype) is not None
        record = self.types.records.get(self.types.record_of(vtype) or "")
        return record is not None and self.sets_members(record)

    def elements(self, vtype, element, value):
        """``value`` as the initializer of the array ``vtype`` of structures."""
        innermost = element
        while "[" in innermost:
            innermost = self.types.element(innermost)
        record = self.types.records.get(self.types.record_of(innermost) or "")
        if record is None or not self.is_set(element):
            if self.constructors(element) is not None and isinstance(
                value, InitializerListNode
            ):
                value.elements = [
                    self.initial_value(element, item) for item in value.elements
                ]
            return value
        extent = re.search(r"\[\s*([^\[\]]*?)\s*\]", vtype)
        count = None
        if extent is not None:
            known = fold_integer_constant(extent[1], self.constants)
            count = known[0] if known else None if extent[1] else 0
        if value is None and count:
            value = InitializerListNode([])
        if (
            not isinstance(value, InitializerListNode)
            or any(
                isinstance(item, DesignatedInitializerNode) for item in value.elements
            )
            or count is None
            or count > _MAX_ARRAY
        ):
            self.refuse(
                f"declares an array of '{record.name}' without a value for each element, whose members have default "
                "values or whose constructor each element would call"
            )
            return value
        missing = count - len(value.elements)
        value.elements = [
            self.initial_value(element, item)
            for item in [*value.elements, *[None] * missing]
        ]
        return value

    def complete_aggregate(self, vtype, value):
        """The brace list ``value`` with the members that it leaves to their own values.

        It is the call of a function that makes the structure where such a value names something else in the caller.
        """
        record = self.types.records.get(self.types.record_of(vtype) or "")
        members = [
            member
            for member in getattr(record, "members", None) or []
            if isinstance(member, VariableNode) and not is_static_member(member)
        ]
        if not members or getattr(record, "is_union", False):
            return value
        elements = value.elements
        if any(isinstance(item, DesignatedInitializerNode) for item in elements):
            if not self.sets_members(record):
                return value
            elements = self.placed_elements(record, members, elements)
        if len(elements) > len(members):
            return value
        elements = [
            item if item is None else self.initial_value(str(member.vtype), item)
            for member, item in zip(members, elements)
        ]
        elements += [None] * (len(members) - len(elements))
        rest = [member for member, item in zip(members, elements) if item is None]
        if any(self.depends_on_scope(record, member) for member in rest):
            return self.made_from(record, members, elements)
        if any(self.sets_members(_Members(member)) for member in rest):
            for index, member in enumerate(members):
                if elements[index] is None:
                    item = copy.deepcopy(getattr(member, "value", None))
                    item = self.array_default(record.name, member, item) or item
                    if item is None and self.constructors(str(member.vtype)) is None:
                        # A member that a brace list leaves out is made from ``{}``, which sets all that it holds.
                        item = self.zero(str(member.vtype))
                    item = self.initial_value(str(member.vtype), item)
                    elements[index] = item
        kept = len(members)
        if not self.sets_members(record):
            kept -= _trailing(elements)
        value.elements = [
            self.zero(str(member.vtype)) if item is None else item
            for member, item in zip(members[:kept], elements)
        ]
        return value

    def depends_on_scope(self, record, member):
        """Whether the value of ``member`` names something else in the current function than in its ``record``."""
        named = set(_strings(getattr(member, "value", None)))
        if not named:
            return False
        name = str(record.name)
        methods = {str(method.name) for method in self.types.methods.get(name, ())}
        return bool(named & {"this", *self.types.fields.get(name, ()), *methods}) or (
            bool(named & self.names_of_caller())
        )

    def names_of_caller(self):
        """The names that the current function declares, or that the members of its structure have."""
        if self.declared is None or self.declared[0] is not self.caller:
            names = set(self.types.fields.get(self.owner, ()))
            names.update(
                map(parameter_name, getattr(self.caller, "params", None) or ())
            )
            for node in walk(getattr(self.caller, "body", None)):
                if isinstance(node, EnumNode):
                    names.update(str(item[0]) for item in node.members or ())
                elif hasattr(node, "vtype"):
                    names.add(str(node.name))
            self.declared = self.caller, names
        return self.declared[1]

    def made_from(self, record, members, elements):
        """The call of a function that makes a ``record`` from ``elements``, with ``None`` for its own values."""
        name = str(record.name)
        given = [item is not None for item in elements]
        function = self.implicit.get((name, *given))
        if function is None:
            used = {text for item in members for text in _strings(item.value)}
            used.update(str(member.name) for member in members)
            parameters, initializers = [], []
            for member, has_value in zip(members, given):
                vtype = str(member.vtype)
                if has_value:
                    if self.types.element(self.types.resolved(vtype)) is not None and (
                        not type_words(vtype).endswith("*")
                    ):
                        self.refuse(
                            f"initializes a '{name}' with values for the array '{member.name}', and another member's "
                            "own value names a member or something that the function hides"
                        )
                    parameter = f"{member.name}_"
                    while parameter in used:
                        parameter += "_"
                    used.add(parameter)
                    parameters.append(
                        VariableNode(vtype, parameter)
                        if self.language == "CUDA"
                        else {"name": parameter, "type": vtype}
                    )
                    initializers.append((str(member.name), [parameter]))
                elif member.value is None and not self.is_set(vtype):
                    initializers.append((str(member.name), [self.zero(vtype)]))
            function = FunctionNode(name, name, parameters, [], [], [])
            function.member_initializers = initializers
            self.implicit[(name, *given)] = function
        arguments = [item for item in elements if item is not None]
        if len(arguments) > 1 and self.order_matters(arguments):
            self.refuse(
                f"initializes a '{name}' with values that depend on their order, and another member's own value names "
                "a member or something that the function hides; compute them before"
            )
        if not self.complete(function, name):
            return InitializerListNode(elements)
        return FunctionCallNode(self.free_name(function, name, "make"), arguments)

    def order_matters(self, arguments):
        """Whether ``arguments``, which a brace list evaluates in order, may differ in the order of a call."""
        calls = 0
        for argument in arguments:
            nodes = list(walk(argument))
            if any(
                isinstance(node, AssignmentNode)
                or (
                    isinstance(node, UnaryOpNode)
                    and ("++" in node.op or "--" in node.op)
                )
                for node in nodes
            ):
                return True
            calls += any(
                isinstance(node, FunctionCallNode)
                and (
                    not isinstance(node.name, str)
                    or node.name in self.free
                    or node.name in self.owners
                )
                for node in nodes
            )
        return calls > 1

    def zero(self, vtype):
        """The value of a member of type ``vtype`` that a brace list leaves out."""
        words = self.types.resolved(type_words(vtype))
        if words == "bool":
            return "false"
        return "0" if words.rsplit(" ", 1)[-1] in _SCALARS else InitializerListNode([])

    def placed_elements(self, record, members, elements):
        """The values of ``elements``, ``.b = 1`` or ``.p.a = 1``, by member; ``None`` for a member they leave out."""
        values = {}
        for item in elements:
            designators = getattr(item, "designators", None) or [("", "")]
            (kind, name), *inner = designators
            if kind != "field" or (
                name in values and not (inner and hasattr(values[name], "nested"))
            ):
                self.refuse(
                    f"initializes a '{record.name}', whose members have default values, with a list that CrossTL does "
                    "not import"
                )
                return []
            if not inner:
                values[name] = item.value
                continue
            if name not in values:
                values[name] = InitializerListNode([])
                values[name].nested = True
            values[name].elements.append(DesignatedInitializerNode(inner, item.value))
        return [values.get(str(member.name)) for member in members]

    def converted(self, vtype, value):
        """``value`` where an object of type ``vtype`` is initialized, through a constructor of one argument."""
        self.check_base(vtype, value)
        if self.constructors(vtype) is None:
            if isinstance(value, InitializerListNode):
                return self.complete_aggregate(vtype, value)
            return value
        record = self.types.record_of(vtype)
        if isinstance(value, InitializerListNode):
            return self.construct(record, value.elements, value)
        given = self.types.type_of(value, self.scope)
        if given is None:
            return value
        if self.types.record_of(given) == record:
            return self.copied(record, value)
        return self.construct(record, [value], value)

    def check_base(self, vtype, value):
        """Refuse ``value``, an object or a pointer to one, where ``vtype`` is one of its base structures."""
        if not self.derived or value is None or isinstance(value, InitializerListNode):
            return
        given = self.types.record_of(
            type_words(self.types.type_of(value, self.scope)).replace("*", "").strip()
        )
        wanted = self.types.record_of(type_words(vtype).replace("*", "").strip())
        if wanted is not None and wanted in self.derived.get(given, ()):
            self.refuse(
                f"uses a '{given}' as its base '{wanted}', which is no object of its own in CrossGL"
            )

    def constructors(self, vtype):
        """The constructors that the program defines for the structure ``vtype``, or ``None``."""
        record = self.types.records.get(self.types.record_of(vtype) or "")
        if record is None or getattr(record, "is_union", False):
            return None
        return getattr(record, "constructors", None) or None

    def default_constructor(self, vtype):
        """The constructor that an object of type ``vtype`` without an initializer calls, if it has an effect."""
        for function in self.constructors(vtype) or []:
            if all(
                parameter_default(item) is not None for item in function.params or []
            ):
                return None if self.is_aggregate(function, vtype, 0) else function
        return None

    def construct(self, vtype, arguments, unchanged):
        """The call of the constructor of ``vtype`` for ``arguments``, or ``unchanged`` for an aggregate's form."""
        record = self.types.record_of(vtype)
        functions = self.constructors(record)
        given = [self.types.type_of(item, self.scope) for item in arguments]
        function = best_overload(self.types, functions, given)
        if len(given) == 1 and self.types.record_of(given[0]) == record:
            return self.copied(record, arguments[0])
        if function is None:
            if all(self.is_aggregate(item, record) for item in functions):
                return unchanged
            self.refuse(
                f"makes a '{record}' from {len(arguments)} arguments, which no single constructor that CrossTL "
                "imports takes"
            )
            return unchanged
        if self.is_aggregate(function, record, len(arguments)):
            if isinstance(unchanged, (FunctionCallNode, InitializerListNode)):
                return unchanged
            return FunctionCallNode(record, list(arguments)) if arguments else unchanged
        if not self.complete(function, record):
            return unchanged
        name = self.free_name(function, record, "make")
        call = FunctionCallNode(name, list(arguments))
        return call

    def is_aggregate(self, function, vtype, count=None):
        """Whether ``function`` gives each member of ``vtype`` the parameter at its place, or does nothing."""
        record = self.types.record_of(vtype)
        fields = self.types.fields[record]
        members = getattr(self.types.records[record], "members", None) or []
        parameters = list(function.params or [])
        initializers = list(getattr(function, "member_initializers", None) or [])
        if _statements(function.body) or any(
            getattr(member, "value", None) is not None for member in members
        ):
            return False
        if not parameters and not initializers:
            return not any(self.is_set(field) for field in fields.values())
        if count is not None and count != len(parameters):
            return False
        return [
            (parameter_name(item), self.types.resolved(parameter_type(item)))
            for item in parameters
        ] == [
            (
                str(arguments[0]) if len(arguments) == 1 else None,
                self.types.resolved(vtype),
            )
            for (_name, arguments), vtype in zip(initializers, fields.values())
        ] and [
            name for name, _arguments in initializers
        ] == list(
            fields
        )

    def complete(self, function, record):
        """Put the member initializers of the constructor ``function`` at the start of its body."""
        if getattr(function, "struct_constructor", False):
            return True
        struct = self.types.records[record]
        if (
            function.body is None
            or getattr(function, "template_parameters", None)
            or getattr(struct, "base_classes", None)
            or "<" in record
            or not getattr(struct, "constructors_kept", True)
        ):
            self.refuse(
                f"calls a constructor of '{record}', which is a template, has base classes or has no body here"
            )
            return False
        given = dict(getattr(function, "member_initializers", None) or [])
        fields = self.types.fields[record]
        unknown = sorted(set(given) - set(fields))
        if unknown:
            self.refuse(
                f"calls a constructor of '{record}' that initializes '{unknown[0]}', which is not a member"
            )
            return False
        first = []
        for member in getattr(struct, "members", None) or []:
            if is_static_member(member):
                continue
            name = str(member.name)
            place = MemberAccessNode("this", name, True)
            value = getattr(member, "value", None)
            vtype = fields.get(name, "")
            if name in given:
                first.extend(self.initialized(place, vtype, list(given[name])))
            elif value is not None:
                value = copy.deepcopy(value)
                array = self.array_default(record, member, value)
                if array is not None:
                    first.extend(self.assigned(place, array))
                else:
                    first.append(AssignmentNode(place, value))
            elif self.is_set(vtype):
                first.extend(self.assigned(place, self.initial_value(vtype, None)))
        function.body = [*first, *_statements(function.body)]
        function.struct_constructor = True
        function.return_type = record
        return True

    def array_default(self, record, member, value):
        """A scalar array member's default, with omitted elements value-initialized."""
        vtype = str(member.vtype)
        if not isinstance(value, InitializerListNode) or "[" not in vtype:
            return None
        match = re.fullmatch(r"([^\[\]]+)\[([^\[\]]+)\]", vtype.strip())
        if match is None:
            return None
        element = self.types.resolved(match[1])
        if not element or element.split()[-1] not in _SCALARS:
            return None
        # Only declarations visible in the record's own scope can name its extent.
        size = fold_integer_constant(match[2].strip(), self.constants.new_scope())
        # Preserve the compact list for larger arrays, and leave unresolved
        # template extents for specialization. Never expand them here.
        if size is None or size[0] > _MAX_ARRAY:
            return None
        if size[0] <= 0 or len(value.elements) > size[0]:
            self.refuse(
                f"initializes an array member of type '{vtype}' with an invalid extent or element count"
            )
            return None
        zero = self.zero(element)
        for index, item in enumerate(value.elements):
            while isinstance(item, InitializerListNode) and len(item.elements) <= 1:
                item = item.elements[0] if item.elements else zero
            if isinstance(item, (DesignatedInitializerNode, InitializerListNode)):
                self.refuse(
                    f"initializes an array member of type '{vtype}' with a non-scalar element"
                )
                return None
            value.elements[index] = item
        value.elements.extend([zero] * (size[0] - len(value.elements)))
        # A caller may also shadow the extent when it constructs an aggregate.
        member.vtype = f"{match[1].rstrip()}[{size[0]}]"
        self.types.fields[record][str(member.name)] = member.vtype
        return value

    def assigned(self, place, value):
        """The assignments that give ``place`` the ``value`` of an object that nothing initializes."""
        if not isinstance(value, InitializerListNode):
            return [] if value is None else [AssignmentNode(place, value)]
        return [
            assignment
            for index, item in enumerate(value.elements)
            for assignment in self.assigned(
                ArrayAccessNode(copy.deepcopy(place), str(index)), item
            )
        ]

    def initialized(self, place, vtype, arguments):
        """The assignments that ``: member(arguments)`` makes to ``place``."""
        extent = re.fullmatch(r"(.*?)\s*\[\s*(\d+)\s*\]", type_words(vtype))
        if extent is not None and int(extent[2]) <= _MAX_ARRAY:
            if len(arguments) == 1 and isinstance(arguments[0], InitializerListNode):
                arguments = arguments[0].elements
            values = [*arguments, *["0"] * (int(extent[2]) - len(arguments))]
            return [
                AssignmentNode(ArrayAccessNode(copy.deepcopy(place), str(index)), value)
                for index, value in enumerate(values)
            ]
        if self.types.record_of(vtype) is not None:
            if len(arguments) == 1 and self.constructors(vtype) is None:
                return [AssignmentNode(place, arguments[0])]
            return [
                AssignmentNode(place, FunctionCallNode(type_words(vtype), arguments))
            ]
        if len(arguments) > 1 or extent is not None:
            self.refuse(
                f"calls a constructor whose initializer of '{place.member}' CrossTL does not import"
            )
        return [AssignmentNode(place, arguments[0] if arguments else "0")]

    # Expressions -----------------------------------------------------------------------------------------------------
    def expression(self, node, written=False, unread=False):
        """``node`` with its operators as calls; ``written`` where it is assigned, ``unread`` in a statement."""
        if isinstance(node, (list, tuple)):
            return type(node)(self.expression(item) for item in node)
        if isinstance(node, VariableNode):
            self.declaration(node)
            return node
        if not hasattr(node, "__dict__"):
            return node
        if isinstance(node, AssignmentNode):
            return self.assignment(node, unread)
        unary = ""
        if isinstance(node, UnaryOpNode):
            unary = _POSTFIX[node.op] if node.op in _POSTFIX else node.op
        steps = unary in ("++", "--", "post++", "post--", "&")
        if isinstance(node, FunctionCallNode) and node.name == "lambda":
            return node
        for field, value in list(vars(node).items()):
            if not (isinstance(value, (list, tuple)) or hasattr(value, "__dict__")):
                if field == "condition":
                    node.condition = self.as_value(value, "bool")
                continue
            if isinstance(node, FunctionCallNode) and field == "name":
                if isinstance(value, MemberAccessNode):
                    value.object = self.expression(value.object, written)
                    continue
            place = field in ("array", "object", "operand") and (written or steps)
            value = self.expression(value, written=place)
            if field == "condition":
                value = self.as_value(value, "bool")
            setattr(node, field, value)
        if isinstance(node, BinaryOpNode):
            return self.operator(
                node, node.op, _BINARY, [node.left, node.right], unread
            )
        if isinstance(node, UnaryOpNode):
            arguments = [node.operand]
            if unary.startswith("post"):
                arguments.append("0")
            result = self.operator(node, unary, _UNARY, arguments, unread)
            if result is node and steps:
                self.check_written(node.operand)
            return result
        if isinstance(node, ArrayAccessNode):
            if self.types.record_of(self.types.type_of(node.array, self.scope)) is None:
                node.index = self.as_value(node.index, "int")
                return node
            return self.operator(
                node, "[]", {"[]": "element"}, [node.array, node.index], unread
            )
        if isinstance(node, CastNode):
            node.expression = self.as_value(node.expression, node.target_type)
            return (
                self.converted(node.target_type, node.expression)
                if (self.constructors(node.target_type) is not None)
                or isinstance(node.expression, InitializerListNode)
                else node
            )
        if isinstance(node, FunctionCallNode):
            return self.call(node, unread)
        return node

    def assignment(self, node, unread):
        node.left = self.expression(node.left, written=True)
        node.right = self.expression(node.right)
        operator = node.operator
        left = self.types.type_of(node.left, self.scope)
        if operator == "=":
            if self.types.record_of(left) is None:
                self.check_written(node.left)
                node.right = self.as_value(node.right, left)
                return node
            chosen = self.candidate("operator=", [node.left, node.right])
            if chosen is None:
                self.check_written(node.left)
                node.right = self.converted(left, node.right)
                return node
            return self.called_with(chosen, "assign", [node.left, node.right], unread)
        names = {f"{op}=": f"{name}_assign" for op, name in _BINARY.items()}
        result = self.operator(node, operator, names, [node.left, node.right], unread)
        if result is node:
            self.check_written(node.left)
        return result

    def operator(self, node, operator, names, operands, unread):
        """The call that ``operator`` on ``operands`` makes, or ``node`` where the operator is the language's own."""
        if operator not in names:
            return node
        effects, operands = _effects(operands)
        if effects:
            result = self.operator(node, operator, names, operands, unread)
            return node if result is node else self.sequence(effects, result)
        given = [self.types.type_of(item, self.scope) for item in operands]
        records = [self.types.record_of(item) for item in given]
        vectors = [_VECTOR.fullmatch(item or "") for item in given]
        if not any(records) and not any(vectors):
            return node
        source = f"operator{operator.replace('post', '')}"
        chosen = self.candidate(source, operands)
        if chosen is None and self.convert_operands(node, records):
            return node
        if chosen is None:
            if any(records) and None not in given:
                record = next(item for item in records if item)
                self.refuse(
                    f"uses '{operator.replace('post', '')}' on the structure '{record}', for which no single operator "
                    "function that CrossTL imports takes these operands"
                )
            return node
        if not any(records) and _is_componentwise(chosen.function, operator):
            return node
        return self.called_with(chosen, names[operator], operands, unread)

    def convert_operands(self, node, records):
        """Make values of the operands of ``node`` that are objects; return whether each has a conversion function."""
        if not any(records) or not all(
            self.conversions(record) for record in records if record
        ):
            return False
        for field in ("left", "right", "operand"):
            if hasattr(node, field):
                setattr(node, field, self.as_value(getattr(node, field)))
        return isinstance(node, (BinaryOpNode, UnaryOpNode, AssignmentNode))

    def candidate(self, name, operands):
        """The function ``name`` that takes ``operands``, a member function of the first one or a free function."""
        given = [self.types.type_of(item, self.scope) for item in operands]
        record = self.types.record_of(given[0])
        members = [
            method
            for method in self.types.methods.get(record or "", [])
            if str(method.name) == name
        ]
        members = self.members_for(members, operands[0])
        found = [_Candidate(method, record) for method in members]
        found += [_Candidate(function) for function in self.free.get(name, [])]
        return best_overload(self.types, found, given, self.converts)

    def converts(self, record, given):
        """Whether a constructor of ``record`` takes one argument of the type ``given``."""
        functions = [
            function
            for function in self.constructors(record) or []
            if "explicit" not in (getattr(function, "qualifiers", None) or [])
        ]
        return best_overload(self.types, functions, [given]) is not None

    def called_with(self, chosen, name, operands, unread):
        """The call of the function ``chosen``, or the place it returns a reference to."""
        effects, operands = _effects(operands)
        if effects:
            return self.sequence(
                effects, self.called_with(chosen, name, operands, unread)
            )
        function, owner = chosen.function, chosen.owner
        first = [operands[0]] if owner is not None else []
        operands = first + [
            self.converted(
                parameter_type(parameter),
                self.as_value(operand, parameter_type(parameter)),
            )
            for parameter, operand in zip(function.params or [], operands[len(first) :])
        ]
        if _returns_reference(function):
            place = self.place(function, owner, operands)
            if place is not None:
                self.changed = True
                return place
        self.check_receiver(function, owner, operands)
        free = self.free_name(function, owner, name)
        return self.made_call(function, owner, free, operands, unread)

    def made_call(self, function, owner, name, operands, unread):
        """The call of ``name`` on ``operands``, and its left operand where the function returns that."""
        made = FunctionCallNode(name, operands)
        if unread or not _returns_reference(function):
            return made
        if not _returns_operand(function, owner) or not _is_pure(operands[0]):
            self.read.add(id(function))
            return made
        return self.sequence([made], copy.deepcopy(operands[0]))

    def sequence(self, effects, value):
        return sequence_effects(self.language, effects, value)

    def call(self, node, unread):
        """A call of a constructor, of an object with ``operator()`` or of a function that returns a reference."""
        callee, arguments = node.name, list(node.args or [])
        if isinstance(callee, str):
            if callee in self.scope and self.scope[callee] is not None:
                if self.types.record_of(self.scope[callee]) is not None:
                    return self.operator(
                        node, "()", {"()": "call"}, [callee, *arguments], unread
                    )
            if self.constructors(callee) is not None and callee not in self.free:
                return self.construct(callee, arguments, node)
            if self.types.record_of(callee) is not None and callee not in self.free:
                return self.aggregate(callee, node)
            if self.owner is not None and callee in {
                str(method.name) for method in self.types.methods.get(self.owner, [])
            }:
                return self.method_call(
                    node,
                    self.owner,
                    callee,
                    UnaryOpNode("*", "this"),
                    arguments,
                    unread,
                )
            functions = [
                item
                for item in self.free.get(callee, [])
                if len(item.params or []) == len(arguments)
            ]
            if len(functions) == 1 and _returns_reference(functions[0]):
                place = self.place(functions[0], None, arguments)
                if place is not None:
                    self.changed = True
                    return place
                if not unread:
                    self.read.add(id(functions[0]))
            if len(functions) == 1:
                for index, parameter in enumerate(functions[0].params or []):
                    self.check_base(parameter_type(parameter), arguments[index])
                    if isinstance(arguments[index], InitializerListNode):
                        node.args[index] = self.converted(
                            parameter_type(parameter), arguments[index]
                        )
                        continue
                    if "*" not in parameter_type(parameter):
                        node.args[index] = self.as_value(
                            arguments[index], parameter_type(parameter)
                        )
            elif callee not in self.free and self.types.record_of(callee) is None:
                # A cast such as ``float(x)``, or a function of the CUDA library.
                node.args = [
                    self.as_value(item, self.cast_type(callee)) for item in arguments
                ]
            return node
        if isinstance(callee, FunctionCallNode):
            # ``Op()(a, b)`` calls an object that has no name.
            return self.operator(
                node, "()", {"()": "call"}, [callee, *arguments], unread
            )
        if not isinstance(callee, MemberAccessNode):
            return node
        receiver = callee.object
        given = self.types.type_of(receiver, self.scope)
        if callee.is_pointer:
            given = self.types.element(given)
            receiver = ArrayAccessNode(receiver, "0")
        record = self.types.record_of(given)
        member = str(callee.member)
        if record is not None and self.types.record_of(
            self.types.fields[record].get(member)
        ):
            field = MemberAccessNode(callee.object, member, callee.is_pointer)
            return self.operator(
                node, "()", {"()": "call"}, [field, *arguments], unread
            )
        if record is None:
            for owner in sorted(self.owners.get(member, ())):
                self.enqueue_methods(owner, member)
            return node
        return self.method_call(node, record, member, receiver, arguments, unread)

    def aggregate(self, record, node):
        """``node``, ``S{a, b}`` or ``S()`` for a structure ``S`` that no constructor of the program makes."""
        known = self.types.records.get(self.types.record_of(record) or "")
        if known is None or not (node.args or self.sets_members(known)):
            # ``int()``, ``float3{}`` or a structure that stays in its function.
            return node
        values = InitializerListNode(list(node.args))
        made = self.complete_aggregate(record, values)
        if made is not values:
            return made
        node.args = values.elements
        return node

    def cast_type(self, name):
        """The type that the call ``name(x)`` converts to, or ``None`` for a function."""
        return name if name in _SCALARS else None

    def enqueue_methods(self, owner, name):
        for method in self.types.methods.get(owner, []):
            if str(method.name) == name:
                self.enqueue(method, owner)

    def method_call(self, node, owner, name, receiver, arguments, unread):
        """``receiver.name(arguments)``: the place a reference it returns names, or the call as it is."""
        effects, (receiver,) = _effects([receiver])
        if effects:
            node = FunctionCallNode(MemberAccessNode(receiver, name), arguments)
            result = self.method_call(node, owner, name, receiver, arguments, unread)
            return self.sequence(effects, result)
        found = [
            _Candidate(method, owner)
            for method in self.members_for(
                [m for m in self.types.methods.get(owner, []) if str(m.name) == name],
                receiver,
            )
        ]
        given = [self.types.type_of(item, self.scope) for item in arguments]
        chosen = best_overload(self.types, found, [owner, *given])
        if chosen is None:
            self.enqueue_methods(owner, name)
            return node
        function = chosen.function
        if _returns_reference(function):
            place = self.place(function, owner, [receiver, *arguments])
            if place is not None:
                self.changed = True
                return place
        elif returns_pointer(function):
            # ``a.data()`` with ``return items;``: a pointer into the storage of ``a``, not of a copy.
            place = self.place(function, owner, [receiver, *arguments])
            if place is not None:
                self.changed = True
                return place
        if not _returns_reference(function) and not self.has_twins(owner, name):
            self.check_receiver(function, owner, [receiver, *arguments])
            self.enqueue(function, owner)
            return node
        self.check_receiver(function, owner, [receiver, *arguments])
        if self.has_twins(owner, name):
            overloads = [m for m in self.types.methods[owner] if str(m.name) == name]
            name = f"{name}_{overloads.index(function)}"
        free = self.free_name(function, owner, name)
        return self.made_call(function, owner, free, [receiver, *arguments], unread)

    def members_for(self, methods, receiver):
        """The ones of ``methods`` that a call on ``receiver`` takes: a constant object has functions of its own."""
        constant = len(methods) > 1 and self.asks_for_constness
        return members_for(methods, constant and self.objects.is_constant(receiver))

    def has_twins(self, owner, name):
        return sum(str(m.name) == name for m in self.types.methods.get(owner, [])) > 1

    # References ------------------------------------------------------------------------------------------------------
    def check_written(self, node):
        """Refuse a write to what a function returned by reference, which became a value."""
        while isinstance(node, (MemberAccessNode, ArrayAccessNode)):
            node = node.object if isinstance(node, MemberAccessNode) else node.array
        if getattr(node, "record_effects", None):
            self.refuse(
                "writes to the result of an operator or a function that changes its operand"
            )
            return
        if isinstance(node, FunctionCallNode) and isinstance(node.name, str):
            functions = self.types.returns.get(node.name, [])
            if functions and any(map(_returns_reference, functions)):
                self.refuse(
                    f"writes through the reference that '{functions[0].name}' returns, which is not only an element or a "
                    "member of its operands"
                )

    def check_receiver(self, function, owner, operands):
        """Refuse a call that changes an operand which is the value another function returned by reference."""
        parameters = list(function.params or [])
        if owner is not None and not getattr(function, "struct_method_is_const", False):
            self.check_written(operands[0])
        if owner is not None:
            operands = operands[1:]
        for parameter, operand in zip(parameters, operands):
            text = parameter_type(parameter)
            if "&" in text and "const" not in text.split():
                self.check_written(operand)

    def place(self, function, owner, operands):
        """The element or member of ``operands`` that ``function`` returns a reference to, or ``None``."""
        statements = _statements(function.body)
        if len(statements) == 1 and isinstance(statements[0], ReturnNode):
            value = copy.deepcopy(statements[0].value)
        elif _returns_reference(function):
            value = copy.deepcopy(chosen_value(statements)) or self.computed.element(
                function, owner
            )
        else:
            return None
        receiver, arguments = None, operands
        if owner is not None:
            receiver, arguments = operands[0], operands[1:]
        parameters = list(function.params or [])
        if len(parameters) != len(arguments) or value is None:
            return None
        given = {}
        for parameter, argument in zip(parameters, arguments):
            name, vtype = parameter_name(parameter), parameter_type(parameter)
            if not _is_pure(argument) and _count(value, name) != 1:
                return None
            source = self.types.type_of(argument, self.scope)
            wanted = self.types.resolved(vtype)
            if (
                source not in (None, wanted)
                and "&" not in vtype
                and self.types.element(wanted) is None
                and self.types.record_of(wanted) is None
            ):
                argument = CastNode(wanted, argument)
            given[name] = argument
        if receiver is not None and not _is_pure(receiver):
            return None
        fields = set(self.types.fields.get(owner or "", {})) - set(given)
        methods = {str(m.name) for m in self.types.methods.get(owner or "", [])}
        result = _placed(value, given, receiver, fields, methods)
        root, chosen = result, False
        while isinstance(root, (MemberAccessNode, ArrayAccessNode, TernaryOpNode)):
            if isinstance(root, TernaryOpNode):
                chosen = True
                break
            root = root.object if isinstance(root, MemberAccessNode) else root.array
        if chosen and "const" in str(function.return_type).split():
            return None
        if self.depth >= _DEPTH:
            return None
        self.depth += 1
        try:
            result = self.expression(result, written=True)
        finally:
            self.depth -= 1
        if isinstance(result, FunctionCallNode) or (chosen and not is_place(result)):
            return None
        kind = str(function.return_type)
        if not {"const", "volatile"}.isdisjoint(re.findall(r"\w+", kind)):
            # The place itself can have fewer qualifiers, which tells overloads apart.
            if isinstance(result, str):
                result = _Name(result)
            result.requalified_type = kind
        return result

    depth = 0

    def return_nothing_where_unread(self):
        """Make a function that returns its own left operand return nothing where no use reads that."""
        for function, owner, _name in self.called.values():
            if id(function) in self.read or not _returns_reference(function):
                continue
            if not _returns_operand(function, owner):
                continue
            for node in walk(function.body):
                if isinstance(node, ReturnNode):
                    node.value = None
            body = _statements(function.body)
            if body and isinstance(body[-1], ReturnNode):
                body = body[:-1]
            function.body = body
            function.return_type = "void"


def _returns_operand(function, owner):
    """Whether every ``return`` of ``function`` gives its left operand."""
    first = "*this" if owner else parameter_name((function.params or [None])[0])
    returns = [node for node in walk(function.body) if isinstance(node, ReturnNode)]
    return bool(returns) and all(_names(node.value, first) for node in returns)


def sequence_effects(language, effects, value):
    """``value`` after the expressions ``effects``, as C's comma operator writes it."""
    more, (value,) = _effects([value])
    nodes = [*effects, *more, value]
    if language == "CUDA":
        result = FunctionCallNode("cuda_comma_expression", nodes)
    else:
        result = nodes[0]
        for node in nodes[1:]:
            result = BinaryOpNode(result, ",", node)
    result.record_effects = (nodes[:-1], value)
    return result


def _effects(operands):
    """The calls that :meth:`_Operators.sequence` put before the first of ``operands``, and the operands without them."""
    effects = getattr(operands[0], "record_effects", None)
    if not effects:
        return [], operands
    return list(effects[0]), [effects[1], *operands[1:]]


def _trailing(elements):
    """How many of the last ``elements`` have no value."""
    count = 0
    while count < len(elements) and elements[-1 - count] is None:
        count += 1
    return count


class _Members:
    """A structure of one member, to ask what an object of it holds."""

    name = None

    def __init__(self, member):
        self.members = [member]


def _is_empty_call(value, vtype):
    """Whether ``value`` is ``V()`` or ``V{}`` for the type ``vtype``."""
    return (
        isinstance(value, FunctionCallNode) and value.name == vtype and not value.args
    )


def _names(value, name):
    if name == "*this":
        return (
            isinstance(value, UnaryOpNode)
            and value.op == "*"
            and value.operand == "this"
        )
    return value == name


def _constness(methods):
    """Whether the functions of each name in ``methods`` are ``const``."""
    found = {}
    for method in methods:
        is_const = bool(getattr(method, "struct_method_is_const", False))
        found.setdefault(str(method.name), set()).add(is_const)
    return found


def _is_pure(node):
    return not any(
        isinstance(item, (AssignmentNode, FunctionCallNode))
        or (isinstance(item, UnaryOpNode) and ("++" in item.op or "--" in item.op))
        for item in walk(node)
    )


def _count(node, name):
    if isinstance(node, str):
        return int(node == name)
    return sum(
        text == name
        for item in walk(node)
        for field, value in vars(item).items()
        if field != "member"
        for text in (value if isinstance(value, (list, tuple)) else [value])
        if isinstance(text, str)
    )


def _placed(node, given, receiver, fields, methods):
    """``node`` with the operands of a call for the parameters and the receiver for ``this``."""

    def replaced(value):
        if isinstance(value, str):
            if value in given:
                return copy.deepcopy(given[value])
            if receiver is not None and value in fields:
                return MemberAccessNode(copy.deepcopy(receiver), value)
            return value
        if isinstance(value, (list, tuple)):
            return type(value)(replaced(item) for item in value)
        if not hasattr(value, "__dict__"):
            return value
        if receiver is not None:
            if _names(value, "*this"):
                return copy.deepcopy(receiver)
            if (
                isinstance(value, MemberAccessNode)
                and value.object == "this"
                and value.is_pointer
            ):
                return MemberAccessNode(copy.deepcopy(receiver), value.member)
            if isinstance(value, FunctionCallNode) and value.name in methods:
                value.name = MemberAccessNode(copy.deepcopy(receiver), value.name)
                value.args = replaced(value.args)
                return value
        for field, item in list(vars(value).items()):
            if field not in ("member", "op", "operator", "target_type"):
                setattr(value, field, replaced(item))
        return value

    return replaced(node)


def _is_componentwise(function, operator):
    """Whether ``function`` applies ``operator`` to each component, as CrossGL's operator on vectors does."""
    names = [parameter_name(item) for item in function.params or []]
    vectors = [
        _VECTOR.fullmatch(type_words(parameter_type(item))) is not None
        for item in function.params or []
    ]
    size = max(
        (
            int(type_words(parameter_type(item))[-1])
            for item, vector in zip(function.params, vectors)
            if vector
        ),
        default=0,
    )
    statements = _statements(function.body)
    lanes = "xyzw"[:size]

    def lane(index, component):
        name = names[index]
        return f"{name}.{component}" if vectors[index] else name

    binary = operator[:-1] if operator.endswith("=") and operator not in _BINARY else ""
    if binary:
        if statements and isinstance(statements[-1], ReturnNode):
            if statements[-1].value != names[0]:
                return False
            statements = statements[:-1]
        if len(statements) == 1:
            node = statements[0]
            return (
                isinstance(node, AssignmentNode)
                and node.left == names[0]
                and _spelled(node.right) == f"({names[0]} {binary} {names[1]})"
            )
        return [_spelled(item) for item in statements] == [
            f"{lane(0, c)} {operator} {lane(1, c)}" for c in lanes
        ]
    if len(statements) != 1 or not isinstance(statements[0], ReturnNode):
        return False
    value = statements[0].value
    if not isinstance(value, FunctionCallNode) or not str(value.name).startswith(
        "make_"
    ):
        return False
    if len(names) == 1:
        expected = [f"({operator}{lane(0, c)})" for c in lanes]
    else:
        expected = [f"({lane(0, c)} {operator} {lane(1, c)})" for c in lanes]
    return [_spelled(item) for item in value.args or []] == expected


def _spelled(node):
    if isinstance(node, str):
        return node
    if isinstance(node, MemberAccessNode):
        return f"{_spelled(node.object)}.{node.member}"
    if isinstance(node, BinaryOpNode):
        return f"({_spelled(node.left)} {node.op} {_spelled(node.right)})"
    if isinstance(node, UnaryOpNode):
        return f"({node.op}{_spelled(node.operand)})"
    if isinstance(node, AssignmentNode):
        return f"{_spelled(node.left)} {node.operator} {_spelled(node.right)}"
    return "?"
