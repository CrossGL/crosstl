"""Expressions rewritten for a type that the target lacks, by the types they had in the program.

:class:`TypeLegalizer` walks a whole program and gives every value of one family of types another form: 64-bit integers
become pairs of words (:mod:`.wide_integers`), and ``double`` its 64 bits (:mod:`.software_doubles`). It rewrites from
the top down. The scope knows the types that names had before, so the type of an expression is read before its parts
change, and :meth:`TypeLegalizer.take` converts a value to the type that its place wants. Declarations get their new
types last (:meth:`TypeLegalizer.retype`).

A subclass says which types it replaces, how it writes a conversion, a literal, an operator and a call of a built-in
function, and what it refuses.
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod

from .. import ast as A
from .builtin_definitions import value_spelling
from .hub_types import (
    BOOL,
    TypeScope,
    call_name,
    element_type_node,
    iter_functions,
    iter_structs,
    type_from_name,
    type_from_node,
)
from .overloaded_functions import fitting_overloads
from .rewrite import (
    call,
    child_slots,
    clone,
    field_slots,
    get_child,
    is_pure,
    set_child,
)
from .scoped_walk import entry_declarations, parameter_type

__all__ = ["BUFFER_CALLS", "LegalizedScope", "TypeLegalizer", "mentions", "nested_type"]

TYPE_FIELDS = (
    "var_type",
    "param_type",
    "return_type",
    "member_type",
    "const_type",
    "target_type",
    "constructor_type",
)
_ALIASES = {"var_type": "vtype", "param_type": "vtype", "member_type": "vtype"}
_NESTED_TYPES = ("element_type", "pointee_type", "referenced_type")
_STEPS = {"++": "+", "--": "-"}
_STATEMENT_FIELDS = frozenset(
    {
        "statements",
        "body",
        "then_branch",
        "else_branch",
        "if_body",
        "else_body",
        "else_if_bodies",
    }
)
_CONDITION_FIELDS = frozenset({"condition", "if_condition", "else_if_conditions"})
# Memory intrinsics: the position of the index and of the stored value.
BUFFER_CALLS = {
    "buffer_load": (1, None),
    "buffer_store": (1, 2),
    "workgroupUniformLoad": (None, None),
}


class LegalizedScope(TypeScope):
    """Expression types that know the structures that expressions give."""

    def node_type(self, expr):
        known = super().node_type(expr)
        if known is not None:
            return known
        if isinstance(expr, A.FunctionCallNode):
            # ``s.Load<Item>(16).key >> 32`` reads a member of the structure that a function returns.
            return self._returned(expr)
        if isinstance(expr, A.TernaryOpNode):
            return self.node_type(expr.true_expr) or self.node_type(expr.false_expr)
        if isinstance(expr, A.AssignmentNode):
            return self.node_type(expr.target)
        if isinstance(expr, A.CommaExpressionNode):
            return self.node_type(expr.expressions[-1])
        return None

    def _returned(self, expr):
        name = call_name(expr)
        if name not in self.functions:
            return None
        if name not in self.overloads:
            return self.functions[name]
        types = {
            repr(function.return_type): function.return_type
            for function in fitting_overloads(self.overloads[name], expr, self)
        }
        return next(iter(types.values())) if len(types) == 1 else None


class TypeLegalizer(ABC):
    """Rewrites the values of the types of one program that :meth:`replaces` names."""

    scope_type = LegalizedScope
    # What a refusal calls a value of the replaced types.
    noun = ""

    def __init__(self, program, target):
        self.program = program
        self.target = target
        self.scope = self.scope_type(program)
        self.functions = {}
        for function in iter_functions(program):
            if isinstance(function, A.FunctionNode):
                self.functions.setdefault(function.name, []).append(function)
        self.entry_declarations = entry_declarations(program)
        self.return_type = None
        self.required = set()
        # The known values of program variables, which the initializers of later ones may read.
        self.initial_values = {}
        self.at_program_scope = False

    # What a subclass defines ------------------------------------------------------------------------------------
    @abstractmethod
    def replaces(self, value) -> bool:
        """Whether ``value``, a :class:`HubType` or ``None``, is a type that the pass replaces."""

    @abstractmethod
    def replaced(self, node):
        """The new form of a type node, or ``None`` when it holds no replaced type."""

    @abstractmethod
    def spelling(self, value) -> str:
        """The name of the replaced type ``value`` in CrossGL."""

    @abstractmethod
    def refuse(self, what, node=None):
        """Raise the refusal of ``what``, found at ``node``."""

    @abstractmethod
    def known_value(self, expr):
        """The value of a rewritten constant expression, or ``None``."""

    @abstractmethod
    def constant(self, value):
        """The rewritten constant of a value that :meth:`known_value` gives."""

    @abstractmethod
    def from_literal(self, expr, wanted):
        """The literal ``expr`` rewritten as a value of the replaced type ``wanted``, or ``None``."""

    @abstractmethod
    def converted(self, expr, known, wanted, node):
        """The rewritten ``expr`` of type ``known`` as a ``wanted``; at least one of them is a replaced type."""

    @abstractmethod
    def computes(self, name) -> bool:
        """Whether ``name`` is a helper function, which no module constant may call."""

    def uncomputed(self, node):
        """The program variable ``node`` has an initializer that calls a helper function."""
        self.refuse(
            f"the value of '{node.name}', which is not a constant of known value", node
        )

    # The program ------------------------------------------------------------------------------------------------
    def rewrite_program(self):
        program, scope = self.program, self.scope
        for constant in getattr(program, "constants", None) or []:
            scope.declare(constant.name, constant.const_type)
            self.initializer(constant, "const_type", "value", constant=True)
        self.variables(getattr(program, "global_variables", None), constant=True)
        for cbuffer in getattr(program, "cbuffers", None) or []:
            scope.declare_cbuffer(cbuffer)
        for struct in iter_structs(program):
            for member in getattr(struct, "members", None) or []:
                if isinstance(member, A.StructMemberNode):
                    self.initializer(member, "member_type", "default_value")
        for function in getattr(program, "functions", None) or []:
            self.function(function)
        stages = getattr(program, "stages", None) or {}
        for stage in stages.values() if isinstance(stages, dict) else stages:
            scope.push()
            self.variables(getattr(stage, "local_variables", None), constant=True)
            for cbuffer in getattr(stage, "local_cbuffers", None) or []:
                scope.declare_cbuffer(cbuffer)
            for function in getattr(stage, "local_functions", None) or []:
                self.function(function)
            self.function(getattr(stage, "entry_point", None))
            scope.pop()

    def variables(self, variables, constant=False):
        for variable in variables or []:
            self.scope.declare(variable.name, variable.var_type)
            self.scope.declare_block_members(variable)
            self.initializer(variable, "var_type", "initial_value", constant=constant)

    def function(self, function):
        if not isinstance(function, A.FunctionNode) or function.body is None:
            return
        self.scope.push()
        for declared in self.entry_declarations.get(function.name, ()):
            if isinstance(declared, A.VariableNode):
                self.scope.declare(declared.name, declared.var_type)
                self.scope.declare_block_members(declared)
            else:
                self.scope.declare_cbuffer(declared)
        for parameter in function.parameters or []:
            self.scope.declare(parameter.name, parameter_type(parameter))
        previous, self.return_type = self.return_type, function.return_type
        if isinstance(function.body, list):
            function.body[:] = [self.statement(item) for item in function.body]
        else:
            self.visit(function.body)
        self.return_type = previous
        self.scope.pop()

    def retype(self):
        for node in self.program.walk():
            for field in TYPE_FIELDS:
                old = getattr(node, field, None)
                new = self.replaced(old)
                if new is None:
                    continue
                alias = _ALIASES.get(field)
                if alias and getattr(node, alias, None) is old:
                    setattr(node, alias, new)
                setattr(node, field, new)

    # Statements -------------------------------------------------------------------------------------------------
    def statement(self, node):
        """A statement; ``x++`` on its own becomes ``x = x + 1``."""
        inner = node.expression if isinstance(node, A.ExpressionStatementNode) else node
        if isinstance(inner, A.UnaryOpNode) and inner.op in _STEPS:
            if self.replaces(self.scope.infer(inner.operand)):
                one = A.LiteralNode(1, A.PrimitiveType("int"))
                step = A.AssignmentNode(inner.operand, one, _STEPS[inner.op] + "=")
                step.source_location = inner.source_location
                replacement = self.assignment(step)
                if inner is node:
                    return replacement
                set_child(node, "expression", None, replacement)
                return node
        return self.visit(node)

    def initializer(self, node, type_field, value_field, constant=False):
        value = getattr(node, value_field, None)
        if value is None:
            return
        declared = getattr(node, type_field, None)
        self.at_program_scope = constant
        value = self.listed_vector(value, declared)
        if isinstance(value, A.ArrayLiteralNode):
            self.elements(value, declared)
            replacement = value
        else:
            replacement = self.take(value, type_from_node(declared))
        self.at_program_scope = False
        if constant and self.known_value(replacement) is not None:
            self.initial_values[node.name] = self.known_value(replacement)
        if replacement is not value:
            set_child(node, value_field, None, replacement)
        if constant and any(
            isinstance(part, A.FunctionCallNode) and self.computes(call_name(part))
            for part in replacement.walk()
        ):
            self.uncomputed(node)

    def elements(self, literal, declared):
        element = element_type_node(declared) if declared is not None else None
        fields = self.scope.structs.get(str(getattr(declared, "name", "")))
        slots = list(child_slots(literal))
        fields = list(fields.values()) if fields and len(slots) <= len(fields) else []
        for place, slot in enumerate(slots):
            child = get_child(literal, *slot)
            if fields:
                element = fields[place]
            child = self.listed_vector(child, element)
            if isinstance(child, A.ArrayLiteralNode):
                self.elements(child, element)
                continue
            set_child(literal, *slot, self.take(child, type_from_node(element)))

    def listed_vector(self, expr, declared):
        """``{x, y}`` as the constructor of the vector it stands for."""
        wanted = type_from_node(declared)
        if not isinstance(expr, A.ArrayLiteralNode) or not self.replaces(wanted):
            return expr
        items = [get_child(expr, *slot) for slot in child_slots(expr)]
        zeros = wanted.lanes - len(items)
        if zeros < 0 or any(isinstance(item, A.ArrayLiteralNode) for item in items):
            return expr
        int_type = A.PrimitiveType("int")
        items += [A.LiteralNode(0, int_type) for _ in range(zeros)]
        return call(value_spelling(wanted), items)

    def assignment(self, node):
        value = self.listed_vector(node.value, self.scope.node_type(node.target))
        if value is not node.value:
            set_child(node, "value", None, value)
        if isinstance(node.value, A.ArrayLiteralNode):
            self.elements(node.value, self.scope.node_type(node.target))
            set_child(node, "target", None, self.visit(node.target))
            return node
        target_type = self.scope.infer(node.target)
        value_type = self.scope.infer(node.value)
        if not self.replaces(target_type) and not self.replaces(value_type):
            self.children(node)
            return node
        value = node.value
        if node.operator != "=":
            if not is_pure(node.target):
                self.refuse(
                    f"an update of a {self.noun} whose address has side effects", node
                )
            value = A.BinaryOpNode(clone(node.target), node.operator[:-1], value)
        value = self.take(value, target_type)
        replacement = A.AssignmentNode(self.visit(node.target), value)
        replacement.source_location = node.source_location
        return replacement

    # Expressions ------------------------------------------------------------------------------------------------
    def visit(self, node):
        """Rewrite ``node`` and return its replacement."""
        if isinstance(node, (A.FunctionNode, A.StructNode, A.LambdaNode)):
            return node
        if isinstance(node, A.IdentifierNode):
            if self.at_program_scope and node.name in self.initial_values:
                return self.constant(self.initial_values[node.name])
            return node
        if isinstance(node, A.BlockNode):
            self.scope.push()
            node.statements = [self.statement(item) for item in node.statements or []]
            self.scope.pop()
            return node
        if isinstance(node, A.ForNode):
            self.scope.push()
            for field in ("init", "condition", "body", "update"):
                for slot in list(field_slots(node, field)):
                    child = get_child(node, *slot)
                    if field == "condition":
                        child = self.take(child, BOOL)
                    elif field == "body":
                        child = self.visit(child)
                    else:
                        child = self.statement(child)
                    set_child(node, *slot, child)
            self.scope.pop()
            return node
        if isinstance(node, A.VariableNode):
            known = self.scope.infer(node.initial_value)
            untyped = node.var_type is None or (
                getattr(node.var_type, "name", None) == "auto"
            )
            declared = node.var_type
            if untyped and known is not None:
                # ``auto n = ulong(address) % 4`` and ``let x = 1.5lf``.
                declared = A.NamedType(value_spelling(known))
                if self.replaces(known):
                    node.var_type = declared
            self.initializer(node, "var_type", "initial_value")
            self.scope.declare(node.name, declared)
            return node
        if isinstance(node, A.AssignmentNode):
            return self.assignment(node)
        if isinstance(node, A.WaveOpNode) and any(
            self.replaces(self.scope.infer(item)) for item in node.arguments or []
        ):
            self.refuse(
                f"the subgroup operation '{node.operation}' on a {self.noun}", node
            )
        if isinstance(node, A.ReturnNode):
            if isinstance(node.value, A.ArrayLiteralNode):
                self.elements(node.value, self.return_type)
            elif node.value is not None:
                expected = type_from_node(self.return_type)
                set_child(node, "value", None, self.take(node.value, expected))
            return node
        if isinstance(node, A.SwitchNode):
            # A reader gives a label past the range of an int 64 bits, though the selector is a uint.
            selected = self.scope.infer(node.expression)
            for case in node.cases if selected is not None else ():
                if case.value is not None:
                    case.value = self.take(case.value, selected)
        rewrite = {
            A.LiteralNode: self.literal,
            A.UnaryOpNode: self.unary,
            A.BinaryOpNode: self.binary,
            A.TernaryOpNode: self.ternary,
            A.CastNode: self.cast,
            A.ConstructorNode: self.constructor,
            A.FunctionCallNode: self.function_call,
            A.ArrayAccessNode: self.index,
            A.MemberAccessNode: self.component,
            A.SwizzleNode: self.component,
        }.get(type(node))
        if rewrite is not None:
            return rewrite(node)
        self.children(node)
        return node

    def children(self, node):
        """Rewrite the children of a node that has no form of its own."""
        for field, key in list(child_slots(node)):
            child = get_child(node, field, key)
            if field in _STATEMENT_FIELDS:
                replacement = self.statement(child)
            elif field in _CONDITION_FIELDS:
                replacement = self.take(child, BOOL)
            elif isinstance(node, (A.ExpressionStatementNode, A.CommaExpressionNode)):
                replacement = self.visit(child)
            else:
                replacement = self.take(child, None)
            if replacement is not child:
                set_child(node, field, key, replacement)

    def take(self, expr, wanted):
        """``expr`` rewritten, and converted to ``wanted`` when either of the two is a replaced type."""
        known = self.scope.infer(expr)
        if self.replaces(wanted):
            literal = self.from_literal(expr, wanted)
            if literal is not None:
                return literal
        replacement = self.visit(expr)
        if not self.replaces(known) and not self.replaces(wanted):
            return replacement
        if known == wanted:
            return replacement
        if known is None or wanted is None:
            name = call_name(expr)
            what = f"a {self.noun} where the type of the value is not known"
            if name.startswith("imageAtomic"):
                what = f"the result of '{name}'"
            self.refuse(what, expr)
        return self.converted(replacement, known, wanted, expr)

    def cast(self, node):
        wanted = type_from_node(node.target_type)
        known = self.scope.infer(node.expression)
        if not self.replaces(known) and not self.replaces(wanted):
            self.children(node)
            return node
        return self.take(node.expression, wanted)

    def index(self, node):
        set_child(node, "array_expr", None, self.visit(node.array_expr))
        set_child(node, "index_expr", None, self.index_value(node.index_expr))
        return node

    def index_value(self, expr):
        return self.visit(expr)

    def component(self, node):
        field = "vector_expr" if isinstance(node, A.SwizzleNode) else "object_expr"
        set_child(node, field, None, self.visit(getattr(node, field)))
        return node

    # Calls ------------------------------------------------------------------------------------------------------
    def constructor(self, node):
        name = getattr(node.constructor_type, "name", None)
        if name in self.scope.structs and not node.named_arguments:
            node.arguments[:] = self.members(name, node.arguments)
            return node
        self.children(node)
        return node

    def members(self, name, arguments):
        types = list(self.scope.structs[name].values())
        result = []
        for position, argument in enumerate(arguments):
            declared = types[position] if position < len(types) else None
            if isinstance(argument, A.ArrayLiteralNode):
                self.elements(argument, declared)
                result.append(argument)
            else:
                result.append(self.take(argument, type_from_node(declared)))
        return result

    @staticmethod
    def with_arguments(node, arguments):
        node.arguments = arguments
        node.args = arguments
        return node

    def buffer_call(self, node, name, arguments):
        index, stored = BUFFER_CALLS[name]
        element = element_type_node(self.scope.node_type(arguments[0]))
        for position, argument in enumerate(arguments):
            if position == index:
                arguments[position] = self.index_value(argument)
            elif position == stored:
                arguments[position] = self.take(argument, type_from_node(element))
            else:
                arguments[position] = self.visit(argument)
        return self.with_arguments(node, arguments)

    def program_call(self, node, name, arguments):
        types = [self.scope.infer(argument) for argument in arguments]
        callee = self.callee(name, types, node)
        for position, argument in enumerate(arguments):
            declared = None
            if callee is not None and position < len(callee.parameters or []):
                parameter = callee.parameters[position]
                declared = parameter_type(parameter)
                writes = set(getattr(parameter, "qualifiers", None) or []) & {
                    "out",
                    "inout",
                }
                if writes or isinstance(declared, (A.ReferenceType, A.PointerType)):
                    place = self.visit(argument)
                    if isinstance(place, A.FunctionCallNode) and place is not argument:
                        self.refuse(f"a part of a vector that '{name}' writes", node)
                    arguments[position] = place
                    continue
            arguments[position] = self.take(argument, type_from_node(declared))
        return self.with_arguments(node, arguments)

    def callee(self, name, types, node):
        candidates = [
            function
            for function in self.functions[name]
            if len(function.parameters or []) == len(types)
        ]
        if len(candidates) <= 1:
            return candidates[0] if candidates else None
        fitting = fitting_overloads(candidates, node, self.scope)
        if len(fitting) == 1:
            return fitting[0]
        signatures = [
            [type_from_node(parameter_type(p)) for p in function.parameters]
            for function in candidates
        ]
        if not any(map(self.replaces, [*types, *sum(signatures, [])])):
            return None
        exact = [
            c for c, signature in zip(candidates, signatures) if signature == types
        ]
        if len(exact) != 1:
            self.refuse(f"the call of overloaded '{name}' with a {self.noun}", node)
        return exact[0]


def nested_type(node, replaced):
    """The type ``node`` with ``replaced`` applied to the types in it, or ``None`` when none of them changes."""
    changed = {}
    for field in _NESTED_TYPES:
        inner = replaced(getattr(node, field, None))
        if inner is not None:
            changed[field] = inner
    arguments = getattr(node, "generic_args", None)
    if arguments:
        inner = [replaced(argument) for argument in arguments]
        if any(item is not None for item in inner):
            changed["generic_args"] = [
                old if new is None else new for old, new in zip(arguments, inner)
            ]
    if not changed:
        return None
    duplicate = copy.copy(node)
    for field, value in changed.items():
        setattr(duplicate, field, value)
    return duplicate


def mentions(program, replaces) -> bool:
    """Whether a type, a literal or a call of ``program`` names a type for which ``replaces`` is true."""
    pending = []
    for node in program.walk():
        for field in (*TYPE_FIELDS, "literal_type"):
            declared = getattr(node, field, None)
            if declared is not None:
                pending.append(declared)
        if isinstance(node, A.FunctionCallNode):
            pending.append(call_name(node))
    seen = set()
    while pending:
        node = pending.pop()
        if isinstance(node, A.TypeNode):
            if id(node) in seen:
                continue
            seen.add(id(node))
            pending.extend(getattr(node, field, None) for field in _NESTED_TYPES)
            pending.extend(getattr(node, "generic_args", None) or [])
            known = type_from_node(node)
        else:
            known = type_from_name(node) if isinstance(node, str) else None
        if replaces(known):
            return True
    return False
