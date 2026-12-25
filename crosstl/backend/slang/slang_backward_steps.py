"""The steps of a differentiable function, each with one operation: what the backward mode runs in both directions.

A :class:`Value` never changes once it is computed. A :class:`Variable` does, so every read of one is a value of its own
that stays valid after the variable changed::

    x = x * sin(y);       t = x;  t_2 = sin(y);  t_3 = t * t_2;  x <- t_3
"""

from __future__ import annotations

import copy

from .slang_derivative_rules import PARTIALS, WITHOUT_DERIVATIVE
from .slang_derivative_scope import DerivativeScope, root_of
from .slang_object_nodes import (
    ObjectProblem,
    nodes_below,
    reference,
)
from .slang_object_values import evaluated
from .slang_single_exit import Repeat, SingleExit, statements_of
from .slang_type_names import array_element
from .SlangAst import (
    ArrayAccessNode,
    AssignmentNode,
    ASTNode,
    BinaryOpNode,
    BlockNode,
    CastNode,
    ForNode,
    FunctionCallNode,
    IfNode,
    InitializerListNode,
    MemberAccessNode,
    MethodCallNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
    VectorConstructorNode,
)

__all__ = [
    "Call",
    "Choice",
    "Declare",
    "Effect",
    "Loop",
    "Place",
    "Steps",
    "Store",
    "Value",
    "Variable",
]

# Built-in functions with a rule in the backward mode besides the ones that work component by component.
PRODUCTS = frozenset({"dot", "cross", "mul", "transpose", "select"})
_WRITERS = frozenset({"sincos", "modf", "frexp"})
_CONSTANT = (BinaryOpNode, UnaryOpNode, CastNode, VectorConstructorNode)


class Value:
    """The result of one operation. ``args`` are values, literals or places; ``node`` is an expression without rule."""

    def __init__(self, op, name, kind, args=(), node=None, detail=None):
        self.op = op
        self.name = name
        self.kind = kind
        self.args = list(args)
        self.node = node
        self.detail = detail
        self.is_active = False
        self.block = None


class Variable:
    """A local variable or parameter that changes."""

    def __init__(self, name, kind, is_active):
        self.name = name
        self.kind = kind
        self.is_active = is_active
        self.block = None


class Place:
    """``root.member[index]``: ``steps`` are member names and values used as an index."""

    def __init__(self, root, steps, kind):
        self.root = root
        self.steps = steps
        self.kind = kind


class Declare:
    def __init__(self, variable):
        self.variable = variable


class Store:
    def __init__(self, place, value):
        self.place = place
        self.value = value


class Effect:
    """A statement without derivative. The places it writes lose theirs."""

    def __init__(self, node, written):
        self.node = node
        self.written = written


class Choice:
    def __init__(self, condition, first, second):
        self.condition = condition
        self.first = first
        self.second = second


class Loop:
    def __init__(self, condition, body, limit, count):
        self.condition = condition
        self.body = body
        self.limit = limit
        self.count = count


class Call:
    """A call of a differentiable function: one value or place per parameter, and the value it returns."""

    def __init__(self, function, arguments, result):
        self.function = function
        self.arguments = arguments
        self.result = result


class Block(list):
    """Steps that run one after the other. ``loops`` are the loops around them."""

    def __init__(self, loops=(), parent=None):
        super().__init__()
        self.loops = tuple(loops)
        self.parent = parent


class Steps(DerivativeScope):
    """Turns the body of ``function`` into steps."""

    def __init__(self, importer, function, made):
        super().__init__(importer, function, made)
        self.known = {}  # name -> Value or Variable
        self.top = self.block = Block()

    def steps(self):
        self.unique_names(self.body, {})
        exits = SingleExit(self.fresh, self.declare, self.limit)
        kind = self.importer.resolved(self.function.return_type)
        body = exits.function(self.body, kind)
        self.writes = self.count_writes(body)
        for parameter in self.function.params:
            self.parameter(parameter)
        self.statements(body)
        return self.known.get(exits.result)

    # ------------------------------------------------------------ names

    def unique_names(self, node, names):
        """Give every local variable a name of its own and tell the importer its type."""
        if isinstance(node, list):
            for index, item in enumerate(node):
                node[index] = self.unique_names(item, names)
            return node
        if not isinstance(node, ASTNode):
            return node
        if isinstance(node, VariableNode):
            if node.vtype:
                self.declared_name(node, names)
            elif node.name in names:
                return reference(names[node.name])
            return node
        if isinstance(node, AssignmentNode) and getattr(node.left, "vtype", None):
            node.right = self.unique_names(node.right, names)
            self.declared_name(node.left, names)
            return node
        is_scope = isinstance(node, (BlockNode, ForNode))
        inner = dict(names) if is_scope else names
        for field, value in list(vars(node).items()):
            if field in ("default", "statements") and not isinstance(node, BlockNode):
                continue
            if isinstance(value, (ASTNode, list)):
                scope = dict(inner) if field.endswith("body") else inner
                setattr(node, field, self.unique_names(value, scope))
        return node

    def declared_name(self, node, names):
        for index, size in enumerate(getattr(node, "array_sizes", None) or []):
            if isinstance(size, ASTNode):
                node.array_sizes[index] = self.unique_names(size, names)
        kind = self.importer.resolved(self.importer.member_type(node))
        name = node.name
        if self.importer.scopes[-1].get(name) is not None:
            name = self.fresh(name)
        names[node.name] = name
        node.name = name
        node.vtype, node.array_sizes = kind, []
        self.declare(name, kind)

    def count_writes(self, body):
        """``{variable: number of statements that may change it}``."""
        counts = {}

        def add(node):
            root = root_of(node)
            if root is not None:
                counts[root.name] = counts.get(root.name, 0) + 1

        for node in nodes_below(body):
            if isinstance(node, AssignmentNode):
                if getattr(node.left, "vtype", None):
                    counts[node.left.name] = counts.get(node.left.name, 0) + 1
                else:
                    add(node.left)
            elif isinstance(node, UnaryOpNode) and "CREMENT" in node.op:
                add(node.operand)
            elif isinstance(node, (FunctionCallNode, MethodCallNode)):
                for item in self.written_arguments(node):
                    add(item)
        return counts

    def written_arguments(self, node):
        called = self.called(node)
        if called is not None:
            return [
                item
                for parameter, item in zip(called[0].params, called[1])
                if set(parameter.qualifiers or []) & {"out", "inout"}
            ]
        if isinstance(node, MethodCallNode):
            return node.args
        if node.name in _WRITERS:
            return node.args[1:]
        if str(node.name).startswith("Interlocked"):
            return node.args
        return []

    def limit(self, node):
        written = getattr(node, "max_iters", None)
        if written is not None:
            text = getattr(written, "name", written)
            return evaluated(str(text), self.importer.constant)
        return self.constant_trips(node)[0]

    def constant_trips(self, node):
        """``(most iterations, None)`` of ``for (int i = a; i < b; i += c)`` with constants."""
        nothing = None, None
        start, test, update = (
            getattr(node, field, None) for field in ("init", "condition", "update")
        )
        if not isinstance(start, AssignmentNode) or not isinstance(test, BinaryOpNode):
            return nothing
        name = start.left.name
        first, last = self.number(start.right), self.number(test.right)
        if getattr(test.left, "name", None) != name or None in (first, last):
            return nothing
        step = None
        if isinstance(update, UnaryOpNode) and "CREMENT" in update.op:
            step = 1 if "INC" in update.op else -1
        elif isinstance(update, AssignmentNode) and update.operator in ("+=", "-="):
            step = self.number(update.right)
            if step is not None and update.operator == "-=":
                step = -step
        if (
            not step
            or getattr(
                getattr(update, "operand", getattr(update, "left", None)), "name", None
            )
            != name
        ):
            return nothing
        if test.op in ("<=", ">="):
            last += 1 if test.op == "<=" else -1
        elif test.op not in ("<", ">", "!="):
            return nothing
        return max(0, -((first - last) // step)), None

    def number(self, node):
        if isinstance(node, CastNode):
            return self.number(node.expression)
        text = node if isinstance(node, str) else getattr(node, "name", None)
        if isinstance(node, UnaryOpNode) and node.op == "-":
            inner = self.number(node.operand)
            return None if inner is None else -inner
        if text is None or self.is_local(text):
            return None
        value = evaluated(str(text), self.importer.constant)
        return value if type(value) is int else None

    # ------------------------------------------------------------ steps

    def add(self, step):
        self.block.append(step)
        return step

    def value(self, op, kind, args=(), node=None, detail=None, name=None, active=None):
        made = Value(op, name or self.fresh("t"), kind, args, node, detail)
        made.is_active = self.differential(kind) is not None and (
            any(self.active(item) for item in args) if active is None else active
        )
        made.block = self.block
        self.declare(made.name, kind)
        self.known[made.name] = made
        return self.add(made)

    def active(self, item):
        if isinstance(item, Place):
            return item.root.is_active and self.differential(item.kind) is not None
        return isinstance(item, (Value, Variable)) and item.is_active

    def nested(self, statements, loops=()):
        saved = self.block
        self.block = Block((*saved.loops, *loops), saved)
        self.statements(statements)
        made, self.block = self.block, saved
        return made

    def parameter(self, parameter):
        kind = self.importer.resolved(self.importer.member_type(parameter))
        active = self.importer.has_differential(parameter)
        written = set(parameter.qualifiers or []) & {"out", "inout"}
        if written or self.writes.get(parameter.name):
            made = Variable(parameter.name, kind, active)
            made.block = self.top
        else:
            made = Value("parameter", parameter.name, kind)
            made.is_active, made.block = active, self.top
        made.parameter = parameter
        self.known[parameter.name] = made

    # ------------------------------------------------------------ statements

    def statements(self, items):
        for item in statements_of(items):
            self.statement(item)

    def statement(self, node):
        if isinstance(node, VariableNode) and node.vtype:
            self.variable(node)
        elif isinstance(node, AssignmentNode):
            self.assignment(node)
        elif isinstance(node, IfNode):
            condition = self.expression(node.condition, "bool")
            first = self.nested(node.if_body)
            self.add(Choice(condition, first, self.nested(node.else_body)))
        elif isinstance(node, Repeat):
            count = self.fresh("i")
            self.declare(count, "int")
            made = Loop(node.condition, None, node.limit, count)
            made.body = self.nested(node.body, [made])
            self.add(made)
        elif isinstance(node, BlockNode):
            self.statements(node.statements)
        elif isinstance(node, (FunctionCallNode, MethodCallNode)):
            if self.differentiable_call(node) is not None or node.name == "sincos":
                self.expression(node)
            else:
                self.effect(node)
        else:
            self.effect(node)

    def effect(self, node):
        self.add(Effect(node, self.written_places(node)))

    def written_places(self, node):
        written = []
        for item in nodes_below(node):
            if isinstance(item, (FunctionCallNode, MethodCallNode)):
                written.extend(
                    self.place(argument)
                    for argument in self.written_arguments(item)
                    if root_of(argument) is not None
                )
        return [item for item in written if item is not None]

    def variable(self, node):
        if self.writes.get(node.name, 0) == 1:
            # The one statement that gives it its value declares it.
            self.known[node.name] = node
            node.block = self.block
            return None
        made = Variable(
            node.name, node.vtype, self.differential(node.vtype) is not None
        )
        made.block = self.block
        self.known[node.name] = made
        self.add(Declare(made))
        return made

    def assignment(self, node):
        left, right = node.left, node.right
        if isinstance(left, VariableNode):
            waiting = self.known.get(left.name)
            if left.vtype and self.writes.get(left.name) == 1:
                self.named_value(left.name, left.vtype, right)
                return
            if isinstance(waiting, VariableNode):
                if waiting.block is self.block and node.operator == "=":
                    self.named_value(left.name, waiting.vtype, right)
                    return
                self.writes[left.name] = 2
                self.late_variable(waiting)
            elif left.vtype:
                self.variable(left)
        kind = self.needed_kind(left)
        if left.__class__ is VariableNode and left.vtype:
            left = reference(left.name)
        if node.operator != "=":
            right = BinaryOpNode(copy.deepcopy(left), node.operator[:-1], right)
        value = self.expression(right, kind)
        place = self.place(left)
        if place is None:
            # Memory of the module, such as a buffer.
            self.add(Effect(AssignmentNode(left, self.name_of(value)), []))
            return
        self.add(Store(place, value))

    def late_variable(self, node):
        """Declare a variable that turned out to be written in another block than its own."""
        made = Variable(
            node.name, node.vtype, self.differential(node.vtype) is not None
        )
        made.block = node.block
        self.known[node.name] = made
        node.block.append(Declare(made))

    def named_value(self, name, kind, node):
        """The value ``name`` of a variable written once."""
        value = self.expression(node, kind, name)
        if isinstance(value, Value) and value.name == name:
            return
        self.value("same", kind, [value], name=name)

    def name_of(self, value):
        return (
            reference(value.name) if isinstance(value, Value) else copy.deepcopy(value)
        )

    # ------------------------------------------------------------ places

    def place(self, node):
        """The place a path leads to, or ``None`` when it does not start at a local variable or value."""
        root = root_of(node)
        found = None if root is None else self.known.get(root.name)
        if isinstance(found, VariableNode):
            self.writes[found.name] = 2
            self.late_variable(found)
            found = self.known[found.name]
        if found is None:
            return None
        steps = []

        def walk(item):
            if isinstance(item, MemberAccessNode):
                walk(item.object)
                steps.append(item.member)
            elif isinstance(item, ArrayAccessNode):
                walk(item.array)
                steps.append([self.expression(item.index)])

        walk(node)
        return Place(found, steps, self.needed_kind(node))

    # ------------------------------------------------------------ expressions

    def is_active_node(self, node):
        """Whether the value of ``node`` depends on something with a differential."""
        for item in nodes_below(node):
            if isinstance(item, VariableNode) and not item.vtype:
                found = self.known.get(item.name)
                if isinstance(found, (Value, Variable)) and found.is_active:
                    return True
            elif isinstance(item, (FunctionCallNode, MethodCallNode)):
                if self.differentiable_call(item) is not None:
                    return True
        return False

    def differentiable_call(self, node):
        called = self.called(node)
        if called is None or not self.importer.is_differentiable(called[0]):
            return None
        return called

    def is_constant_node(self, node):
        if isinstance(node, str):
            return True
        if isinstance(node, VariableNode):
            found = self.known.get(node.name)
            return isinstance(found, Value) and found.op == "parameter"
        if isinstance(node, FunctionCallNode):
            return self.converted_call(node) is not None and all(
                self.is_constant_node(item) for item in node.args
            )
        if isinstance(node, CastNode):
            return self.is_constant_node(node.expression)
        if isinstance(node, VectorConstructorNode):
            return all(self.is_constant_node(item) for item in node.args)
        if isinstance(node, UnaryOpNode):
            return node.op in ("-", "+", "!") and self.is_constant_node(node.operand)
        if isinstance(node, MemberAccessNode):
            return self.is_constant_node(node.object)
        return False

    def expression(self, node, expected=None, name=None):
        """The value of an expression: a literal, a :class:`Value`, or a new one called ``name``."""
        if isinstance(node, str):
            return node
        if isinstance(node, AssignmentNode):
            self.assignment(node)
            node = node.left
        kind = self.kind(node) or expected
        if isinstance(node, InitializerListNode):
            kind = expected
        if kind is None:
            raise ObjectProblem(
                f"an expression of unknown type in the derivative of '{self.function.name}'"
            )
        if kind != "void" and (
            self.differential(kind) is None or not self.is_active_node(node)
        ):
            return self.without_rule(node, expected or kind, name)
        if isinstance(node, VariableNode):
            found = self.known.get(node.name)
            if isinstance(found, Value):
                return found
        if root_of(node) is not None:
            place = self.place(node)
            op = "view" if isinstance(place.root, Value) else "read"
            return self.value(op, place.kind, [place], name=name)
        if isinstance(node, (MemberAccessNode, ArrayAccessNode)):
            return self.part(node, name)
        if isinstance(node, BinaryOpNode):
            args = [self.expression(node.left), self.expression(node.right)]
            if node.op not in ("+", "-", "*", "/"):
                raise ObjectProblem(f"the derivative of the operator '{node.op}'")
            return self.value("binary", kind, args, detail=node.op, name=name)
        if isinstance(node, UnaryOpNode):
            args = [self.expression(node.operand)]
            if node.op not in ("-", "+"):
                raise ObjectProblem(f"the derivative of the operator '{node.op}'")
            return self.value(
                "same" if node.op == "+" else "negate", kind, args, name=name
            )
        if isinstance(node, TernaryOpNode):
            return self.selection(node, kind, name)
        if isinstance(node, InitializerListNode):
            return self.construction(node, kind, node.elements, name)
        built = self.converted_call(node)
        if built is not None:
            return self.construction(node, *built, name)
        return self.call(node, kind, name)

    def without_rule(self, node, kind, name):
        """A value whose differential is zero, computed by the expression itself."""
        if isinstance(node, VariableNode):
            found = self.known.get(node.name)
            if isinstance(found, Value):
                return found
        if self.is_constant_node(node):
            return self.value("constant", kind, node=node, name=name, active=False)
        written = any(
            self.written_arguments(item)
            for item in nodes_below(node)
            if isinstance(item, (FunctionCallNode, MethodCallNode))
        )
        made = self.value("opaque", kind, node=node, name=name, active=False)
        if written:
            made.detail = self.written_places(node)
        return made

    def part(self, node, name):
        """A member or element of a value that is not a variable."""
        steps = []
        while isinstance(node, (MemberAccessNode, ArrayAccessNode)):
            if isinstance(node, MemberAccessNode):
                steps.insert(0, node.member)
                node = node.object
            else:
                steps.insert(0, [node.index])
                node = node.array
        owner = self.expression(node)
        path, made = reference(owner.name), []
        for step in steps:
            if isinstance(step, list):
                path = ArrayAccessNode(path, step[0])
                made.append([self.expression(step[0])])
            else:
                path = MemberAccessNode(path, step)
                made.append(step)
        kind = self.needed_kind(path)
        return self.value("view", kind, [Place(owner, made, kind)], name=name)

    def selection(self, node, kind, name):
        condition = self.expression(node.condition, "bool")
        arms = node.true_expr, node.false_expr
        if all(isinstance(item, str) or root_of(item) is not None for item in arms):
            values = [self.expression(item, kind) for item in arms]
            return self.value("choose", kind, [condition, *values], name=name)
        # A branch leaves out the differential of the arm not taken, which can be infinite.
        made = Variable(self.fresh("chosen"), kind, True)
        made.block = self.block
        self.declare(made.name, kind)
        self.known[made.name] = made
        self.writes[made.name] = 2
        self.add(Declare(made))
        first, second = (
            self.nested([AssignmentNode(reference(made.name), item)]) for item in arms
        )
        self.add(Choice(condition, first, second))
        return self.value("read", kind, [Place(made, [], kind)], name=name)

    def construction(self, node, kind, parts, name):
        element = array_element(kind)
        struct = self.importer.struct_of(kind)
        if element is not None:
            kinds = [element] * len(parts)
        elif struct is not None:
            kinds = [
                self.importer.resolved(self.importer.member_type(item))
                for item in self.importer.fields(struct)
            ]
        else:
            kinds = [None] * len(parts)
        args = [self.expression(item, own) for item, own in zip(parts, kinds)]
        if isinstance(node, CastNode) and self.kind(node.expression) == kind:
            return self.value("same", kind, args, name=name)
        return self.value("build", kind, args, node=node, name=name)

    def call(self, node, kind, name):
        called = self.differentiable_call(node)
        if called is not None:
            return self.user_call(node, *called, kind, name)
        function = str(getattr(node, "name", ""))
        if function == "detach" or function in WITHOUT_DERIVATIVE:
            return self.without_rule(node, kind, name)
        if self.called(node) is not None or isinstance(node, MethodCallNode):
            return self.without_rule(node, kind, name)
        if function == "sincos":
            angle = self.expression(node.args[0])
            for target, item in zip(node.args[1:], ("sin", "cos")):
                own = self.value("builtin", angle.kind, [angle], detail=item)
                self.add(Store(self.place(target), own))
            return None
        source = self.importer.source_function(function, self.kind(node.args[0]))
        if source is not None:
            return self.user_call(node, source, node.args, kind, name)
        if function not in PARTIALS and function not in PRODUCTS:
            if hasattr(node, "is_constant"):
                return self.without_rule(node, kind, name)
            raise ObjectProblem(f"the derivative of the built-in function '{function}'")
        args = [self.expression(item) for item in node.args]
        return self.value("builtin", kind, args, detail=function, name=name)

    def user_call(self, node, function, arguments, kind, name):
        made = []
        for parameter, item in zip(function.params, arguments):
            qualifiers = set(parameter.qualifiers or [])
            own = self.importer.resolved(self.importer.member_type(parameter))
            if not qualifiers & {"out", "inout"}:
                made.append((self.expression(item, own), None))
                continue
            place = self.place(item)
            if place is None or place.kind != own:
                raise ObjectProblem(
                    f"the derivative of a call that writes '{function.name}' to another type or to a buffer"
                )
            before = None
            if "inout" in qualifiers:
                before = self.value("read", own, [place])
            made.append((before, place))
        result = None
        if kind != "void":
            result = Value("result", name or self.fresh("t"), kind)
            result.is_active = self.differential(
                kind
            ) is not None and "no_diff" not in (function.qualifiers or [])
            result.block = self.block
            self.declare(result.name, kind)
            self.known[result.name] = result
        self.add(Call(function, made, result)).node = node
        return result
