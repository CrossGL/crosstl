"""The forward mode of Slang's automatic differentiation.

Every variable with a differential gets a second one, and each statement that writes the first is preceded by one that
writes the second::

    float y = sin(x) * k;        float y_d = cos(x) * x_d * k;
                                 float y = sin(x) * k;
"""

from __future__ import annotations

import copy

from .slang_derivative_rules import (
    ONE,
    PARTIALS,
    WITHOUT_DERIVATIVE,
    choose,
    partial,
)
from .slang_derivative_scope import DerivativeScope, is_plain, root_of
from .slang_object_nodes import ObjectProblem, reference
from .slang_type_names import array_element
from .SlangAst import (
    ArrayAccessNode,
    AssignmentNode,
    BinaryOpNode,
    BlockNode,
    CastNode,
    DoWhileNode,
    ForNode,
    FunctionCallNode,
    IfNode,
    InitializerListNode,
    MemberAccessNode,
    MethodCallNode,
    ReturnNode,
    SwitchNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
    VectorConstructorNode,
    WhileNode,
)

__all__ = ["forward_body"]


def forward_body(importer, function, made):
    scope = _Forward(importer, function, made)
    try:
        return scope.build()
    finally:
        scope.close()


def member(node, name):
    return MemberAccessNode(copy.deepcopy(node), name)


class _Forward(DerivativeScope):
    def __init__(self, importer, function, made):
        super().__init__(importer, function, made)
        self.duals = {}  # variable -> the variable of its differential
        self.out = []
        self.written_back = []

    def build(self):
        for parameter, pair in zip(self.function.params, self.made.params):
            if not self.importer.has_differential(parameter):
                continue
            name, kind = parameter.name, self.importer.resolved(
                self.importer.member_type(parameter)
            )
            pair.name = self.fresh(f"dp_{name}")
            qualifiers = set(parameter.qualifiers or [])
            dual = self.dual_variable(name, kind)
            reads = "out" not in qualifiers
            for left, field in ((name, "p"), (dual, "d")):
                variable = VariableNode(
                    kind if field == "p" else self.differential(kind), left
                )
                value = member(reference(pair.name), field)
                self.out.append(AssignmentNode(variable, value) if reads else variable)
            if qualifiers & {"out", "inout"}:
                self.written_back.append((pair, name, dual))
        self.statements(self.body)
        if not self.out or not isinstance(self.out[-1], ReturnNode):
            self.write_back()
        return self.out

    def write_back(self):
        for pair, name, dual in self.written_back:
            self.out.append(
                AssignmentNode(
                    reference(pair.name),
                    FunctionCallNode(pair.vtype, [reference(name), reference(dual)]),
                )
            )

    def dual_variable(self, name, kind):
        self.duals[name] = made = self.fresh(f"d_{name}")
        self.declare(made, self.differential(kind))
        return made

    def temporary(self, node, kind, base="t"):
        """A variable that holds ``node``, which is written more than once."""
        if is_plain(node):
            return node
        name = self.fresh(base)
        self.declare(name, kind)
        self.out.append(AssignmentNode(VariableNode(kind, name), node))
        return reference(name)

    # ------------------------------------------------------------ statements

    def statements(self, items):
        for item in items:
            self.statement(item)

    def block(self, items):
        if items is None:
            return None
        if isinstance(items, BlockNode):
            items = items.statements
        elif not isinstance(items, list):
            items = [items]
        saved, self.out = (self.out, dict(self.duals)), []
        self.statements(items)
        made, (self.out, self.duals) = self.out, saved
        return made

    def statement(self, node):
        if isinstance(node, VariableNode) and node.vtype:
            self.declaration(node, None, node)
        elif isinstance(node, AssignmentNode):
            if isinstance(node.left, VariableNode) and node.left.vtype:
                self.declaration(node.left, node.right, node)
            else:
                self.assignment(node)
        elif isinstance(node, ReturnNode):
            self.returned(node)
        elif isinstance(node, BlockNode):
            self.out.append(BlockNode(self.block(node.statements)))
        elif isinstance(node, IfNode):
            node.condition = self.primal(node.condition)
            node.if_body = self.block(node.if_body)
            node.else_body = self.block(node.else_body)
            self.out.append(node)
        elif isinstance(node, SwitchNode):
            node.expression = self.primal(node.expression)
            for case in node.cases:
                case.body = case.statements = self.block(case.body)
            node.default_case = node.default = self.block(node.default_case)
            if getattr(node, "ordered_cases", None):
                node.ordered_cases = [
                    (
                        item
                        if any(item is case for case in node.cases)
                        else self.default_of(item, node.default_case)
                    )
                    for item in node.ordered_cases
                ]
            self.out.append(node)
        elif isinstance(node, (ForNode, WhileNode, DoWhileNode)):
            self.loop(node)
        elif isinstance(node, (FunctionCallNode, MethodCallNode)):
            made, _ = self.dual(node)
            if isinstance(made, (FunctionCallNode, MethodCallNode)):
                self.out.append(made)
        elif isinstance(node, UnaryOpNode) and "CREMENT" in node.op:
            self.out.append(node)
        else:
            self.out.append(node)

    def default_of(self, case, body):
        case.body = case.statements = body
        return case

    def loop(self, node):
        if isinstance(node, ForNode):
            if isinstance(node.init, AssignmentNode):
                declared = node.init.left
                if isinstance(declared, VariableNode) and declared.vtype:
                    kind = self.importer.resolved(self.importer.member_type(declared))
                    if self.differential(kind) is not None:
                        # The differential of the variable needs a statement of its own.
                        before = self.block([node.init])
                        node.init = None
                        inner = self.block([node])
                        self.out.append(BlockNode([*before, *inner]))
                        return
                    self.declare(declared.name, kind)
            update = self.block([node.update]) if node.update is not None else []
            if len(update) > 1:
                raise ObjectProblem(
                    f"the derivative of '{self.function.name}', whose loop steps a differentiable variable"
                )
        before = len(self.out)
        if node.condition is not None:
            node.condition = self.primal(node.condition)
        if len(self.out) > before:
            raise ObjectProblem(
                f"the derivative of '{self.function.name}', whose loop condition calls a differentiable function"
            )
        node.body = self.block(node.body)
        self.out.append(node)

    def declaration(self, variable, value, node):
        kind = self.importer.resolved(self.importer.member_type(variable))
        differential = self.differential(kind)
        if differential is None:
            if value is not None:
                node.right = self.primal(value)
            self.declare(variable.name, kind)
            self.duals.pop(variable.name, None)
            self.out.append(node)
            return
        difference = None
        if value is not None:
            node.right, difference = self.dual(value, kind)
        self.declare(variable.name, kind)
        name = self.dual_variable(variable.name, kind)
        self.out.append(
            AssignmentNode(
                VariableNode(differential, name),
                self.spread(difference, value, differential),
            )
        )
        self.out.append(node)

    def spread(self, difference, value, kind):
        """The differential of a value assigned to a variable of the differential type ``kind``."""
        return self.zero(kind) if difference is None else difference

    def assignment(self, node):
        target = self.dual_path(node.left)
        operator = str(node.operator)
        value = node.right
        if operator != "=":
            value = BinaryOpNode(copy.deepcopy(node.left), operator[:-1], value)
        if target is None:
            node.right = self.primal(node.right)
            self.out.append(node)
            return
        kind = self.needed_kind(node.left)
        made, difference = self.dual(value, kind)
        self.out.append(
            AssignmentNode(
                target,
                (
                    self.zero(self.differential(kind))
                    if difference is None
                    else difference
                ),
            )
        )
        self.out.append(AssignmentNode(node.left, made))

    def returned(self, node):
        if node.value is not None:
            kind = self.importer.resolved(self.function.return_type)
            made, difference = self.dual(node.value, kind)
            if self.importer.pair_parts(self.made.return_type) == kind:
                if difference is None:
                    difference = self.zero(self.differential(kind))
                made = FunctionCallNode(self.made.return_type, [made, difference])
            else:
                kind = self.importer.resolved(self.made.return_type)
            if self.written_back:
                made = self.temporary(made, self.made.return_type, "result")
            node.value = made
        self.write_back()
        self.out.append(node)

    # ------------------------------------------------------------ expressions

    def primal(self, node):
        return self.dual(node)[0]

    def dual_path(self, node):
        """The path of the differential of the path ``node``, or ``None`` when it has none."""
        root = root_of(node)
        if root is None or root.name not in self.duals:
            return None
        if self.differential(self.kind(node)) is None:
            return None

        def path(item):
            if isinstance(item, VariableNode):
                return reference(self.duals[item.name])
            if isinstance(item, ArrayAccessNode):
                owner = path(item.array)
                return owner and ArrayAccessNode(owner, copy.deepcopy(item.index))
            owner = path(item.object)
            if owner is None:
                return None
            struct = self.importer.struct_of(self.kind(owner))
            if struct is not None and not any(
                field.name == item.member for field in struct.members
            ):
                return None
            return MemberAccessNode(owner, item.member)

        return path(node)

    def dual(self, node, expected=None):
        """``(value, differential)`` of an expression; the differential is ``None`` where it is zero."""
        if isinstance(node, str):
            return node, None
        if isinstance(node, VariableNode):
            name = self.duals.get(node.name)
            return node, reference(name) if name else None
        if isinstance(node, (MemberAccessNode, ArrayAccessNode)):
            return self.dual_access(node)
        if isinstance(node, BinaryOpNode):
            return self.dual_binary(node)
        if isinstance(node, UnaryOpNode):
            node.operand, difference = self.dual(node.operand)
            if node.op in ("-", "+") and difference is not None:
                return node, UnaryOpNode(node.op, difference)
            return node, None
        if isinstance(node, TernaryOpNode):
            node.condition = self.primal(node.condition)
            node.true_expr, first = self.dual(node.true_expr, expected)
            node.false_expr, second = self.dual(node.false_expr, expected)
            return node, self.chosen_differential(
                node, node.condition, first, second, choose
            )
        if isinstance(node, InitializerListNode):
            return self.dual_list(node, expected)
        if isinstance(
            node, (FunctionCallNode, MethodCallNode, CastNode, VectorConstructorNode)
        ):
            return self.dual_call(node)
        return node, None

    def chosen_differential(self, node, condition, first, second, make):
        if first is None and second is None:
            return None
        kind = self.differential(self.needed_kind(node))
        zero = self.zero(kind)
        first = zero if first is None else first
        second = copy.deepcopy(zero) if second is None else second
        if make is choose:
            return TernaryOpNode(copy.deepcopy(condition), first, second)
        return FunctionCallNode("select", [copy.deepcopy(condition), first, second])

    def dual_access(self, node):
        if root_of(node) is not None:
            path = self.dual_path(node)
            if isinstance(node, ArrayAccessNode):
                node.index = self.primal(node.index)
            return node, path
        field = "object" if isinstance(node, MemberAccessNode) else "array"
        kind = self.kind(getattr(node, field))
        owner, difference = self.dual(getattr(node, field))
        setattr(node, field, owner)
        if difference is None or self.differential(self.kind(node)) is None:
            return node, None
        if isinstance(node, MemberAccessNode):
            struct = self.importer.struct_of(self.differential(kind))
            if struct is not None and all(
                item.name != node.member for item in struct.members
            ):
                return node, None
            return node, MemberAccessNode(difference, node.member)
        node.index = self.primal(node.index)
        return node, ArrayAccessNode(difference, copy.deepcopy(node.index))

    def dual_list(self, node, expected):
        element = array_element(expected) if expected else None
        struct = self.importer.struct_of(expected) if expected else None
        if element is not None:
            kinds = [element] * len(node.elements)
        elif struct is not None:
            kinds = [
                self.importer.resolved(self.importer.member_type(item))
                for item in self.importer.fields(struct)
            ]
        else:
            kinds = [None] * len(node.elements)
        pairs = [self.dual(item, kind) for item, kind in zip(node.elements, kinds)]
        node.elements = [value for value, _ in pairs]
        if all(difference is None for _, difference in pairs):
            return node, None
        if struct is not None and self.differential(expected) != struct.name:
            raise ObjectProblem(
                f"the derivative of an initializer list for '{expected}'"
            )
        return node, InitializerListNode(
            [
                (
                    self.zero(self.differential(kind or self.needed_kind(value)))
                    if difference is None
                    else difference
                )
                for (value, difference), kind in zip(pairs, kinds)
            ]
        )

    def dual_binary(self, node):
        left, first = self.dual(node.left)
        right, second = self.dual(node.right)
        node.left, node.right = left, right
        kind = self.kind(node)
        if first is None and second is None or self.differential(kind) is None:
            return node, None
        if node.op in ("+", "-"):
            if second is None:
                return node, self.as_kind(first, node.left, kind)
            if first is None:
                made = second if node.op == "+" else UnaryOpNode("-", second)
                return node, self.as_kind(made, node.right, kind)
            return node, BinaryOpNode(first, node.op, second)
        if node.op not in ("*", "/"):
            raise ObjectProblem(f"the derivative of the operator '{node.op}'")
        node.left = self.temporary(left, self.needed_kind(left))
        node.right = self.temporary(right, self.needed_kind(right))
        left, right = (copy.deepcopy(item) for item in (node.left, node.right))
        if node.op == "*":
            terms = [
                first and BinaryOpNode(first, "*", right),
                second and BinaryOpNode(left, "*", second),
            ]
            return node, self.total(terms)
        if second is None:
            return node, BinaryOpNode(first, "/", right)
        change = BinaryOpNode(left, "*", second)
        change = (
            UnaryOpNode("-", change)
            if first is None
            else BinaryOpNode(BinaryOpNode(first, "*", right), "-", change)
        )
        return node, BinaryOpNode(
            change, "/", BinaryOpNode(copy.deepcopy(right), "*", copy.deepcopy(right))
        )

    def as_kind(self, difference, value, kind):
        """A scalar's differential as one of the vector the operation gives."""
        return difference if self.kind(value) == kind else CastNode(kind, difference)

    def total(self, terms):
        made = None
        for term in terms:
            if term is not None:
                made = term if made is None else BinaryOpNode(made, "+", term)
        return made

    # ------------------------------------------------------------ calls

    def dual_call(self, node):
        built = self.converted_call(node)
        if built is not None:
            return self.dual_construction(node, *built)
        called = self.called(node)
        if called is not None:
            function, arguments = called
            if self.importer.is_differentiable(function):
                return self.dual_function(function, arguments)
            node.args = [self.primal(item) for item in node.args]
            return node, None
        if isinstance(node, MethodCallNode):
            node.args = [self.primal(item) for item in node.args]
            return node, None
        name = str(node.name)
        if name == "detach":
            return self.primal(node.args[0]), None
        pairs = [self.dual(item) for item in node.args]
        node.args = [value for value, _ in pairs]
        differences = [difference for _, difference in pairs]
        if all(item is None for item in differences) or name in WITHOUT_DERIVATIVE:
            return node, None
        kind = self.kind(node)
        if name == "select":
            return node, self.chosen_differential(
                node, node.args[0], *differences[1:], make=None
            )
        if name in ("mul", "dot", "cross"):
            return node, self.bilinear(node, name, differences)
        if name == "transpose":
            return node, FunctionCallNode(name, differences)
        source = self.importer.source_function(name, self.kind(node.args[0]))
        if source is not None:
            return self.call_derivative(source, node.args, differences)
        if name not in PARTIALS or self.differential(kind) is None:
            if self.differential(kind) is None or hasattr(node, "is_constant"):
                return node, None
            raise ObjectProblem(f"the derivative of the built-in function '{name}'")
        return self.componentwise(node, name, differences, kind)

    def componentwise(self, node, name, differences, kind):
        node.args = [self.temporary(item, self.needed_kind(item)) for item in node.args]
        result = self.temporary(node, kind) if name in ("exp", "exp2", "pow") else node
        terms = []
        for index, difference in enumerate(differences):
            if difference is None:
                continue
            factor = partial(name, index, node.args, result, kind)
            if factor is None:
                continue
            terms.append(
                self.as_kind(difference, node.args[index], kind)
                if factor == ONE
                else BinaryOpNode(factor, "*", difference)
            )
        return result, self.total(terms)

    def bilinear(self, node, name, differences):
        node.args = [self.temporary(item, self.needed_kind(item)) for item in node.args]
        first, second = differences
        left, right = (copy.deepcopy(item) for item in node.args)
        return self.total(
            [
                first and FunctionCallNode(name, [first, right]),
                second and FunctionCallNode(name, [left, second]),
            ]
        )

    def dual_construction(self, node, kind, parts):
        struct = self.importer.struct_of(kind)
        pairs = [self.dual(item) for item in parts]
        values = [value for value, _ in pairs]
        if isinstance(node, CastNode):
            node.expression = values[0]
        else:
            node.args = values
        differential = self.differential(kind)
        if differential is None or all(item is None for _, item in pairs):
            return node, None
        if struct is not None:
            wanted = {
                item.name for item in self.importer.struct_of(differential).members
            }
            fields = self.importer.fields(struct)
            made = [
                (
                    self.zero(self.differential(self.importer.member_type(field)))
                    if item is None
                    else item
                )
                for field, (_, item) in zip(fields, pairs)
                if field.name in wanted
            ]
            return node, FunctionCallNode(differential, made)
        made = []
        for value, difference in pairs:
            if difference is None:
                own = self.differential(self.kind(value)) or self.scalar_of(kind)
                difference = self.zero(own)
            made.append(difference)
        if isinstance(node, CastNode):
            return node, CastNode(kind, made[0])
        return node, VectorConstructorNode(kind, made)

    def dual_function(self, function, arguments):
        pairs = []
        for parameter, item in zip(function.params, arguments):
            written = set(parameter.qualifiers or []) & {"out", "inout"}
            pairs.append((item, self.dual_path(item)) if written else self.dual(item))
        return self.call_derivative(
            function,
            [value for value, _ in pairs],
            [difference for _, difference in pairs],
        )

    def call_derivative(self, function, values, differences):
        importer = self.importer
        derivative = importer.derivative("fwd", function)
        written, after = [], []
        for parameter, own, value, difference in zip(
            function.params, derivative.params, values, differences
        ):
            qualifiers = set(parameter.qualifiers or [])
            kind = importer.resolved(importer.member_type(parameter))
            if importer.pair_parts(own.vtype) != kind:
                written.append(value)
                continue
            if difference is None:
                difference = self.zero(self.differential(kind))
            pair = FunctionCallNode(
                importer.resolved(own.vtype), [copy.deepcopy(value), difference]
            )
            if qualifiers & {"out", "inout"}:
                name = self.fresh("pair")
                self.declare(name, importer.resolved(own.vtype))
                self.out.append(AssignmentNode(VariableNode(own.vtype, name), pair))
                after.append(AssignmentNode(value, member(reference(name), "p")))
                path = self.dual_path(value)
                if path is not None:
                    after.append(AssignmentNode(path, member(reference(name), "d")))
                pair = reference(name)
            written.append(pair)
        call = FunctionCallNode(derivative.name, written)
        kind = importer.resolved(derivative.return_type)
        if kind == "void":
            self.out.extend([call, *after])
            return None, None
        name = self.fresh("result")
        self.declare(name, kind)
        self.out.extend([AssignmentNode(VariableNode(kind, name), call), *after])
        if importer.pair_parts(kind) != importer.resolved(function.return_type):
            return reference(name), None
        return member(reference(name), "p"), member(reference(name), "d")
