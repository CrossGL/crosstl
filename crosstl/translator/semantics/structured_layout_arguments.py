"""Elements of a word buffer that a program passes to ``out`` and ``inout`` parameters.

:mod:`.structured_layouts` stores a buffer whose element layout the target does not have as 32-bit words. An element
of it, or a member of one, is then no l-value, so it cannot be an ``out`` or ``inout`` argument. Such parameters are
copies (GLSL 4.60 section 6.1.1, "Function Calling Conventions"; HLSL specification section 4.7.2): each argument is
evaluated once, at the call, from left to right, an ``inout`` parameter starts with the argument's value, and the
argument is written when the function returns. :func:`copy_element_arguments` writes these copies as statements, so
that ``total += grow(items[next()].size, 3)`` becomes::

    uint cgl_element_place0 = uint(next());
    float cgl_element_argument1 = items[cgl_element_place0].size;
    float cgl_element_result2 = grow(cgl_element_argument1, 3);
    items[cgl_element_place0].size = cgl_element_argument1;
    total += cgl_element_result2;

and the accesses that remain are plain reads and writes of the element. An index keeps its place in the copies
when nothing in the statement can change it.

The statements need a position that runs once before the statement that holds the call. A loop condition, the second
operand of ``&&`` or ``||`` and a branch of ``?:`` have none, and an operand that is evaluated before the call and
that the call might change would need a copy of its own. Such calls are refused.
"""

from __future__ import annotations

from dataclasses import replace

from .. import ast as A
from .hub_types import call_name, iter_functions
from .rewrite import (
    call,
    child_slot_list,
    clone,
    get_child,
    is_pure,
    pure_user_function_names,
    set_child,
)

from .written_stage_inputs import INTRINSIC_OUTPUT_ARGUMENTS

__all__ = ["ElementArgumentCopies"]

_WRITABLE = frozenset({"out", "inout"})
_CHAIN_FIELDS = ("object_expr", "vector_expr", "array_expr")
# The scalar kind of a built-in's result, which has the lanes of its outputs.
_RESULT_KINDS = {"modf": "f", "frexp": "f", "uaddCarry": "u", "usubBorrow": "u"}
# The expression of each statement that runs once, before the statements inside it.
_ONCE = {
    A.ExpressionStatementNode: "expression",
    A.AssignmentNode: "value",
    A.VariableNode: "initial_value",
    A.ReturnNode: "value",
    A.IfNode: "condition",
    A.SwitchNode: "expression",
    A.MatchNode: "expression",
}


def _nodes(root):
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(get_child(node, *slot) for slot in child_slot_list(node))


def _names(root):
    return {node.name for node in _nodes(root) if isinstance(node, A.IdentifierNode)}


def _root(node):
    """The identifier an l-value is rooted at, or ``None``."""
    while not isinstance(node, A.IdentifierNode):
        field = next((name for name in _CHAIN_FIELDS if hasattr(node, name)), None)
        if field is None:
            return None
        node = getattr(node, field)
    return node.name


def _is_value(type_node):
    """Whether a parameter of ``type_node`` is a value of its function, not a pointer, buffer or runtime array."""
    if isinstance(type_node, A.ArrayType):
        return type_node.size is not None and _is_value(type_node.element_type)
    return not isinstance(type_node, A.PointerType) and not getattr(
        type_node, "generic_args", None
    )


def _qualifiers(declaration):
    return {str(item) for item in getattr(declaration, "qualifiers", None) or []}


def _writable_positions(name, overloads, count):
    """The indices of the ``count`` arguments of a call of ``name`` that it writes, given the program's functions of
    that name, or ``None`` for a built-in function."""
    if overloads is None:
        if name == "buffer_dimensions":
            return set(range(1, count))
        return set(INTRINSIC_OUTPUT_ARGUMENTS.get(name, ()))
    return {
        index
        for function in overloads
        if len(function.parameters or []) == count
        for index, parameter in enumerate(function.parameters)
        if _qualifiers(parameter) & _WRITABLE
    }


class ElementArgumentCopies:
    """Writes the copies of one program.

    ``access(node)`` returns the place of a word buffer that ``node`` names, or ``None``; ``type_node(shape)`` the
    type of a place, and ``refuse(reason)`` raises the diagnostic of a call that cannot be written.
    """

    def __init__(self, program, access, type_node, refuse):
        self.access = access
        self.type_node = type_node
        self.refuse = refuse
        self.overloads = {}
        for function in iter_functions(program):
            self.overloads.setdefault(function.name, []).append(function)
        self.pure = pure_user_function_names(iter_functions(program))
        self.fixed = {item.name for item in program.constants or []}
        for block in program.cbuffers or []:
            self.fixed.add(getattr(block, "name", None))
            self.fixed.update(member.name for member in block.members or [])
        self.locals = set()
        self.taken = set()
        self.count = 0

    def positions(self, name, count):
        """The arguments that a call of ``name`` with ``count`` arguments writes."""
        return _writable_positions(name, self.overloads.get(name), count)

    def rewrite(self, function):
        """Write the copies of every call in ``function``."""
        parameters = function.parameters or []
        # Memory that a pointer or buffer parameter names can change by other names too.
        self.locals = {item.name for item in parameters if _is_value(item.param_type)}
        self.taken = {parameter.name for parameter in parameters}
        for node in _nodes(function.body):
            if isinstance(node, A.VariableNode):
                self.locals.add(node.name)
            elif isinstance(node, A.IdentifierNode):
                self.taken.add(node.name)
        self.taken |= self.locals
        self.count = 0
        self.nested(function.body)

    # Statements --------------------------------------------------------------------------

    def nested(self, node):
        """Rewrite the statements below ``node``."""
        for field, key in child_slot_list(node):
            if field == "statements" and key is not None:
                continue
            child = get_child(node, field, key)
            if key is None and field in ("then_branch", "else_branch", "body"):
                lines = self.statement(child)
                if len(lines) > 1:
                    set_child(node, field, key, A.BlockNode(lines))
            elif isinstance(child, (A.StatementNode, A.CaseNode, A.MatchArmNode)):
                self.nested(child)
        statements = getattr(node, "statements", None)
        if isinstance(statements, list):
            statements[:] = [
                line for statement in statements for line in self.statement(statement)
            ]

    def statement(self, node):
        """The statements that replace ``node``."""
        lines, after = [], []
        owner = node
        if isinstance(node, A.ExpressionStatementNode) and isinstance(
            node.expression, A.AssignmentNode
        ):
            owner = node.expression
        field = _ONCE.get(type(owner))
        value = getattr(owner, field) if field else None
        if isinstance(value, A.ASTNode) and self.holds_call(value):
            written = self.whole_call_target(node, owner)
            if self.element_arguments(value) and written is not None:
                self.lift_arguments(value, [], lines)
                self.copy(value, written, lines, after)
            else:
                self.lift(owner, (field, None), [], lines)
        self.nested(node)
        return [*lines, node, *after]

    def whole_call_target(self, node, owner):
        """The names the statement ``node`` writes itself when its copies back can follow it, else ``None``.

        The copies can follow a call statement, a declaration and an assignment to a local variable, which is no
        element of a buffer.
        """
        if isinstance(owner, A.VariableNode):
            return {owner.name}
        if isinstance(owner, A.AssignmentNode):
            root = _root(owner.target)
            return {root} if root in self.locals and is_pure(owner.target) else None
        if owner is node and isinstance(node, A.ExpressionStatementNode):
            return None if node.is_tail_expression else set()
        return None

    # Expressions -------------------------------------------------------------------------

    def element_arguments(self, node):
        """The argument positions at which the call ``node`` writes an element of a word buffer."""
        if not isinstance(node, A.FunctionCallNode):
            return []
        arguments = node.arguments or []
        writable = self.positions(call_name(node), len(arguments))
        return [
            index
            for index in sorted(writable)
            if index < len(arguments) and self.access(arguments[index]) is not None
        ]

    def holds_call(self, root):
        return any(self.element_arguments(node) for node in _nodes(root))

    def unsupported(self, node, reason):
        self.refuse(
            f"a structured-buffer element passed to an out parameter of {call_name(node)} {reason}"
        )

    def lift(self, owner, slot, earlier, lines):
        """Replace the calls below ``slot`` of ``owner`` by locals that ``lines`` assign.

        ``earlier`` holds the expressions that the source evaluates before the slot.
        """
        node = get_child(owner, *slot)
        if not self.holds_call(node):
            earlier.append(node)
            return
        positions = self.element_arguments(node)
        if not positions:
            self.lift_operands(node, earlier, lines)
            return
        self.lift_arguments(node, earlier, lines)
        written = self.written_names(node)
        if not all(self.is_fixed(expression, written) for expression in earlier):
            self.unsupported(
                node, "after an operand that the call might change is not supported"
            )
        result_type = self.result_type(node, positions)
        after = []
        self.copy(node, set(), lines, after)
        result = self.name("result")
        lines.append(A.VariableNode(result, result_type, node))
        lines.extend(after)
        set_child(owner, *slot, A.IdentifierNode(result))

    def lift_operands(self, node, earlier, lines):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if field == "function":
                continue
            conditional = (
                isinstance(node, A.TernaryOpNode) and field != "condition"
            ) or (
                isinstance(node, A.BinaryOpNode)
                and node.operator in ("&&", "||")
                and field == "right"
            )
            if (conditional or isinstance(node, A.LambdaNode)) and self.holds_call(
                child
            ):
                inner = next(
                    item for item in _nodes(child) if self.element_arguments(item)
                )
                self.unsupported(
                    inner, "in an operand that may not be evaluated is not supported"
                )
            self.lift(node, (field, key), earlier, lines)

    def lift_arguments(self, node, earlier, lines):
        """Lift the calls inside the arguments of the call ``node``, whose own copies follow."""
        before = list(earlier)
        for index in range(len(node.arguments)):
            self.lift(node, ("arguments", index), before, lines)

    # Calls -------------------------------------------------------------------------------

    def candidates(self, node):
        count = len(node.arguments)
        return [
            function
            for function in self.overloads.get(call_name(node), [])
            if len(function.parameters or []) == count
        ]

    def result_type(self, node, positions):
        functions = self.candidates(node)
        types = {str(function.return_type): function.return_type for function in functions}
        kind = None if functions else _RESULT_KINDS.get(call_name(node))
        if kind:
            shape = self.access(node.arguments[positions[0]]).shape
            return self.type_node(replace(shape, kind=kind))
        if len(types) != 1 or "void" in types:
            self.unsupported(
                node, "whose result type is not known here is not supported"
            )
        return next(iter(types.values()))

    def written_names(self, node):
        """The names that evaluating the call ``node`` may write in this function."""
        writable = self.positions(call_name(node), len(node.arguments))
        names = set()
        for index, argument in enumerate(node.arguments):
            if not is_pure(argument, self.pure):
                names |= _names(argument)
            elif index in writable:
                names.add(_root(argument))
        return names

    def is_fixed(self, expression, written):
        """Whether ``expression`` has the same value before and after a call that writes ``written``."""
        if not is_pure(expression):
            return False
        for node in _nodes(expression):
            if isinstance(node, A.FunctionCallNode):
                continue
            if isinstance(node, A.IdentifierNode) and not (
                (node.name in self.locals and node.name not in written)
                or node.name in self.fixed
                or node.name.startswith(("gl_", "cgl_element_"))
                or node.name in self.called_names(expression)
            ):
                return False
        return True

    @staticmethod
    def called_names(expression):
        return {
            call_name(node)
            for node in _nodes(expression)
            if isinstance(node, A.FunctionCallNode)
        }

    def name(self, role):
        while True:
            name = f"cgl_element_{role}{self.count}"
            self.count += 1
            if name not in self.taken:
                self.locals.add(name)
                return name

    def copy(self, node, written, lines, after):
        """Give each element the call ``node`` writes a local: ``lines`` fill it and ``after`` stores it back."""
        positions = self.element_arguments(node)
        functions = self.candidates(node)
        self.check_overloads(node, functions, positions)
        written = written | self.written_names(node)
        last = positions[-1]
        ordered = any(
            not is_pure(argument, self.pure) for argument in node.arguments[: last + 1]
        )
        writable = self.positions(call_name(node), len(node.arguments))
        for index in range(last + 1):
            argument = node.arguments[index]
            if index not in positions:
                if ordered and not isinstance(argument, A.LiteralNode):
                    self.copy_operand(node, functions, index, writable, lines)
                continue
            self.fix_indices(argument, written, lines)
            local = self.name("argument")
            type_node = self.type_node(self.access(argument).shape)
            initial = clone(argument) if self.reads(functions, index) else None
            lines.append(A.VariableNode(local, type_node, initial))
            set_child(node, "arguments", index, A.IdentifierNode(local))
            after.append(
                A.ExpressionStatementNode(
                    A.AssignmentNode(argument, A.IdentifierNode(local))
                )
            )

    def check_overloads(self, node, functions, positions):
        for index in positions:
            if any(
                not _qualifiers(function.parameters[index]) & _WRITABLE
                for function in functions
            ):
                self.unsupported(
                    node, "of some of its overloads only is not supported"
                )
            if any(self.has_atomic(function, index, set()) for function in functions):
                self.unsupported(
                    node, "that it updates atomically would update a copy"
                )

    def has_atomic(self, function, index, seen):
        """Whether ``function`` or a function it passes the parameter on to operates atomically on it."""
        if (id(function), index) in seen or function.body is None:
            return False
        seen.add((id(function), index))
        name = function.parameters[index].name
        for node in _nodes(function.body):
            if not isinstance(node, A.FunctionCallNode):
                continue
            for position, argument in enumerate(node.arguments or []):
                if _root(argument) != name:
                    continue
                callee = call_name(node)
                if position == 0 and callee.lower().startswith("atomic"):
                    return True
                if position in self.positions(callee, len(node.arguments)) and any(
                    self.has_atomic(inner, position, seen)
                    for inner in self.candidates(node)
                ):
                    return True
        return False

    @staticmethod
    def reads(functions, index):
        """Whether a call of one of ``functions`` reads argument ``index``. No built-in one does."""
        return any(
            "out" not in _qualifiers(function.parameters[index])
            for function in functions
        )

    def fix_indices(self, argument, written, lines):
        """Move each index of ``argument`` that the statement may change into a local, in source order."""
        steps = []
        node = argument
        while not isinstance(node, A.IdentifierNode):
            if isinstance(node, A.ArrayAccessNode):
                steps.append(node)
            node = getattr(node, next(f for f in _CHAIN_FIELDS if hasattr(node, f)))
        for step in reversed(steps):
            if self.is_fixed(step.index_expr, written):
                continue
            place = self.name("place")
            value = call("uint", [step.index_expr])
            lines.append(A.VariableNode(place, A.PrimitiveType("uint"), value))
            set_child(step, "index_expr", None, A.IdentifierNode(place))

    def copy_operand(self, node, functions, index, writable, lines):
        """Evaluate argument ``index`` into a local before the copies that follow it."""
        argument = node.arguments[index]
        if index in writable:
            if not is_pure(argument, self.pure):
                self.unsupported(
                    node, "beside another whose index has side effects is not supported"
                )
            return
        types = {str(function.parameters[index].param_type) for function in functions}
        if len(types) != 1:
            self.unsupported(
                node, "after an argument with side effects is not supported"
            )
        local = self.name("operand")
        lines.append(
            A.VariableNode(local, functions[0].parameters[index].param_type, argument)
        )
        set_child(node, "arguments", index, A.IdentifierNode(local))
