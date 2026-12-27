"""Slang's error handling: ``throws``, ``throw``, ``try`` and ``do { ... } catch``.

A function that ``throws E`` returns a structure with a flag, the error and the value, as slangc writes it. ``try f(x)``
becomes that call in front of its statement and a test of the flag, and a caught error leaves a loop that runs once::

    do { r = try f(x); }          int handler = 0;
    catch (E e) { r = -1; }       tried: do {
                                      var result = f(x);
                                      if (result.failed) { error = result.error; handler = 1; break tried; }
                                      r = result.value;
                                  } while (false);
                                  if (handler == 1) { E e = error; r = -1; }
"""

from __future__ import annotations

from .slang_object_nodes import ObjectProblem, nodes_below, reference
from .SlangAst import (
    ArrayAccessNode,
    AssignmentNode,
    ASTNode,
    BinaryOpNode,
    BlockNode,
    BreakNode,
    CastNode,
    CatchNode,
    ContinueNode,
    DeferNode,
    DoCatchNode,
    DoWhileNode,
    ForNode,
    FunctionCallNode,
    FunctionNode,
    IfNode,
    InitializerListNode,
    MemberAccessNode,
    MethodCallNode,
    ReturnNode,
    StructNode,
    SwitchNode,
    TernaryOpNode,
    ThrowNode,
    TryNode,
    UnaryOpNode,
    VariableNode,
    WhileNode,
)

__all__ = ["lower_errors", "statement_list"]

_LOOPS = (ForNode, WhileNode, DoWhileNode)
_NODES = (ThrowNode, TryNode, DoCatchNode)
_STATEMENTS = (BlockNode, IfNode, SwitchNode, DoCatchNode, *_LOOPS)


def statement_list(body):
    """``body`` as the list its statements are in."""
    if isinstance(body, BlockNode):
        return body.statements
    if isinstance(body, list):
        return body
    return [] if body is None else [body]


def _functions(ast):
    seen, found = set(), []
    for field in ("functions", "structs", "extensions", "interfaces", "exports"):
        for node in nodes_below(getattr(ast, field, None) or []):
            if isinstance(node, FunctionNode) and id(node) not in seen:
                seen.add(id(node))
                found.append(node)
    return found


def _ends(items) -> bool:
    """Whether control never reaches the end of a statement list."""
    if not items:
        return False
    last = items[-1]
    if isinstance(last, (ReturnNode, ThrowNode)):
        return True
    if isinstance(last, BlockNode):
        return _ends(last.statements)
    if isinstance(last, IfNode):
        return last.else_body is not None and all(
            _ends(statement_list(body)) for body in (last.if_body, last.else_body)
        )
    if isinstance(last, DoCatchNode):
        return all(
            _ends(statement_list(body))
            for body in (last.body, *(item.body for item in last.handlers))
        )
    return False


class _Attempt:
    """One ``do { ... } catch`` while its body is rewritten."""

    def __init__(self, node, name, label):
        self.handlers = node.handlers
        self.name = name
        self.label = label
        self.errors = {}
        self.jumps = set()

    def leave(self, number):
        jump = BreakNode()
        jump.target_label = self.label
        return [AssignmentNode(reference(self.name), str(number)), jump]


class _Errors:
    def __init__(self, function, thrown):
        self.function = function
        self.thrown = thrown
        self.value_type = str(function.return_type)
        self.error_type = getattr(function, "throws", None)
        self.names = {
            item.name
            for item in nodes_below([function.params, function.body])
            if isinstance(item, VariableNode)
        }
        self.types = {
            item.name: str(item.vtype)
            for item in nodes_below([function.params, function.body])
            if isinstance(item, VariableNode) and item.vtype
        }
        for item in nodes_below(function.body):
            if isinstance(item, CatchNode) and item.name:
                self.names.add(item.name)
                self.types[item.name] = item.error_type
        # The attempts and the loops and switches around the statement being rewritten.
        self.around = []

    def fresh(self, stem):
        name, number = stem, 2
        while name in self.names:
            name, number = f"{stem}{number}", number + 1
        self.names.add(name)
        return name

    # ------------------------------------------------------------ statements

    def rewrite(self):
        function = self.function
        body = statement_list(function.body)
        self.statements(body)
        if self.error_type:
            if self.value_type == "void" and not (
                body and isinstance(body[-1], ReturnNode)
            ):
                body.extend(self.returned(None))
        function.body = body

    def statements(self, items):
        made = []
        for item in items:
            made.extend(self.statement(item))
        items[:] = made

    def block(self, body):
        items = statement_list(body)
        self.statements(items)
        return items

    def statement(self, node):
        if isinstance(node, list):
            return [made for item in node for made in self.statement(item)]
        if isinstance(node, BlockNode):
            self.statements(node.statements)
            return [node]
        if isinstance(node, DoCatchNode):
            return self.attempt(node)
        if isinstance(node, DeferNode):
            if any(isinstance(item, _NODES) for item in nodes_below(node)):
                raise ObjectProblem("a 'defer' statement that throws or catches errors")
            return [node]
        if isinstance(node, _LOOPS):
            return self.loop(node)
        if isinstance(node, SwitchNode):
            return self.switch(node)
        if isinstance(node, IfNode):
            return self.branch(node)
        if isinstance(node, (BreakNode, ContinueNode)):
            return self.jump(node)
        before = []
        if isinstance(node, ThrowNode):
            value = self.expression(node.value, before)
            return [*before, *self.throw(value, self.type_of(value))]
        if isinstance(node, ReturnNode):
            if node.value is not None:
                node.value = self.expression(node.value, before)
            if self.error_type:
                return [*before, *self.returned(node.value)]
            return [*before, node]
        node = self.expression(node, before, whole=True)
        return [*before, *([] if node is None else [node])]

    def loop(self, node):
        before = []
        if isinstance(node, ForNode):
            parts = [node.condition, node.update]
            node.init = self.expression(node.init, before)
        else:
            parts = [node.condition]
        if any(isinstance(item, TryNode) for item in nodes_below(parts)):
            raise ObjectProblem("'try' in the condition or update of a loop")
        self.around.append(node)
        node.body = self.block(node.body)
        self.around.pop()
        if before:
            # The variables of the loop stay in a scope of their own.
            return [BlockNode([*before, node])]
        return [node]

    def switch(self, node):
        before = []
        node.expression = self.expression(node.expression, before)
        self.around.append(node)
        seen = set()
        for case in nodes_below([vars(node).get("ordered_cases"), node.cases]):
            for field in ("body", "statements"):
                items = getattr(case, field, None)
                if (
                    type(case).__name__ == "CaseNode"
                    and isinstance(items, list)
                    and id(items) not in seen
                ):
                    seen.add(id(items))
                    self.statements(items)
        default = node.default_case
        items = getattr(default, "statements", default)
        if isinstance(items, list) and id(items) not in seen:
            self.statements(items)
        self.around.pop()
        return [*before, node]

    def branch(self, node):
        before = []
        node.condition = self.expression(node.condition, before)
        node.if_body = self.block(node.if_body)
        if node.else_body is not None:
            items = self.block(node.else_body)
            only = len(items) == 1 and isinstance(items[0], IfNode)
            node.else_body = items[0] if only else items
        return [*before, node]

    def jump(self, node):
        """``break`` and ``continue`` out of the loop that runs a ``do { ... } catch`` body once."""
        if getattr(node, "target_label", None):
            return [node]
        for around in reversed(self.around):
            if isinstance(around, _Attempt):
                number = -1 if isinstance(node, BreakNode) else -2
                around.jumps.add(number)
                return around.leave(number)
            if isinstance(node, BreakNode) or not isinstance(around, SwitchNode):
                break
        return [node]

    def attempt(self, node):
        state = _Attempt(node, self.fresh("handler"), self.fresh("tried"))
        body = statement_list(node.body)
        body_ends = _ends(body)
        handler_ends = [_ends(statement_list(item.body)) for item in node.handlers]
        self.around.append(state)
        self.statements(body)
        self.around.pop()
        once = DoWhileNode(body, "false")
        once.label = state.label
        after = []
        for number, kind in ((-1, BreakNode), (-2, ContinueNode)):
            if number in state.jumps:
                after.append(
                    IfNode(
                        BinaryOpNode(reference(state.name), "==", str(number)),
                        self.jump(kind()),
                        None,
                    )
                )
        declared = []
        handlers = []
        for number, handler in enumerate(node.handlers, 1):
            items = self.block(handler.body)
            if number in state.errors:
                name = state.errors[number]
                declared.append(VariableNode(handler.error_type, name))
                if handler.name:
                    items.insert(
                        0,
                        AssignmentNode(
                            VariableNode(handler.error_type, handler.name),
                            reference(name),
                        ),
                    )
            handlers.append((number, items))
        chosen = None
        for position, (number, items) in enumerate(reversed(handlers)):
            if position == 0 and body_ends and all(handler_ends):
                # Every path returns, so the last handler needs no test that hides that from a compiler.
                chosen = BlockNode(items)
                continue
            chosen = IfNode(
                BinaryOpNode(reference(state.name), "==", str(number)),
                items,
                None if chosen is None else [chosen],
            )
        return [
            AssignmentNode(VariableNode("int", state.name), "0"),
            *declared,
            once,
            *after,
            *([] if chosen is None else [chosen]),
        ]

    # ------------------------------------------------------------ errors

    def result_type(self):
        if self.value_type == "void":
            return f"cgl_status<{self.error_type}>"
        return f"cgl_result<{self.value_type}, {self.error_type}>"

    def returned(self, value, error=None):
        """The statements that return a value, or an error, from a function that throws."""
        name = self.fresh("result")
        made = [
            AssignmentNode(
                VariableNode(self.result_type(), name), InitializerListNode([])
            )
        ]
        if error is not None:
            made.append(
                AssignmentNode(MemberAccessNode(reference(name), "failed"), "true")
            )
            made.append(
                AssignmentNode(MemberAccessNode(reference(name), "error"), error)
            )
        elif value is not None:
            made.append(
                AssignmentNode(MemberAccessNode(reference(name), "value"), value)
            )
        return [*made, ReturnNode(reference(name))]

    def throw(self, value, error_type):
        """The statements that take the error ``value`` to the nearest handler of its type."""
        attempts = [
            item for item in reversed(self.around) if isinstance(item, _Attempt)
        ]
        taken = {
            handler.error_type for state in attempts for handler in state.handlers
        } | {self.error_type}
        taken.discard(None)
        passed = False
        for state in attempts:
            for number, handler in enumerate(state.handlers, 1):
                if handler.error_type is None:
                    if error_type is None and passed:
                        break
                    return state.leave(number)
                if handler.error_type == error_type or (
                    error_type is None and len(taken) == 1
                ):
                    if number not in state.errors:
                        state.errors[number] = self.fresh("caught")
                    return [
                        AssignmentNode(reference(state.errors[number]), value),
                        *state.leave(number),
                    ]
                passed = True
            if error_type is None and passed:
                break
        if self.error_type and (
            error_type == self.error_type or (error_type is None and len(taken) == 1)
        ):
            return self.returned(None, value)
        raise ObjectProblem(
            f"an error of the type '{error_type}' that no handler or 'throws' clause of "
            f"'{self.function.name}' names"
            if error_type
            else "a 'throw' whose error type could not be found"
        )

    def type_of(self, value):
        """The type of a thrown value as far as its own text tells it."""
        if isinstance(value, VariableNode):
            return self.types.get(value.name)
        if isinstance(value, MemberAccessNode) and isinstance(
            value.object, (VariableNode, str)
        ):
            name = getattr(value.object, "name", value.object)
            if name not in self.names or name not in self.types:
                return str(name)
        if isinstance(value, CastNode):
            return str(value.target_type)
        if isinstance(value, FunctionCallNode) and isinstance(value.name, str):
            handled = {
                handler.error_type
                for state in self.around
                if isinstance(state, _Attempt)
                for handler in state.handlers
            } | {self.error_type}
            return value.name if value.name in handled else None
        if isinstance(value, str) and value.lstrip("-").isdigit():
            return "int"
        return None

    # ------------------------------------------------------------ expressions

    def expression(self, node, before, whole=False):
        """``node`` with each ``try`` in it moved to ``before``, in the order the source evaluates them."""
        if not any(isinstance(item, TryNode) for item in nodes_below([node])):
            return node
        if isinstance(node, list):
            return [self.expression(item, before) for item in node]
        if isinstance(node, TryNode):
            return self.called(node, before, whole)
        if isinstance(node, AssignmentNode):
            if self.changes(node.left):
                raise ObjectProblem(
                    "an assignment of a 'try' to a place whose path calls a function"
                )
            node.right = self.expression(node.right, before)
            return node
        if (
            isinstance(node, BinaryOpNode)
            and node.op in ("&&", "||", "AND", "OR", "LOGICAL_AND", "LOGICAL_OR")
            and any(isinstance(item, TryNode) for item in nodes_below([node.right]))
        ) or (
            isinstance(node, TernaryOpNode)
            and any(
                isinstance(item, TryNode)
                for item in nodes_below([node.true_expr, node.false_expr])
            )
        ):
            raise ObjectProblem(
                "a 'try' that runs only for some values of its expression"
            )
        parts = []
        for field, value in vars(node).items():
            if isinstance(value, ASTNode):
                parts.append((vars(node), field))
            elif isinstance(value, list):
                parts.extend(
                    (value, index)
                    for index, item in enumerate(value)
                    if isinstance(item, ASTNode)
                )
        last = max(
            index
            for index, (owner, key) in enumerate(parts)
            if any(isinstance(item, TryNode) for item in nodes_below([owner[key]]))
        )
        for index, (owner, key) in enumerate(parts[: last + 1]):
            owner[key] = self.expression(owner[key], before)
            if index < last and not self.fixed(owner[key]):
                name = self.fresh("first")
                before.append(AssignmentNode(VariableNode("var", name), owner[key]))
                owner[key] = reference(name)
        return node

    def called(self, node, before, whole):
        call = node.call
        name = (
            call.method
            if isinstance(call, MethodCallNode)
            else getattr(call, "name", None)
        )
        if not isinstance(call, (FunctionCallNode, MethodCallNode)):
            raise ObjectProblem("a 'try' of something other than a call")
        found = self.thrown.get(str(name).split("<")[0].split("::")[-1])
        if not found or len(found) != 1 or None in found:
            raise ObjectProblem(
                f"'try' of the call '{name}', whose error type could not be found"
            )
        error_type, has_value = next(iter(found))
        call = self.expression(call, before)
        kept = self.fresh("result")
        before.append(AssignmentNode(VariableNode("var", kept), call))
        before.append(
            IfNode(
                MemberAccessNode(reference(kept), "failed"),
                self.throw(MemberAccessNode(reference(kept), "error"), error_type),
                None,
            )
        )
        if has_value:
            return None if whole else MemberAccessNode(reference(kept), "value")
        if not whole:
            raise ObjectProblem(f"the value of '{name}', which returns none")
        return None

    def changes(self, node):
        return any(
            isinstance(item, (FunctionCallNode, MethodCallNode, AssignmentNode))
            or (isinstance(item, UnaryOpNode) and "CREMENT" in item.op)
            for item in nodes_below([node])
        )

    def fixed(self, node):
        """Whether a call after ``node`` cannot change its value."""
        if self.changes(node):
            return False
        return all(
            item.name in self.types
            for item in nodes_below([node])
            if isinstance(item, VariableNode)
        ) and not any(isinstance(item, ArrayAccessNode) for item in nodes_below([node]))


def _result_structures(used):
    made = []
    for name, parameters, members in (
        ("cgl_result", "<T, E>", (("E", "error"), ("T", "value"))),
        ("cgl_status", "<E>", (("E", "error"),)),
    ):
        if name in used:
            struct = StructNode(
                name,
                [
                    VariableNode(kind, member)
                    for kind, member in (("bool", "failed"), *members)
                ],
            )
            struct.methods, struct.typedefs, struct.enums, struct.structs = (
                [],
                [],
                [],
                [],
            )
            struct.generic_parameters = parameters
            struct.generic_parameters_from_prefix = False
            struct.generic_constraints, struct.conformances = [], []
            struct.qualifiers = []
            struct.is_class = struct.is_forward_declaration = False
            made.append(struct)
    return made


def lower_errors(ast) -> None:
    """Write the error handling of the module ``ast`` without errors, in place."""
    functions = _functions(ast)
    throwing = [item for item in functions if getattr(item, "throws", None)]
    if not throwing and not any(
        isinstance(node, _NODES)
        for function in functions
        for node in nodes_below(function.body)
    ):
        return
    thrown = {}
    for function in functions:
        error_type = getattr(function, "throws", None)
        thrown.setdefault(function.name, set()).add(
            (error_type, str(function.return_type) != "void") if error_type else None
        )
    used = set()
    for function in functions:
        errors = _Errors(function, thrown)
        if not getattr(function, "is_declaration", False):
            errors.rewrite()
        if errors.error_type:
            function.return_type = errors.result_type()
            used.add(function.return_type.partition("<")[0])
            function.throws = None
    ast.structs[:0] = _result_structures(used)
