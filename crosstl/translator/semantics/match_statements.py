"""``match`` where a target has none: match values inside expressions, and every match in WGSL and OpenCL C output.

The generators write a match statement, and ``float x = match k { ... };``, as a ``switch`` or a chain of ``if``. A
match elsewhere in an expression (``s = 1.0 + (match k { ... })``) reached the output as its Python text or, in CUDA
output, as ``None``. It moves into a variable declared just before the statement::

    float match_value = match k { 0 => 1.0, _ => 2.0 };
    s = 1.0 + match_value;

A loop condition is evaluated on every turn, so ``while (c)`` becomes ``while (true) { if (!(c)) { break; } ... }``
first. A match is refused where it would be evaluated too early or too often: on the right of ``&&`` or ``||``, in a
branch of ``?:``, and beside a part of the expression that changes a variable.

WGSL and OpenCL C output refused every match. For them it becomes a chain of ``if``: an arm tests its literal,
enumerator or structure members, a name in a pattern becomes a variable, and a guard is tested after the names of its
arm are set. The same is done on every target for a match with a ``break`` of the loop around it, which left the
generated ``switch`` instead, with names in its patterns, with boolean arms, or with a match at the end of an arm.
A match value needs an arm for every value, which is a wildcard, a name, both booleans or every
enumerator. Patterns of enumerations that carry data are refused.

Rust output keeps every match, and Mojo output writes a match value anywhere in an expression itself.
"""

from __future__ import annotations

import copy

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .declaration_scopes import FreshNames, read_names
from .hub_types import arithmetic_result, iter_functions
from .lane_reads import type_spelling
from .rewrite import (
    child_slot_list,
    clone,
    get_child,
    is_pure,
    pure_user_function_names,
    replace_identifier,
    set_child,
)
from .scoped_walk import ScopedWalker

__all__ = ["MatchLoweringError", "lower_match_statements"]

_NATIVE = frozenset({"rust", "cgl", "crossgl"})
_NO_MATCH = frozenset({"wgsl", "webgpu", "opencl"})
# Every generator writes a match that is the initial value of a variable. These write more of them.
_ASSIGN_MATCHES = frozenset({"vulkan", "spirv", "slang"})
_RETURN_MATCHES = _ASSIGN_MATCHES | {"cuda", "hip"}
_WRITES_ALL = frozenset({"mojo"})
_BODIES = {
    A.IfNode: ("then_branch", "else_branch"),
    A.ForNode: ("body",),
    A.ForInNode: ("body",),
    A.WhileNode: ("body",),
    A.DoWhileNode: ("body",),
    A.LoopNode: ("body",),
    A.MatchArmNode: ("body",),
}


class MatchLoweringError(TranslationDiagnostic):
    """A ``match`` that cannot be written for the target with the same meaning."""

    def __init__(self, target, reason):
        self.missing_capabilities = (f"{target}.match",)
        super().__init__(
            f"a match {reason}",
            target=target,
            code=f"{CODE_PREFIX}{target}-match-unsupported",
        )


class _LeftToGenerator(MatchLoweringError):
    """A match over an enumeration with data or a generic value, which WGSL and OpenCL C output refuse themselves.

    They may have a more basic reason to refuse the program, such as its stages.
    """


def type_node(value):
    """The type node of an inferred scalar or vector type."""
    if value.lanes > 1:
        return A.VectorType(type_node(value.scalar), value.lanes)
    return A.PrimitiveType(type_spelling(value))


def _joined(left, right):
    """The type that holds the values of two arms."""
    return left if left == right else arithmetic_result(left, right)


def _is_match(node):
    return isinstance(node, A.MatchNode)


def _contains_match(node):
    if _is_match(node):
        return True
    return isinstance(node, A.ASTNode) and any(
        _contains_match(get_child(node, *slot)) for slot in child_slot_list(node)
    )


def _arm_value(body):
    """The statements of an arm of a match value, and the expression it ends in (``None`` when there is none)."""
    statements = body.statements
    if statements:
        last = statements[-1]
        if isinstance(last, A.ExpressionStatementNode) and last.is_tail_expression:
            return statements[:-1], last.expression
        if _is_match(last):
            return statements[:-1], last
    return statements, None


def _enumerations(program):
    return {
        node.name: node
        for node in getattr(program, "structs", None) or []
        if isinstance(node, A.EnumNode)
    }


class _Matches(ScopedWalker):
    def __init__(self, program, target):
        super().__init__(program)
        self.target = target
        self.lowers_all = target in _NO_MATCH
        self.names = FreshNames(program)
        self.enums = _enumerations(program)
        self.return_type = None
        self.pure = pure_user_function_names(iter_functions(program))

    def refuse(self, reason):
        raise MatchLoweringError(self.target, reason)

    def leave(self, reason):
        raise _LeftToGenerator(self.target, reason)

    def run(self, function, stage):
        if isinstance(getattr(function, "body", None), A.BlockNode) and _contains_match(
            function.body
        ):
            self.return_type = function.return_type
            super().run(function, stage)

    # The walk ------------------------------------------------------------------------------------------------
    def _walk(self, node):
        if not isinstance(node, A.ASTNode):
            return
        for field in _BODIES.get(type(node), ()):
            body = getattr(node, field, None)
            chained = field == "else_branch" and isinstance(body, A.IfNode)
            if chained and _contains_match(body.condition):
                chained = False
            if body is not None and not chained and not isinstance(body, A.BlockNode):
                set_child(node, field, None, A.BlockNode([body]))
        if isinstance(node, (A.BlockNode, A.CaseNode)):
            self.scope.push()
            self.statements(node.statements or [])
            self.scope.pop()
        elif isinstance(node, A.VariableNode):
            self.scope.declare(node.name, node.var_type)
            if _is_match(node.initial_value):
                self._walk(node.initial_value)
        elif isinstance(node, A.MatchArmNode):
            self.scope.push()
            for name in _bound_names(node.pattern):
                self.scope.declare(name, None)
            self._walk(node.body)
            self.scope.pop()
        else:
            scoped = isinstance(node, (A.ForNode, A.ForInNode))
            if scoped:
                self.scope.push()
            if isinstance(node, A.ForInNode):
                self.scope.declare(
                    node.pattern, node.binding_type or A.PrimitiveType("int")
                )
            for slot in child_slot_list(node):
                self._walk(get_child(node, *slot))
            if scoped:
                self.scope.pop()

    def statements(self, items):
        index = 0
        while index < len(items):
            replaced = self.rewritten(items[index])
            if replaced is None:
                self._walk(items[index])
                index += 1
            else:
                items[index : index + 1] = replaced

    def rewritten(self, statement):
        """The statements that replace ``statement``, or ``None`` when it stays as it is."""
        if isinstance(statement, A.VariableNode) and _is_match(statement.initial_value):
            match = statement.initial_value
            if _contains_match(match.expression):
                return self.moved(match, "expression", statement)
            if self.becomes_chain(match) and (
                self.lowers_all or self.covers_all(match)
            ):
                return self.value_chain(statement)
            return None
        if _is_match(statement):
            if _contains_match(statement.expression):
                return self.moved(statement, "expression")
            return self.chain(statement) if self.becomes_chain(statement) else None
        if isinstance(statement, (A.WhileNode, A.ForNode)):
            for field in ("init", "update"):
                part = getattr(statement, field, None)
                parts = part if isinstance(part, list) else [part]
                if any(_contains_match(item) for item in parts):
                    self.refuse(
                        "in the header of a for loop is supported only in its condition"
                    )
            if self.has_match(statement.condition):
                leave = A.IfNode(
                    A.UnaryOpNode("!", statement.condition),
                    A.BlockNode([A.BreakNode()]),
                )
                set_child(
                    statement,
                    "condition",
                    None,
                    A.LiteralNode(True, A.PrimitiveType("bool")),
                )
                body = statement.body
                if not isinstance(body, A.BlockNode):
                    body = A.BlockNode([body])
                set_child(statement, "body", None, A.BlockNode([leave, body]))
            return None
        if isinstance(statement, A.DoWhileNode):
            if _contains_match(statement.condition):
                self.refuse("in the condition of a do-while loop has no translation")
            return None
        if isinstance(statement, A.VariableNode):
            return self.moved(statement, "initial_value")
        if isinstance(statement, A.ReturnNode):
            if (
                _is_match(statement.value)
                and self.target in _RETURN_MATCHES
                and not self.becomes_chain(statement.value)
            ):
                return None
            return self.moved(statement, "value")
        if isinstance(statement, A.IfNode):
            return self.moved(statement, "condition")
        if isinstance(statement, A.SwitchNode):
            return self.moved(statement, "expression")
        if isinstance(statement, A.ExpressionStatementNode):
            inner = statement.expression
            if isinstance(inner, A.AssignmentNode) and self.writes_assignment(inner):
                return None
            return self.moved(statement, "expression")
        if isinstance(statement, A.AssignmentNode) and _contains_match(statement):
            return self.rewritten(A.ExpressionStatementNode(statement))
        return None

    def becomes_chain(self, match):
        """Whether ``match`` is written as a chain of ``if`` here instead of by the generator.

        Generators other than those without a ``match`` take the ones they write wrongly: where a ``break`` would
        leave their ``switch`` in place of the loop around it, where a name in a pattern needs a type, and where an
        arm ends in another match.
        """
        if self.lowers_all:
            return True
        patterns = [arm.pattern for arm in match.arms]
        if not all(self.is_tested(pattern) for pattern in patterns):
            return False
        return any(
            _bound_names(arm.pattern)
            or _leaves_loop(arm.body)
            or _is_match(_arm_value(self.block(arm.body))[1])
            or (
                isinstance(arm.pattern, A.LiteralPatternNode)
                and isinstance(arm.pattern.literal.value, bool)
            )
            for arm in match.arms
        )

    def has_match(self, expression):
        """Whether ``expression`` has a match that has to move out of it."""
        if self.target in _WRITES_ALL:
            return isinstance(expression, A.ASTNode) and any(
                _is_match(node) and self.becomes_chain(node)
                for node in expression.walk()
            )
        return _contains_match(expression)

    def is_tested(self, pattern):
        """Whether :meth:`pattern` can write ``pattern``."""
        if isinstance(pattern, A.ConstructorPatternNode):
            return False
        if isinstance(pattern, A.StructPatternNode):
            return (
                pattern.type_name in self.scope.structs
                and pattern.type_name not in self.enums
                and all(self.is_tested(p) for p in pattern.field_patterns.values())
            )
        if isinstance(pattern, A.IdentifierPatternNode) and "::" in pattern.name:
            enum = self.enums.get(pattern.name.rpartition("::")[0])
            return enum is not None and not any(v.fields for v in enum.variants)
        return True

    def writes_assignment(self, assignment):
        return (
            self.target in _ASSIGN_MATCHES
            and assignment.operator == "="
            and _is_match(assignment.value)
            and not self.becomes_chain(assignment.value)
            and not _contains_match(assignment.target)
        )

    # Match values --------------------------------------------------------------------------------------------
    def moved(self, holder, field, statement=None):
        """``statement`` after the declaration of a variable for the first match in its ``field``."""
        statement = statement or holder
        root = getattr(holder, field, None)
        if not self.has_match(root):
            return None
        place = (holder, field, None)
        beside = []
        while not _is_match(get_child(*place)):
            node = get_child(*place)
            slots = [(node, *slot) for slot in child_slot_list(node)]
            found = next(s for s in slots if _contains_match(get_child(*s)))
            if isinstance(node, A.TernaryOpNode) and found[1] != "condition":
                self.refuse(
                    "in a branch of ?: is evaluated only when the branch is taken"
                )
            if (
                isinstance(node, A.BinaryOpNode)
                and node.operator in ("&&", "||")
                and get_child(*found) is node.right
            ):
                self.refuse(f"on the right of {node.operator} is not always evaluated")
            beside += [get_child(*slot) for slot in slots if slot != found]
            place = found
        if not all(is_pure(part) or _is_match(part) for part in beside):
            self.refuse(
                "beside a call or a change of a variable has no fixed order of evaluation"
            )
        match = get_child(*place)
        name = self.names.fresh("match_value")
        value_type = self.value_type(match, statement, root)
        set_child(*place, A.IdentifierNode(name))
        return [A.VariableNode(name, value_type, match), statement]

    def value_type(self, match, statement=None, root=None):
        """The type of a match value: that of its arms, or of what the statement gives it to."""
        found, complete = None, True
        for arm in match.arms:
            before, value = _arm_value(self.block(arm.body))
            self.scope.push()
            for name in _bound_names(arm.pattern):
                self.scope.declare(name, None)
            for item in before:
                if isinstance(item, A.VariableNode):
                    self.scope.declare(item.name, item.var_type)
            inferred = None
            if isinstance(value, A.IdentifierNode) and self.scope.lookup(value.name):
                declared = self.scope.lookup(value.name)
                inferred = self.scope.infer(value)
                if inferred is None:
                    self.scope.pop()
                    return declared
            elif value is not None and not _is_match(value):
                inferred = self.scope.infer(value)
            self.scope.pop()
            if inferred is None:
                complete = False
            else:
                found = inferred if found is None else _joined(found, inferred)
        given = None
        if root is match and isinstance(statement, A.ReturnNode):
            given = self.return_type
        elif isinstance(root, A.AssignmentNode) and root.value is match:
            given = self.scope.node_type(root.target)
            if given is None and self.scope.infer(root.target) is not None:
                given = type_node(self.scope.infer(root.target))
        if given is not None:
            return given
        if found is None or not complete and found.kind != "f":
            self.refuse(
                "value has arms whose type is not known; declare a variable for it"
            )
        return type_node(found)

    @staticmethod
    def block(body):
        return body if isinstance(body, A.BlockNode) else A.BlockNode([body])

    # Chains of if --------------------------------------------------------------------------------------------
    def value_chain(self, variable):
        """``T x = match ...`` as the declaration of ``x`` and a chain whose arms set it."""
        match = variable.initial_value
        variable.initial_value = None
        if variable.var_type is None or getattr(variable.var_type, "name", "") in (
            "auto",
            "void",
        ):
            variable.var_type = variable.vtype = self.value_type(match)
        variable.qualifiers = [q for q in variable.qualifiers or [] if q != "const"]
        variable.is_mutable = True
        if not all(self.is_tested(arm.pattern) for arm in match.arms):
            self.leave("on an enumeration that carries data has no translation")
        if not self.covers_all(match):
            self.refuse("value needs an arm for every value, such as a last arm '_'")
        for arm in match.arms:
            before, value = _arm_value(self.block(arm.body))
            if value is None:
                self.refuse("value has an arm that does not end in a value")
            target = A.IdentifierNode(variable.name)
            if any(
                isinstance(item, A.VariableNode) and item.name == variable.name
                for item in before
            ):
                self.refuse(
                    f"value sets '{variable.name}', which one of its arms hides"
                )
            arm.body = A.BlockNode(
                [
                    *before,
                    A.ExpressionStatementNode(A.AssignmentNode(target, value)),
                ]
            )
        return [variable, *self.chain(match, complete=True)]

    def covers_all(self, match):
        """Whether an arm runs for every value, so that the last one needs no test."""
        plain = [arm.pattern for arm in match.arms if arm.guard is None]
        if any(self.is_open(pattern) for pattern in plain):
            return True
        literals = {
            pattern.literal.value
            for pattern in plain
            if isinstance(pattern, A.LiteralPatternNode)
            and isinstance(pattern.literal.value, bool)
        }
        if literals == {True, False}:
            return match.arms[-1].guard is None
        names = {
            pattern.name
            for pattern in plain
            if isinstance(pattern, A.IdentifierPatternNode)
        }
        return match.arms[-1].guard is None and any(
            {f"{enum.name}::{variant.name}" for variant in enum.variants} <= names
            for enum in self.enums.values()
            if enum.variants
        )

    def is_open(self, pattern):
        """Whether ``pattern`` matches every value."""
        if isinstance(pattern, A.WildcardPatternNode):
            return True
        if isinstance(pattern, A.IdentifierPatternNode):
            return "::" not in pattern.name
        return isinstance(pattern, A.StructPatternNode) and all(
            self.is_open(part) for part in pattern.field_patterns.values()
        )

    def chain(self, match, complete=False):
        subject, before = match.expression, []
        # A function that a guard calls can change the variable that the match goes over.
        held = any(
            arm.guard and not is_pure(arm.guard, self.pure) for arm in match.arms
        )
        if not isinstance(subject, A.LiteralNode) and (
            held or not isinstance(subject, A.IdentifierNode)
        ):
            declared = self.scope.node_type(subject)
            if declared is None:
                value = self.scope.infer(subject)
                if value is None:
                    self.leave("goes over a value whose type is not known")
                declared = type_node(value)
            name = self.names.fresh("match_subject")
            before.append(A.VariableNode(name, declared, subject))
            self.scope.declare(name, declared)
            subject = A.IdentifierNode(name)
        rest = self.arms(match.arms, subject, complete)
        if before:
            return [A.BlockNode([*before, *rest])]
        return rest

    def arms(self, arms, subject, complete):
        """The statements that run the first of ``arms`` that matches ``subject``."""
        if not arms:
            return []
        arm, others = arms[0], arms[1:]
        tests, bindings = [], []
        self.pattern(arm.pattern, subject, tests, bindings)
        body = self.block(arm.body)
        if arm.guard is not None:
            guard = A.ExpressionStatementNode(arm.guard)
            if self.changes_variable(arm.guard, {name for name, _ in bindings}):
                self.refuse("has a guard that changes a variable")
            for name, value in bindings:
                replace_identifier(guard, name, value)
            tests.append(guard.expression)
        if bindings:
            for index, (name, value) in enumerate(bindings):
                if name in read_names(value):
                    # In C, ``int n = n;`` reads the variable it declares.
                    self.names.hide(body, name)
                    fresh = self.names.fresh(name)
                    replace_identifier(body, name, A.IdentifierNode(fresh))
                    name = fresh
                bindings[index] = self.binding(name, value)
            body = A.BlockNode([*bindings, body])
        if complete and not others:
            tests = []
        rest = self.arms(others, subject, complete)
        if not tests:
            return [body]
        later = None
        if len(rest) == 1 and isinstance(rest[0], (A.IfNode, A.BlockNode)):
            later = rest[0]
        elif rest:
            later = A.BlockNode(rest)
        return [A.IfNode(_all(tests), body, later)]

    def changes_variable(self, guard, bound):
        """Whether ``guard`` assigns a variable, or gives a name of its pattern to a call that may write it."""
        for node in guard.walk():
            if isinstance(node, A.AssignmentNode):
                return True
            if isinstance(node, A.UnaryOpNode) and node.op in ("++", "--"):
                return True
            if isinstance(node, A.FunctionCallNode) and any(
                read_names(argument) & bound for argument in node.arguments or []
            ):
                if not is_pure(node, self.pure):
                    return True
        return False

    def binding(self, name, value):
        declared = self.scope.node_type(value)
        if declared is None:
            inferred = self.scope.infer(value)
            if inferred is None:
                self.refuse(f"binds '{name}' to a value whose type is not known")
            declared = type_node(inferred)
        return A.VariableNode(name, declared, value)

    def pattern(self, pattern, subject, tests, bindings):
        """Add the tests and the names of ``pattern`` on ``subject``."""
        if isinstance(pattern, A.WildcardPatternNode):
            return
        if not self.is_tested(pattern):
            self.leave("on an enumeration that carries data has no translation")
        if isinstance(pattern, A.LiteralPatternNode):
            literal = pattern.literal
            if literal.value is True:
                tests.append(clone(subject))
            elif literal.value is False:
                tests.append(A.UnaryOpNode("!", clone(subject)))
            else:
                tests.append(A.BinaryOpNode(clone(subject), "==", literal))
            return
        if isinstance(pattern, A.IdentifierPatternNode):
            if pattern.name == "..":
                return
            if "::" not in pattern.name:
                bindings.append((pattern.name, clone(subject)))
                return
            tests.append(
                A.BinaryOpNode(clone(subject), "==", A.IdentifierNode(pattern.name))
            )
            return
        for member, part in pattern.field_patterns.items():
            place = A.MemberAccessNode(clone(subject), member)
            self.pattern(part, place, tests, bindings)


def _all(tests):
    result = tests[0]
    for test in tests[1:]:
        result = A.BinaryOpNode(result, "&&", test)
    return result


def _leaves_loop(node):
    """Whether a ``break`` under ``node`` leaves a loop that is around ``node``."""
    if isinstance(node, A.BreakNode):
        return True
    loops = (A.ForNode, A.ForInNode, A.WhileNode, A.DoWhileNode, A.LoopNode)
    if not isinstance(node, A.ASTNode) or isinstance(node, (*loops, A.SwitchNode)):
        return False
    return any(_leaves_loop(get_child(node, *slot)) for slot in child_slot_list(node))


def _bound_names(pattern):
    if isinstance(pattern, A.IdentifierPatternNode):
        return [] if "::" in pattern.name or pattern.name == ".." else [pattern.name]
    parts = []
    if isinstance(pattern, A.StructPatternNode):
        parts = pattern.field_patterns.values()
    elif isinstance(pattern, A.ConstructorPatternNode):
        parts = pattern.arguments
    return [name for part in parts for name in _bound_names(part)]


def lower_match_statements(program, target) -> None:
    """Move match values out of expressions, and write every match as ``if`` where the target has no ``match``."""
    target = str(target or "").lower()
    if target in _NATIVE or not isinstance(program, A.ShaderNode):
        return
    if any(
        isinstance(getattr(function, "body", None), A.BlockNode)
        and _contains_match(function.body)
        for function in iter_functions(program)
    ):
        if target not in _NO_MATCH:
            _Matches(program, target).run_program()
            return
        original = copy.deepcopy(program)
        try:
            _Matches(program, target).run_program()
        except _LeftToGenerator:
            vars(program).update(vars(original))
