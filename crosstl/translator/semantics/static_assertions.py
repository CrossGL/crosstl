"""``static_assert`` declarations: checked once at translation time, then removed.

A static assertion (C++17 [dcl.dcl]/6, MSL 4.1 section 1.4, HLSL 2021) declares nothing and has no run-time effect:
it makes the program ill-formed when its constant condition is false. CrossGL keeps the declaration, at shader, stage
and structure scope in ``ShaderNode.static_assertions`` and in a block as a statement, so the Metal importer's
assertions are not lost on the way to a target. GLSL, WGSL and SPIR-V have no such declaration, and the other
generators do not print one. The parser used to skip a shader-scope assertion token by token, and printed a
block-scope one as a call of an undeclared ``static_assert`` function.

:func:`resolve_static_assertions` evaluates each condition, for every target, and removes the assertion when it
holds. A false condition raises :class:`StaticAssertionFailedError`. A condition the translator cannot evaluate raises
:class:`StaticAssertionUnresolvedError`: dropping it would translate a program its source compiler might reject.

The evaluator covers integral constant expressions over integer and boolean literals, the program's integer
``const`` declarations and enumerators, ``sizeof`` already folded by :mod:`.sizeof_values`, the arithmetic, bitwise,
shift, comparison and logical operators, ``!`` and ``?:``, and conversions to integer types and ``bool``. Every value
it computes, constants included, must lie in ``[0, 2**31 - 1]``: there a value means the same in every signed and
unsigned integer type of 32 bits or more, so the result does not depend on the usual arithmetic conversions
(C++17 [expr]/11), on wrap-around or on the sign of a quotient. Anything else, a negative or larger value included,
is unresolved. A block-scope condition may name the integer ``const`` locals declared before it in its block or an
enclosing one. A structure assertion can read earlier static integral constants of that structure.
One that names another parameter or local of some function is unresolved, since that name may shadow
the program's constant.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .binding_constants import _AMBIGUOUS, INTEGER_TYPES, _ConstantTable, _type_name
from .constant_calls import program_evaluators
from .hub_types import iter_structs
from .integral_types import convert_to_integer_type
from .storage_blocks import _declared_names, _walk

__all__ = [
    "StaticAssertionFailedError",
    "StaticAssertionUnresolvedError",
    "resolve_static_assertions",
]

_LARGEST = 2**31 - 1
_COMPARISONS = {
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
}
_ARITHMETIC = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "&": lambda a, b: a & b,
    "|": lambda a, b: a | b,
    "^": lambda a, b: a ^ b,
}


class StaticAssertionFailedError(TranslationDiagnostic):
    """A ``static_assert`` whose condition evaluates to false."""

    missing_capabilities = ()

    def __init__(self, target, condition, message):
        detail = f": {message}" if message else ""
        super().__init__(
            f"static assertion failed{detail} (condition {condition})",
            target=target,
            code=f"{CODE_PREFIX}static-assertion-failed",
        )


class StaticAssertionUnresolvedError(TranslationDiagnostic):
    """A ``static_assert`` whose condition the translator cannot evaluate."""

    def __init__(self, target, condition, reason):
        self.missing_capabilities = ("crossgl.static-assertion-evaluation",)
        super().__init__(
            f"static assertion {condition} cannot be checked at translation time: {reason}",
            target=target,
            code=f"{CODE_PREFIX}static-assertion-unresolved",
        )


class _Unresolved(Exception):
    pass


def _checked(value):
    if isinstance(value, bool):
        return int(value)
    if not isinstance(value, int) or value < 0 or value > _LARGEST:
        raise _Unresolved(
            f"the value {value} lies outside [0, {_LARGEST}], where integer types disagree"
        )
    return value


class _Evaluator:
    """Integral constant expressions of one program, every value bounded as the module docstring describes."""

    def __init__(self, program):
        self.table = _ConstantTable(program)
        # The first evaluator is the one of the functions that every stage may call.
        self.calls = next(iter(program_evaluators(program)))[1]
        self.values = {}
        self.pending = set()
        # Locals carry the declarations their initializer may name. For a
        # structure, one ordered table and a cut-off give each member its
        # earlier declarations without copying a growing dictionary per field.
        self.scope = {}
        self.member_limit = None
        self.member_values = {}

    def _local(self, name):
        declaration, scope = self.scope[name]
        qualifiers = {str(q) for q in getattr(declaration, "qualifiers", None) or []}
        type_name = self.table.aliases.resolve(
            _type_name(getattr(declaration, "var_type", None))
        )
        value = getattr(declaration, "initial_value", None)
        if "const" not in qualifiers or type_name not in INTEGER_TYPES or value is None:
            raise _Unresolved(f"{name} is not an integer constant")
        enclosing, self.scope = self.scope, scope
        try:
            return _checked(convert_to_integer_type(self.evaluate(value), type_name))
        finally:
            self.scope = enclosing

    def _member(self, declaration, index):
        qualifiers = {attribute.name for attribute in declaration.attributes}
        type_name = self.table.aliases.resolve(_type_name(declaration.member_type))
        if (
            "static" not in qualifiers
            or not qualifiers & {"const", "constant", "constexpr"}
            or qualifiers - {"static", "const", "constant", "constexpr"}
            or declaration.resource_qualifiers
            or type_name not in INTEGER_TYPES
            or declaration.default_value is None
        ):
            raise _Unresolved(f"{declaration.name} is not a static integer constant")
        enclosing, self.member_limit = self.member_limit, index
        try:
            value = self.evaluate(declaration.default_value)
            return _checked(convert_to_integer_type(value, type_name))
        finally:
            self.member_limit = enclosing

    def lookup(self, name):
        if name in self.scope:
            declaration, index = self.scope[name]
            if not isinstance(declaration, A.StructMemberNode):
                return self._local(name)
            if self.member_limit is None or index < self.member_limit:
                # Each initializer has its own fixed lexical scope. A chain
                # like k1 = k0 + k0 would otherwise double the work at each step.
                key = id(declaration)
                if key not in self.member_values:
                    self.member_values[key] = self._member(declaration, index)
                return self.member_values[key]
            if index == self.member_limit:
                raise _Unresolved(f"{name} is defined in terms of itself")
        if name in self.values:
            return self.values[name]
        entry = self.table.entries.get(name)
        if entry is None:
            raise _Unresolved(f"{name} is not an integer constant or enumerator")
        if entry is _AMBIGUOUS:
            raise _Unresolved(f"{name} names several constants")
        if entry[0] == "unresolved":
            raise _Unresolved(entry[1])
        if id(entry) in self.pending:
            raise _Unresolved(f"{name} is defined in terms of itself")
        self.pending.add(id(entry))
        # A program constant's initializer cannot see the locals or members
        # of the assertion which first asks for its value.
        enclosing, self.scope = self.scope, {}
        try:
            if entry[0] == "const":
                value = _checked(
                    convert_to_integer_type(self.evaluate(entry[2]), entry[3])
                )
            else:
                value = self._enumerator(entry)
        finally:
            self.scope = enclosing
            self.pending.discard(id(entry))
        self.values[name] = value
        return value

    def _enumerator(self, entry):
        _, enum, variant, previous = entry
        if getattr(variant, "value", None) is not None:
            return self.evaluate(variant.value)
        if previous is None:
            return 0
        return _checked(self.lookup(f"{enum.name}::{previous[2].name}") + 1)

    def evaluate(self, node):
        if isinstance(node, A.LiteralNode):
            return self._literal(node)
        if isinstance(node, A.IdentifierNode):
            if node.name in {"true", "false"}:
                return int(node.name == "true")
            return self.lookup(node.name)
        if isinstance(node, A.MemberAccessNode):
            owner = getattr(getattr(node, "object_expr", None), "name", None)
            member = getattr(node, "member", None)
            if isinstance(owner, str) and isinstance(member, str):
                return self.lookup(f"{owner}::{member}")
            raise _Unresolved("a member access is not a constant")
        if isinstance(node, A.BinaryOpNode):
            return self._binary(str(node.op), node.left, node.right)
        if isinstance(node, A.UnaryOpNode) and not getattr(node, "is_postfix", False):
            return self._unary(str(node.op), node.operand)
        if isinstance(node, A.TernaryOpNode):
            condition = self.evaluate(node.condition)
            true_value = self.evaluate(node.true_expr)
            false_value = self.evaluate(node.false_expr)
            return true_value if condition else false_value
        if isinstance(node, A.CastNode):
            return self._conversion(_type_name(node.target_type), [node.expression])
        if isinstance(node, A.FunctionCallNode):
            callee = _type_name(getattr(node, "function", None)) or _type_name(
                getattr(node, "name", None)
            )
            if self.calls.is_user_call(node):
                return self._user_call(node)
            return self._conversion(
                callee, list(getattr(node, "arguments", None) or [])
            )
        raise _Unresolved(f"{type(node).__name__} is not an integral constant")

    def _literal(self, node):
        value = node.value
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, int):
            return _checked(value)
        raise _Unresolved(f"the literal {value!r} is not an integer or boolean")

    def _user_call(self, node):
        """The result of a ``constexpr`` function of the program for the values of its arguments ([expr.const]/2)."""
        name = node.function.name
        if len(self.calls.overloads(name)) > 1:
            raise _Unresolved(f"{name} is overloaded")
        values = [
            A.LiteralNode(self.evaluate(argument), A.PrimitiveType("int"))
            for argument in node.arguments or []
        ]
        value = self.calls.value(A.FunctionCallNode(node.function, values))
        if not isinstance(value, int):
            raise _Unresolved(f"a call of {name} is not a constant")
        return _checked(int(value))

    def _conversion(self, type_name, arguments):
        type_name = self.table.aliases.resolve(type_name)
        if len(arguments) != 1:
            raise _Unresolved(f"a call of {type_name} is not a constant")
        if type_name == "bool":
            return int(self.evaluate(arguments[0]) != 0)
        if type_name in INTEGER_TYPES:
            return _checked(
                convert_to_integer_type(self.evaluate(arguments[0]), type_name)
            )
        raise _Unresolved(f"a call of {type_name} is not a constant")

    def _unary(self, operator, operand):
        value = self.evaluate(operand)
        if operator == "!":
            return int(value == 0)
        if operator == "+":
            return value
        if operator == "-":
            return _checked(-value)
        raise _Unresolved(f"operator {operator} is not evaluated")

    def _binary(self, operator, left_node, right_node):
        left = self.evaluate(left_node)
        right = self.evaluate(right_node)
        if operator == "&&":
            return int(bool(left) and bool(right))
        if operator == "||":
            return int(bool(left) or bool(right))
        if operator in _COMPARISONS:
            return int(_COMPARISONS[operator](left, right))
        if operator in _ARITHMETIC:
            return _checked(_ARITHMETIC[operator](left, right))
        if operator in {"/", "%"}:
            if right == 0:
                raise _Unresolved("the condition divides by zero")
            return left // right if operator == "/" else left % right
        if operator in {"<<", ">>"}:
            if right > 31:
                raise _Unresolved("the condition shifts by more than 31 bits")
            return _checked(left << right) if operator == "<<" else left >> right
        raise _Unresolved(f"operator {operator} is not evaluated")


def _condition_text(node):
    """A compact rendering of a condition for diagnostics."""
    if isinstance(node, A.LiteralNode):
        return (
            str(node.value).lower() if isinstance(node.value, bool) else str(node.value)
        )
    if isinstance(node, A.IdentifierNode):
        return str(node.name)
    if isinstance(node, A.BinaryOpNode):
        return f"({_condition_text(node.left)} {node.op} {_condition_text(node.right)})"
    if isinstance(node, A.UnaryOpNode):
        return f"{node.op}{_condition_text(node.operand)}"
    if isinstance(node, A.MemberAccessNode):
        return f"{_condition_text(node.object_expr)}.{node.member}"
    if isinstance(node, A.FunctionCallNode):
        callee = _type_name(getattr(node, "function", None)) or "call"
        arguments = ", ".join(_condition_text(a) for a in node.arguments or [])
        return f"{callee}({arguments})"
    if isinstance(node, A.TernaryOpNode):
        return (
            f"({_condition_text(node.condition)} ? {_condition_text(node.true_expr)}"
            f" : {_condition_text(node.false_expr)})"
        )
    return type(node).__name__


def _block_assertions(program):
    """Every block-scope assertion in source order, and the statement lists that hold them."""
    found, blocks = [], []
    for node in _walk(program):
        for field, value in vars(node).items():
            if field == "parent" or not isinstance(value, list):
                continue
            assertions = [
                item for item in value if isinstance(item, A.StaticAssertNode)
            ]
            if assertions:
                found.extend(assertions)
                blocks.append(value)
    return found, blocks


def _visible_locals(program):
    """The locals each block-scope assertion may name, by the assertion's ``id`` ([basic.scope.block])."""
    visible = {}

    def visit(node, scope):
        """Visit ``node``, adding what it declares to ``scope``; blocks and other nodes get a scope of their own."""
        if isinstance(node, A.StaticAssertNode):
            visible[id(node)] = dict(scope)
            return
        inner = dict(scope)
        for field, value in vars(node).items():
            if field in {"parent", "annotations"}:
                continue
            for item in value if isinstance(value, (list, tuple)) else [value]:
                if isinstance(item, A.ASTNode):
                    visit(item, inner)
        if isinstance(node, (A.VariableNode, A.ParameterNode)) and node.name:
            scope[node.name] = (node, dict(scope))

    for function in _walk(program):
        if isinstance(function, A.FunctionNode):
            visit(function, {})
    return visible


def _member_scope(program, assertion):
    """Earlier members of this structure, each with its own initializer scope."""
    context = assertion.get_annotation("member_scope")
    if not context:
        return {}
    token, names = context
    structures = [
        node
        for node in iter_structs(program)
        if isinstance(node, A.StructNode)
        and node.get_annotation("assertion_scope_token") == token
    ]
    if len(structures) != 1:
        raise _Unresolved("cannot identify the declaring structure")
    owner = structures[0]
    members = {
        member.name: member
        for member in owner.members
        if isinstance(member, A.StructMemberNode)
    }
    scope = {}
    for index, name in enumerate(names):
        if name in scope or name not in members:
            raise _Unresolved(
                f"cannot identify the declaration of {owner.name}::{name}"
            )
        scope[name] = (members[name], index)
    return scope


def resolve_static_assertions(program, target) -> int:
    """Check and remove every ``static_assert`` of ``program``; returns how many held.

    Raises :class:`StaticAssertionFailedError` or :class:`StaticAssertionUnresolvedError` for the first one that is
    false or cannot be evaluated.
    """
    if not isinstance(program, A.ShaderNode):
        return 0
    declared = list(getattr(program, "static_assertions", None) or [])
    program.static_assertions = []
    in_blocks, blocks = _block_assertions(program)
    if not declared and not in_blocks:
        return 0
    # Constants substituted by the source frontend often leave just
    # arithmetic on literals. Only a name lookup can depend on the locals
    # or parameters declared elsewhere in this program.
    needs_scope = any(
        isinstance(node, (A.IdentifierNode, A.MemberAccessNode, A.FunctionCallNode))
        for assertion in in_blocks
        for node in _walk(assertion.condition)
    )
    visible = _visible_locals(program) if needs_scope else {}
    for statements in blocks:
        statements[:] = [
            item for item in statements if not isinstance(item, A.StaticAssertNode)
        ]
    evaluator = _Evaluator(program)
    shadowed = _declared_names(program) if needs_scope else set()
    target = str(target or "")
    block_ids = {id(assertion) for assertion in in_blocks}
    for assertion in [*declared, *in_blocks]:
        condition = assertion.condition
        text = _condition_text(condition)
        try:
            evaluator.scope = visible.get(id(assertion)) or _member_scope(
                program, assertion
            )
            if id(assertion) in block_ids:
                names = {
                    node.name
                    for node in _walk(condition)
                    if isinstance(node, A.IdentifierNode)
                } - set(evaluator.scope)
                if names & shadowed:
                    raise _Unresolved(
                        f"{', '.join(sorted(names & shadowed))} may name a parameter or local"
                    )
            value = evaluator.evaluate(condition)
        except _Unresolved as error:
            raise StaticAssertionUnresolvedError(target, text, str(error)) from None
        if not value:
            raise StaticAssertionFailedError(target, text, assertion.message)
    return len(declared) + len(in_blocks)
