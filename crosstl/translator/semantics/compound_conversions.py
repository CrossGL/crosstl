"""The type a compound assignment computes in, written out where the target would use another one.

In C and C++, ``x op= e`` is ``x = T(x op e)`` with ``x`` evaluated once ([expr.ass]/6): the operands are converted to
their common type, and the result to the type ``T`` of ``x``. MSL, CUDA, HIP, OpenCL C, HLSL and CrossGL follow this,
so an ``int`` ``x`` of -7 becomes -10 through ``x *= 1.5f``, and 2147483644 through ``x /= 2u``. Slang converts ``e``
to ``T`` first and computes in ``T``, as WGSL, SPIR-V, Rust and Mojo have to, and gives -7 and -3.

:func:`write_compound_conversions` therefore writes ``x = int(float(x) * 1.5f)`` and ``x = int(uint(x) / 2u)`` for
those targets, and ``x *= int(1.5f)`` in a program that comes from Slang, for the others. Only assignments whose
result depends on the type are changed: ``+``, ``-`` and ``*`` of integers give the same low bits in every type.

``x`` is read and written then. An index with an effect, and a value that may write ``x``, are computed once in
locals before the statement. In an expression, such as an arm of ``?:`` or the step of a loop, a comma expression
computes them: ``(k = i++, x[k] = int(float(x[k]) * 1.5f))``. The targets without one refuse the assignment there with
:class:`CompoundConversionUnsupportedError`. The value of ``x[i++]++`` for a small type that the target does not have is
written that way too: ``(k = i++, old = x[k], x[k] = half(x[k] + 1), old)``.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .bfloat16 import bfloat16_type
from .compound_values import CompoundValueHoister
from .hub_types import (
    INT32,
    UINT32,
    HubType,
    arithmetic_result,
    iter_functions,
    iter_structs,
    promote,
)
from .narrow import _is_union_layout
from .narrow_arithmetic import is_element
from .rewrite import (
    call,
    child_slot_list,
    clone,
    get_child,
    is_pure,
    pure_user_function_names,
    set_child,
)
from .scoped_walk import ScopedWalker

__all__ = ["CompoundConversionUnsupportedError", "write_compound_conversions"]

# Targets that compute ``x op= e`` in the type of ``x``.
_CONVERTING_TARGETS = frozenset({"vulkan", "wgsl", "slang", "rust", "mojo"})
# 8- and 16-bit integers, and halves, have passes of their own for these targets (``narrow.py``, ``half.py``).
_LEGALIZING_TARGETS = frozenset({"vulkan", "wgsl"})
# The targets that write an update of a half out, and refuse one whose place has an effect.
_HALF_TARGETS = frozenset({"directx", "vulkan", "wgsl"})
_REFUSING_TARGETS = _LEGALIZING_TARGETS | {"opengl"}
# The targets that hold a union as the words of its bytes and write other members into them.
_UNION_TARGETS = frozenset({"directx", "opengl"})
# Targets that follow C, except that DXC divides and shifts a 16-bit integer in 16 bits.
_C_TARGETS = frozenset({"directx", "opengl", "metal", "cuda", "hip", "opencl"})
# Targets with a comma operator, or SPIR-V, whose output computes the operands in order.
_COMMA_TARGETS = frozenset({"directx", "opengl", "slang", "vulkan"})
_OPERATORS = frozenset({"+=", "-=", "*=", "/=", "%="})
_BIT_OPERATORS = frozenset({"&=", "|=", "^=", "<<=", ">>="})
_HALF = HubType("f", 16)
_CONSTRUCTORS = {
    ("i", 8): ("int8_t", "i8vec"),
    ("i", 16): ("int16_t", "i16vec"),
    ("i", 32): ("int", "ivec"),
    ("i", 64): ("int64_t", "i64vec"),
    ("u", 8): ("uint8_t", "u8vec"),
    ("u", 16): ("uint16_t", "u16vec"),
    ("u", 32): ("uint", "uvec"),
    ("u", 64): ("uint64_t", "u64vec"),
    ("f", 16): ("float16_t", "f16vec"),
    ("f", 32): ("float", "vec"),
    ("f", 64): ("double", "dvec"),
}


class CompoundConversionUnsupportedError(TranslationDiagnostic):
    """A compound assignment that computes in another type than its target's, where its operands cannot be kept."""

    def __init__(self, operator, target, *, source_location=None):
        self.source_location = source_location
        self.missing_capabilities = (f"{target}.compound-conversion",)
        super().__init__(
            f"the compound assignment '{operator}' converts its target to another type to compute, and its operands "
            "have effects that cannot be moved before it",
            target=target,
            code=f"{CODE_PREFIX}{target}-compound-conversion-unsupported",
        )


def _fits(value, stored: HubType) -> bool:
    """Whether ``value`` is a literal of the integer type ``stored``."""
    number = getattr(value, "value", None)
    if (
        not isinstance(value, A.LiteralNode)
        or type(number) is not int
        or stored.kind == "f"
    ):
        return False
    return 0 <= number < 1 << (stored.bits - (stored.kind == "i"))


def _converted(expression, scalar: HubType, lanes: int):
    name, vector = _CONSTRUCTORS[scalar.kind, scalar.bits]
    conversion = call(name if lanes == 1 else f"{vector}{lanes}", [expression])
    conversion.source_location = getattr(expression, "source_location", None)
    return conversion


class _CompoundConversions(ScopedWalker):
    def __init__(self, program, source, target):
        super().__init__(program)
        self.source, self.target = source, target
        functions = list(iter_functions(program))
        # A call of a structure's name builds it, or reads an address as a reference to it.
        built = {str(struct.name) for struct in program.structs or []}
        built -= {str(function.name) for function in functions}
        self.pure = pure_user_function_names(functions) | built
        self.unions = {
            struct.name for struct in iter_structs(program) if _is_union_layout(struct)
        }
        self.values = CompoundValueHoister(program)
        self.function = None
        # The declarations that go before a rewritten assignment, by the id of the assignment.
        self.before = {}
        # The variables that comma expressions assign, declared where the function starts.
        self.locals = []
        # The increments whose parent, visited next, tells whether their value is used, each with its type.
        self.updates = {}

    def run(self, function, stage):
        self.function = function
        super().run(function, stage)
        waiting = None
        while self.target in _COMMA_TARGETS and len(self.before) not in (0, waiting):
            waiting = len(self.before)
            self.sequence(function)
        if self.locals:
            function.body.statements[:0] = self.locals
            self.locals = []

    def sequence(self, function):
        """Compute the operands of the assignments that are still waiting in comma expressions around them.

        An assignment in an operand of another one is only in the function's body once that one has been written.
        """
        for parent in list(function.body.walk()):
            for field, key in child_slot_list(parent):
                node, _, declarations = self.before.get(
                    id(get_child(parent, field, key)), (None, None, None)
                )
                if node is None or get_child(parent, field, key) is not node:
                    continue
                del self.before[id(node)]
                sequence = A.CommaExpressionNode([*self.steps(declarations), node])
                set_child(parent, field, key, sequence)

    def steps(self, declarations):
        """The assignments of the values of ``declarations``, which move to the start of the function."""
        steps = []
        for declaration in declarations:
            name = A.IdentifierNode(declaration.name)
            steps.append(A.AssignmentNode(name, declaration.initial_value, "="))
            declaration.initial_value = None
        self.locals += declarations
        return steps

    def visit(self, node):
        if self.updates:
            self.used_updates(node)
        if isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--"):
            stored = self.scope.infer(node.operand)
            if stored is not None and self.is_sequenced(node, stored):
                self.updates[id(node)] = node, stored
        elif isinstance(node, A.AssignmentNode) and (
            node.operator in _OPERATORS or node.operator in _BIT_OPERATORS
        ):
            self.assignment(node)
        elif isinstance(node, A.ExpressionStatementNode):
            self.step(node)
        elif self.before and isinstance(getattr(node, "statements", None), list):
            statements = []
            for statement in node.statements:
                inner = getattr(statement, "expression", None)
                for held in (statement, inner):
                    statements += self.before.pop(id(held), (None, None, []))[2]
                statements.append(statement)
            node.statements[:] = statements

    def visit_declaration(self, node):
        if self.updates:
            self.used_updates(node)

    def is_sequenced(self, node, stored) -> bool:
        """Whether the target has no form for the value of the increment ``node`` of a ``stored``."""
        effect = not is_pure(node.operand, self.pure)
        if stored != _HALF.with_lanes(stored.lanes):
            return effect and self.is_rewritten(node.operand, stored)
        if self.target == "opengl":
            return effect or node.is_postfix
        return self.target == "vulkan"

    def used_updates(self, parent):
        """Write out the increments that are operands of ``parent``, unless it does not use their value."""
        for field, key in child_slot_list(parent):
            node = get_child(parent, field, key)
            node, stored = self.updates.pop(id(node), (None, None))
            if (
                node is None
                or self.target not in _COMMA_TARGETS
                or isinstance(parent, A.ExpressionStatementNode)
                or isinstance(parent, A.ForNode)
                and field == "update"
            ):
                continue
            declarations = []
            self.keep_indices(node.operand, declarations)
            if not is_pure(node.operand, self.pure):
                continue  # The target has its own refusal.
            before = self.steps(declarations)
            value = A.BinaryOpNode(
                clone(node.operand),
                node.operator[0],
                A.LiteralNode(1, A.PrimitiveType("int")),
            )
            value = _converted(value, stored.scalar, stored.lanes)
            written = A.AssignmentNode(node.operand, value, "=")
            after = []
            if node.is_postfix:
                old = []
                after.append(self.keep(clone(node.operand), stored, old))
                before += self.steps(old)
            sequence = A.CommaExpressionNode([*before, written, *after])
            sequence.source_location = getattr(node, "source_location", None)
            set_child(parent, field, key, sequence)

    def step(self, statement):
        """Write the statement ``x[j++]++`` on a small type as ``x[j++] += 1``, whose index can be moved.

        So is ``u.x++`` of a union, whose member ``x`` the target has no variable of.
        """
        node = statement.expression
        if not isinstance(node, A.UnaryOpNode) or node.operator not in ("++", "--"):
            return
        stored = self.scope.infer(node.operand)
        if stored is None or (
            is_pure(node.operand, self.pure) and not self.is_union_member(node.operand)
        ):
            return
        half = stored.scalar == _HALF and self.target in _HALF_TARGETS | {"opengl"}
        if half or self.is_rewritten(node.operand, stored):
            one = A.LiteralNode(1, A.PrimitiveType("int"))
            statement.expression = A.AssignmentNode(
                node.operand,
                one,
                f"{node.operator[0]}=",
                source_location=getattr(node, "source_location", None),
            )
            self.assignment(statement.expression)

    def assignment(self, node):
        stored, value = self.scope.infer(node.target), self.scope.infer(node.value)
        if stored is None and self.is_bfloat_in_union(node.target):
            result = A.BinaryOpNode(clone(node.target), node.operator[:-1], node.value)
            set_child(node, "value", None, result)
            node.operator = "="
        if stored is None or value is None or "b" in (stored.kind, value.kind):
            return
        computed = arithmetic_result(stored, value)
        if computed.lanes != stored.lanes:
            return
        if self.source == "slang" and not self.is_exact(node, stored, value):
            changed = _converted(node.value, stored.scalar, value.lanes)
            set_child(node, "value", None, changed)
            value = stored.with_lanes(value.lanes)
            computed = promote(stored)
        if not self.is_rewritten(node.target, stored) and self.is_kept(
            node, stored, value
        ):
            return
        if node.operator in ("<<=", ">>="):
            computed = value = promote(stored)
        self.keep_operands(node, value)
        left = _converted(clone(node.target), computed.scalar, stored.lanes)
        right = node.value
        if value.scalar != computed.scalar:
            right = _converted(right, computed.scalar, value.lanes)
        result = A.BinaryOpNode(left, node.operator[:-1], right)
        set_child(node, "value", None, _converted(result, stored.scalar, stored.lanes))
        node.operator = "="

    def is_rewritten(self, target, stored) -> bool:
        """Whether an assignment to the narrow integer ``target`` is written out whatever its value is.

        HLSL output holds an 8-bit element in 32 bits, and no store of it wraps. The passes for SPIR-V and WGSL and
        the GLSL generator write such assignments out, but refuse a target with an effect. HLSL and GLSL output reads
        and writes the member of a union with functions, unless it is the ``uint`` that holds the bytes.
        """
        if self.is_union_member(target) and stored.scalar != UINT32:
            return True
        if stored.kind == "f" or stored.bits > 16:
            return False
        if self.target == "directx":
            return stored.bits == 8 and is_element(target)
        return self.target in _REFUSING_TARGETS and not is_pure(target, self.pure)

    def is_union_member(self, target) -> bool:
        """Whether ``target`` lies in a member of a union."""
        if not self.unions or self.target not in _UNION_TARGETS:
            return False
        while isinstance(target, (A.ArrayAccessNode, A.MemberAccessNode)):
            if isinstance(target, A.MemberAccessNode):
                if self.scope.struct_name(target) in self.unions:
                    return True
                target = target.object_expr
            else:
                target = target.array_expr
        return False

    def is_bfloat_in_union(self, target) -> bool:
        return (
            self.is_union_member(target)
            and is_pure(target, self.pure)
            and bfloat16_type(self.scope.node_type(target)) is not None
        )

    def is_kept(self, node, stored, value) -> bool:
        """Whether the target takes the assignment as it is.

        The GLSL generator writes the conversions of integers of two types out itself, and others the updates of halves,
        unless the place has an effect.
        """
        if node.operator in ("<<=", ">>="):
            # C shifts the promoted int. Rust and HLSL shift in the storage
            # width, so counts at or above that width need the promotion.
            if self.target == "rust" and stored.lanes == 1:
                narrow = stored.kind in ("i", "u") and stored.bits < 32
            else:
                narrow = self.target == "directx" and stored in (
                    HubType("i", 16),
                    HubType("u", 16),
                )
            count = getattr(node.value, "value", None)
            return (
                not narrow
                or value.lanes != 1
                or type(count) is int
                and 0 <= count < stored.bits
            )
        if not is_pure(node.target, self.pure):
            if self.target == "opengl" and stored.scalar != value.scalar:
                return False
            if self.target in _HALF_TARGETS and stored.scalar == _HALF:
                return False
        return node.operator in _BIT_OPERATORS or self.is_exact(node, stored, value)

    def is_exact(self, node, stored, value) -> bool:
        """Whether the target computes the compound assignment ``node`` to what the source does."""
        computed = arithmetic_result(stored, value).scalar
        stored, value = stored.scalar, value.scalar
        if computed == stored or value == stored:
            return True
        if computed.kind != "f" and node.operator in ("+=", "-=", "*="):
            return stored.bits <= computed.bits
        if computed == INT32 and _fits(node.value, stored):
            return True
        if self.source == "slang":
            return False
        narrow = stored.kind != "f" and stored.bits < 32
        if self.target in _LEGALIZING_TARGETS:
            return narrow or stored == _HALF
        if self.target == "directx":
            if not narrow or stored.bits == 8:
                return not narrow or computed != UINT32
            # ``uint16_t x /= -3`` would divide by ``uint16_t(-3)``.
            return value.bits < stored.bits and value.kind in (stored.kind, "u")
        if self.target == "opengl":
            return is_pure(node.target, self.pure) and not self.is_written(node)
        return False

    def is_written(self, node) -> bool:
        """Whether computing the value of the assignment ``node`` may change its target."""
        return not is_pure(node.value, self.pure) and self.values.may_write(
            node.value, node.target, self.function
        )

    def keep_operands(self, node, value):
        """Move a value that may write the target, and indices with an effect, into locals before the statement."""
        effect = not is_pure(node.target, self.pure)
        declarations = []
        if self.is_written(node) or effect and not is_pure(node.value, self.pure):
            set_child(node, "value", None, self.keep(node.value, value, declarations))
        if effect:
            self.keep_indices(node.target, declarations)
        if not is_pure(node.target, self.pure):
            self.refuse(node, node.operator)
        if declarations:
            self.before[id(node)] = (node, node.operator, declarations)

    def keep_indices(self, place, declarations):
        """Move the indices with an effect of the lvalue ``place`` into locals."""
        while not isinstance(place, A.IdentifierNode):
            if isinstance(place, A.ArrayAccessNode):
                index = self.scope.infer(place.index_expr)
                if not is_pure(place.index_expr, self.pure) and index in (
                    INT32,
                    UINT32,
                ):
                    kept = self.keep(place.index_expr, index, declarations)
                    set_child(place, "index_expr", None, kept)
                place = place.array_expr
            elif isinstance(place, A.MemberAccessNode):
                place = place.object_expr
            elif isinstance(place, A.SwizzleNode):
                place = place.vector_expr
            else:
                break

    def keep(self, expression, value, declarations):
        name = self.values.fresh_name()
        scalar, _ = _CONSTRUCTORS[value.kind, value.bits]
        declared = A.PrimitiveType(scalar)
        if value.lanes > 1:
            declared = A.VectorType(declared, value.lanes)
        declarations.append(
            A.VariableNode(name=name, var_type=declared, initial_value=expression)
        )
        self.scope.declare(name, declared)
        return A.IdentifierNode(name)

    def refuse(self, node, operator):
        raise CompoundConversionUnsupportedError(
            operator,
            self.target,
            source_location=getattr(node, "source_location", None),
        )


def write_compound_conversions(program, source, target) -> None:
    """Write out the conversions of the compound assignments in ``program`` that ``target`` would compute otherwise."""
    if not isinstance(program, A.ShaderNode):
        return
    source = str(source or "").lower()
    targets = (
        _C_TARGETS if source == "slang" else _CONVERTING_TARGETS | {"directx", "opengl"}
    )
    if target not in targets:
        return
    walker = _CompoundConversions(program, source, target)
    walker.run_program()
    for node, operator, _ in walker.before.values():
        walker.refuse(node, operator)
