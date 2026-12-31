"""Depth comparisons at a chosen level of detail, for WGSL.

HLSL's ``SampleCmpLevel``, ``SampleCmpGrad`` and ``SampleCmpBias``, Metal's ``sample_compare`` with ``level``,
``gradient2d`` or ``bias`` and GLSL's ``textureLod``, ``textureGrad`` and biased ``texture`` on a shadow sampler choose
the mip level of a comparison. WGSL has two comparisons: ``textureSampleCompareLevel`` reads level 0, and
``textureSampleCompare`` the level that the change of the coordinate between neighbouring pixels selects (WGSL section
17.7). What the sampler compares and how it filters is not known to a shader, so the comparison cannot be computed
from ``textureLoad``.

A fragment shader can give ``textureSampleCompare`` any change it wants, because the four pixels of a quad run
together. In four turns, one for each pixel of the quad, all four sample around that pixel's coordinate, each moved by
the wanted change in its direction. The pixel whose turn it is samples at its own coordinate and keeps the result. The
helpers of :mod:`..codegen.wgsl_quad_comparisons` do so. They need the pixel's place in the quad, which
:func:`place_quad_comparisons` stores in a private variable where the fragment shader starts.

All four pixels must take part. A comparison with a level or a gradient may stand in a branch that only some of them
take, or behind an exit, where WGSL's compilers refuse ``textureSampleCompare`` (WGSL section 15.2, "Uniformity"). It
is refused there with :class:`QuadComparisonUnsupportedError`, and so is one of another stage, which has no quads. A
bias needs the coordinate's own change, so in the source language it already stands where every pixel comes along.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .builtin_input_reads import _existing_source, _position_input, stage_entries
from .exits_before_barriers import (
    _LOOPS,
    _branches,
    _is_writable,
    _nodes,
    _Program,
    _root,
    _statements,
    _uniform_memory,
    _Uniformity,
    _written,
    workgroup_parameters,
)
from .hub_types import call_name, is_pure_callee, type_from_name, type_from_node
from .rewrite import child_values
from .scoped_walk import ScopedWalker
from .unwritten_buffers import unwritten_buffers

__all__ = [
    "COMPARISONS",
    "QUAD_PIXEL",
    "QuadComparisonUnsupportedError",
    "comparison_level",
    "place_quad_comparisons",
]

QUAD_PIXEL = "cgl_quad_pixel"
_EXITS = (A.ReturnNode, A.BreakNode, A.ContinueNode)
# The comparisons by name: how they choose the level, the operands behind the texture, sampler, coordinate and
# reference that do, and whether a constant offset follows (for the bias it stands in front).
COMPARISONS = {
    f"textureCompare{projective}{form}{offset}": (kind, count, bool(offset))
    for projective in ("", "Proj")
    for form, kind, count in (
        ("", "bias", 1),
        ("Lod", "level", 1),
        ("Grad", "gradient", 2),
    )
    for offset in ("", "Offset")
}


class QuadComparisonUnsupportedError(TranslationDiagnostic):
    """A depth comparison at a chosen level of detail where the pixels of a quad do not sample together."""

    def __init__(self, operation, reason, *, source_location=None):
        self.operation = operation
        self.source_location = source_location
        self.missing_capabilities = ("wgsl.compare-level",)
        super().__init__(
            f"'{operation}' compares at a chosen level of detail, which WGSL's textureSampleCompare only does where "
            f"the four pixels of a quad sample together: {reason}. Move the call to the top of a fragment shader, or "
            "use level 0",
            target="wgsl",
            code=f"{CODE_PREFIX}wgsl-compare-level-unsupported",
        )


def comparison_level(operation, arguments, has_sampler):
    """How the comparison ``operation`` chooses its level, or ``None`` for level 0 and the implicit level."""
    form = COMPARISONS.get(operation)
    if form is None:
        return None
    kind, count, offset = form
    if len(arguments) != 3 + has_sampler + count + offset:
        return None
    if kind == "level":
        level = arguments[3 + has_sampler]
        if isinstance(level, A.LiteralNode) and level.value in {0, 0.0}:
            return None
    return kind


class _Comparisons(ScopedWalker):
    """Finds the comparisons that need the pixels of a quad."""

    def __init__(self, program):
        super().__init__(program)
        self.found = {}

    def visit(self, node):
        if (
            not isinstance(node, A.FunctionCallNode)
            or call_name(node) not in COMPARISONS
        ):
            return
        arguments = node.arguments or []
        separate = len(arguments) > 3 and self.scope.is_separate_sampler(arguments[1])
        kind = comparison_level(call_name(node), arguments, bool(separate))
        if kind is not None:
            self.found[id(node)] = node, kind


class _Facts(_Program):
    """The names of a program with one value in a draw; the comparisons count as what must run together."""

    def __init__(self, program, target, found):
        self.found = found
        super().__init__(program, target)

    def loads_uniformly(self, node):
        return id(node) in self.found or super().loads_uniformly(node)

    def has_effect(self, root, seen):
        """Whether ``root`` does more than compute a scalar or a vector from what it reads."""
        nodes = list(_nodes(root))
        own = {node.name for node in nodes if isinstance(node, A.VariableNode)}
        for node in nodes:
            written = _written(node)
            if written is not None and _root(written) not in own:
                return True
            if isinstance(node, (A.ArrayLiteralNode, A.ConstructorNode, A.MatchNode)):
                return True
            if isinstance(node, A.IdentifierNode) and node.name == "discard":
                return True
            if isinstance(node, A.FunctionCallNode) and self._call_has_effect(
                call_name(node), seen
            ):
                return True
        return False

    def _call_has_effect(self, name, seen):
        overloads = self.functions.get(name)
        if overloads is None:
            return type_from_name(name) is None and not (
                name.startswith("texture") or is_pure_callee(name)
            )
        if name in seen:
            return False
        seen.add(name)
        return any(
            type_from_node(function.return_type) is None
            or any(map(_is_writable, function.parameters or []))
            or self.has_effect(function.body, seen)
            for function in overloads
        )


class _Reach:
    """Which comparisons of the fragment shaders ``entries`` the pixels of a quad do not make together, by their ids.

    Some pixels skip those in :attr:`apart`, and may take another texture for those in :attr:`scattered`.
    """

    def __init__(self, facts, entries):
        self.facts = facts
        self.functions = workgroup_parameters(facts, entries, _draw_parameters)
        self.apart, self.scattered = set(), set()
        self.together = {id(entry): True for _, entry, _, _ in entries}
        pending = [entry for _, entry, _, _ in entries]
        while pending:
            function = pending.pop()
            for callee, together in self._calls(function):
                known = self.together.get(id(callee))
                if known is None or (known and not together):
                    self.together[id(callee)] = together
                    pending.append(callee)

    def _calls(self, function):
        """The program's functions that ``function`` calls, each with whether the whole quad makes the call."""
        _, uniform = self.functions.get(id(function)) or (function, set())
        self.values = _Uniformity(self.facts, function, uniform)
        self.calls = []
        self._list(_statements(function.body), self.together[id(function)])
        return self.calls

    def _list(self, statements, together):
        for statement in statements:
            self._visit(statement, together)
            together = together and not self._leaves_unevenly(statement, _EXITS)

    def _visit(self, node, together):
        if node is None:
            return
        if isinstance(node, A.BlockNode):
            self._list(node.statements, together)
        elif isinstance(node, A.CaseNode):
            self._list(node.statements, together)
        elif isinstance(node, A.IfNode):
            conditions = [node.condition, *node.else_if_conditions]
            inside = together and all(map(self.values.value, conditions))
            self._visit(node.condition, together)
            for condition in node.else_if_conditions:
                self._visit(condition, inside)
            for branch in _branches(node):
                self._list(branch, inside)
        elif isinstance(node, A.SwitchNode):
            self._visit(node.expression, together)
            inside = together and self.values.value(node.expression)
            for child in child_values(node):
                if child is not node.expression:
                    self._visit(child, inside)
        elif isinstance(node, _LOOPS):
            inside = (
                together
                and self.values.even_loop(node)
                and not any(
                    self._leaves_unevenly(statement, A.ReturnNode)
                    for statement in _statements(node.body)
                )
            )
            for child in child_values(node):
                self._visit(child, inside)
        elif isinstance(node, A.BinaryOpNode) and node.operator in ("&&", "||"):
            self._visit(node.left, together)
            self._visit(node.right, together and self.values.value(node.left))
        elif isinstance(node, A.TernaryOpNode):
            self._visit(node.condition, together)
            # WGSL output selects between two values that change nothing, so every pixel computes both.
            inside = together and (
                self.values.value(node.condition)
                or not self.facts.has_effect(node, set())
            )
            self._visit(node.true_expr, inside)
            self._visit(node.false_expr, inside)
        else:
            inside = together and not isinstance(node, A.MatchNode)
            for child in child_values(node):
                self._visit(child, inside)
            if isinstance(node, A.FunctionCallNode):
                self._visit_call(node, together)

    def _visit_call(self, node, together):
        if id(node) in self.facts.found:
            # A texture that is chosen by a number is chosen with branches.
            if not all(map(self._is_shared, node.arguments[:2])):
                self.scattered.add(id(node))
            if not together:
                self.apart.add(id(node))
        for function in self.facts.functions.get(call_name(node), ()):
            self.calls.append((function, together))

    def _is_shared(self, resource):
        while isinstance(resource, A.ArrayAccessNode):
            if not self.values.value(resource.index_expr):
                return False
            resource = resource.array_expr
        return True

    def _leaves_unevenly(self, statement, exits, same=True):
        """Whether only some of the pixels that reach ``statement`` take one of the jumps ``exits`` in it."""
        if isinstance(statement, exits):
            return not same
        if isinstance(statement, _LOOPS):
            exits = A.ReturnNode
            same = same and self.values.even_loop(statement)
        elif isinstance(statement, A.IfNode):
            conditions = [statement.condition, *statement.else_if_conditions]
            same = same and all(map(self.values.value, conditions))
        elif isinstance(statement, A.SwitchNode):
            # A break in it ends its own cases only.
            if exits is _EXITS:
                exits = (A.ReturnNode, A.ContinueNode)
            same = same and self.values.value(statement.expression)
        elif isinstance(statement, A.MatchNode):
            same = False
        return any(
            self._leaves_unevenly(child, exits, same)
            for child in child_values(statement)
        )


def _draw_parameters(facts, entry):
    """The parameters of a fragment shader with one value in a draw: the resources that nothing writes."""
    return unwritten_buffers(entry) | {
        parameter.name
        for parameter in entry.parameters or []
        if _uniform_memory(parameter.param_type)
    }


def place_quad_comparisons(program, target) -> int:
    """Store the pixel's position for the comparisons at a chosen level; returns how many there are."""
    if target != "wgsl" or not isinstance(program, A.ShaderNode):
        return 0
    walker = _Comparisons(program)
    walker.run_program()
    found = walker.found
    if not found:
        return 0
    entries = stage_entries(program)
    fragments = [entry for entry in entries if entry[0] == "fragment"]
    facts = _Facts(program, target, found)
    others = _reached(facts, [e for e in entries if e[0] != "fragment"])
    reach = _Reach(facts, fragments)
    for key, (node, kind) in found.items():
        reason = None
        if key in others:
            reason = "another stage than the fragment stage makes the call"
        elif kind != "bias" and key in reach.apart:
            reason = "not every pixel of a quad makes the call"
        elif key in reach.scattered:
            reason = "the pixels of a quad may choose different textures"
        if reason:
            raise QuadComparisonUnsupportedError(
                call_name(node),
                reason,
                source_location=getattr(node, "source_location", None),
            )
    program.global_variables.append(
        A.VariableNode(QUAD_PIXEL, A.VectorType(A.PrimitiveType("float"), 2))
    )
    for _, entry, _, _ in fragments:
        position = (
            _existing_source(program, entry, "gl_FragCoord")
            or _position_input(program, entry)
            or A.IdentifierNode("gl_FragCoord")
        )
        stored = A.AssignmentNode(
            A.IdentifierNode(QUAD_PIXEL), A.MemberAccessNode(position, "xy")
        )
        entry.body.statements.insert(0, A.ExpressionStatementNode(stored))
    return len(found)


def _reached(facts, entries):
    """The ids of the comparisons that a function of ``entries`` reaches."""
    pending = [entry for _, entry, _, _ in entries]
    seen, reached = set(), set()
    while pending:
        node = pending.pop()
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        if id(node) in facts.found:
            reached.add(id(node))
        if isinstance(node, A.FunctionCallNode):
            pending += facts.functions.get(call_name(node), ())
        pending += child_values(node)
    return reached
