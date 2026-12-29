"""Mesh stages that set the number of their primitives, and write their outputs, in any order.

A Metal mesh function may call ``set_primitive_count`` from any invocation and at any point, also after it has written
the outputs, and most of them do::

    if (lid < 8) { mesh.set_vertex(lid, v); }
    if (lid == 0) { mesh.set_primitive_count(12); }

HLSL, GLSL and SPIR-V want one ``SetMeshOutputCounts`` that every invocation reaches before it writes an output.
:func:`order_mesh_outputs` gives an entry point that form.

* A count that can be computed before the first write moves there. The conditions around the call come with it: as they
  are, when they have one value in the workgroup, and else through a variable that the workgroup shares.
* A count that the writes themselves determine, such as the triangles a loop has kept, is known at the end. The outputs
  are kept in arrays until then, and each invocation stores the ones it wrote behind the call.
* Vertex indices that are written one component at a time become whole vectors (:mod:`.mesh_index_writes`), or are
  collected in shared memory, from which the first invocation writes them.

An early ``return`` then only skips the rest of the program's own statements. Functions that take the outputs as
arguments are written out where they are called.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .exits_before_barriers import _exit_names as exit_names
from .exits_before_barriers import _Program as ProgramFacts
from .exits_before_barriers import _uniform_parameters as uniform_parameters
from .exits_before_barriers import _Uniformity as Uniformity
from .exits_before_barriers import _written as written_operand
from .glsl_mesh_stages import workgroup_sizes
from .mesh_index_writes import IndexWrites, component_write, write_of, written_place
from .mesh_output_helpers import inline_mesh_output_helpers
from .rewrite import clone, is_pure, set_child
from .single_exit import single_exit_body
from .stage_varyings import FreshNames, literal_int, semantic, slots, stage_name, stages

__all__ = ["MeshOutputOrderError", "order_mesh_outputs"]

# The languages whose programs state the counts first, as the targets want them.
_ORDERED_SOURCES = frozenset(
    {"directx", "hlsl", "glsl", "opengl", "slang", "spirv", "vulkan", "wgsl", "rust"}
)
_ROLES = ("vertices", "primitives", "indices")
_ELEMENTS = {"vertices": "vertex", "primitives": "primitive", "indices": "primitive"}
_UINT, _BOOL = A.PrimitiveType("uint"), A.PrimitiveType("bool")
_INDEX = "gl_LocalInvocationIndex"
_INVOCATION = frozenset({_INDEX, "gl_LocalInvocationID", "gl_GlobalInvocationID"})
_PAYLOAD = frozenset({"mesh_payload", "payload"})
_COMPARISONS = {
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
}


class MeshOutputOrderError(TranslationDiagnostic):
    """A mesh stage whose outputs cannot be written after their count."""

    def __init__(self, target, detail, *, reason):
        self.reason_code = reason
        self.missing_capabilities = (f"{target}.mesh-output-order.{reason}",)
        super().__init__(
            f"{detail}; {target or 'the target'} wants the number of a mesh's primitives before its outputs",
            target=target,
            code=f"{CODE_PREFIX}mesh-output-order-unsupported",
        )


class _Misplaced(Exception):
    """An output is written, or the function left, before the counts are set for the whole workgroup."""


class _NotEarlier(Exception):
    """The counts cannot be computed before the first write."""


def order_mesh_outputs(program, target, source) -> int:
    """Set the counts of each mesh entry of ``program`` once and first; returns how many entries changed."""
    if source in _ORDERED_SOURCES or not isinstance(program, A.ShaderNode):
        return 0
    changed = 0
    for stage in stages(program):
        entry = getattr(stage, "entry_point", None)
        if stage_name(stage) != "mesh" or not isinstance(entry.body, A.BlockNode):
            continue
        outputs = _outputs(entry)
        if not outputs:
            continue
        _write_out_helpers(program, stage, target, outputs)
        if target == "metal":
            # Metal takes the outputs, the count and single vertex indices in any order.
            entry.sets_mesh_outputs_in_any_order = True
            continue
        changed += _Entry(program, target, stage, outputs).rewrite()
    return changed


def _outputs(function):
    """``{role: parameter}`` of the output arrays that ``function`` takes."""
    found = {}
    for parameter in function.parameters or []:
        for attribute in parameter.attributes or []:
            role = str(attribute.name).lower()
            if role in _ROLES and isinstance(parameter.param_type, A.ArrayType):
                found[role] = parameter
    return found


def _write_out_helpers(program, stage, target, outputs):
    names = {parameter.name for parameter in outputs.values()}
    for functions in program.functions, getattr(stage, "local_functions", None):
        for function in functions or []:
            if isinstance(function, A.FunctionNode):
                names.update(item.name for item in _outputs(function).values())

    def refuse(detail):
        raise MeshOutputOrderError(target, detail, reason="helper")

    inline_mesh_output_helpers(program, stage, names, refuse)


def _statements(node):
    if node is None:
        return []
    return node.statements if isinstance(node, A.BlockNode) else [node]


def _is_counts(node):
    return isinstance(node, A.MeshOpNode) and node.operation == "SetMeshOutputCounts"


def _call_of(statement):
    call = getattr(statement, "expression", None)
    return call if _is_counts(call) else None


def _calls(statements):
    return [n for statement in statements for n in statement.walk() if _is_counts(n)]


def _returns(statement):
    return any(isinstance(node, A.ReturnNode) for node in statement.walk())


def _root(place):
    while True:
        if isinstance(place, A.ArrayAccessNode):
            place = place.array_expr
        elif isinstance(place, A.MemberAccessNode):
            place = place.object_expr
        elif isinstance(place, A.SwizzleNode):
            place = place.vector_expr
        else:
            return place.name if isinstance(place, A.IdentifierNode) else None


def _name(name):
    return A.IdentifierNode(name)


def _uint(value):
    return A.LiteralNode(value, _UINT)


def _statement(expression):
    return A.ExpressionStatementNode(expression)


def _store(place, value):
    return _statement(A.AssignmentNode(place, value))


def _call(name):
    return _statement(A.FunctionCallNode(_name(name), []))


def _element(name, index):
    return A.ArrayAccessNode(_name(name), index)


def _binary(left, operator, right):
    return A.BinaryOpNode(left, operator, right)


def _for_each(index, end, statements):
    """``statements`` for each value of the counter ``index`` below ``end``."""
    return A.ForNode(
        A.VariableNode(index, _UINT, _uint(0)),
        _binary(_name(index), "<", end),
        A.UnaryOpNode("++", _name(index), is_postfix=True),
        A.BlockNode(statements),
    )


def _not(condition):
    if isinstance(condition, A.LiteralNode):
        return A.LiteralNode(not condition.value, _BOOL)
    return A.UnaryOpNode("!", condition)


def _is_true(condition):
    return isinstance(condition, A.LiteralNode) and condition.value is True


def _is_false(condition):
    return isinstance(condition, A.LiteralNode) and condition.value is False


def _folded(node):
    """The condition ``node`` with its comparisons of constants decided."""
    if isinstance(node, A.UnaryOpNode) and node.operator == "!":
        return _not(_folded(node.operand))
    if not isinstance(node, A.BinaryOpNode):
        return node
    if node.operator in _COMPARISONS:
        left, right = literal_int(node.left), literal_int(node.right)
        if left is not None and right is not None:
            return A.LiteralNode(_COMPARISONS[node.operator](left, right), _BOOL)
        # No unsigned number is below zero.
        if left == 0 and node.operator == ">" and _is_unsigned(node.left):
            return A.LiteralNode(False, _BOOL)
        return node
    if node.operator in ("&&", "||"):
        left, right = _folded(node.left), _folded(node.right)
        decides = _is_false if node.operator == "&&" else _is_true
        passes = _is_true if node.operator == "&&" else _is_false
        if decides(left) or passes(right):
            return left
        if decides(right) or passes(left):
            return right
        return A.BinaryOpNode(left, node.operator, right)
    return node


def _is_unsigned(node):
    return getattr(node.literal_type, "name", None) == "uint"


def _joined(conditions):
    joined = None
    for condition in conditions:
        joined = condition if joined is None else _binary(joined, "&&", condition)
    return joined


class _Counts:
    """One call that sets the counts: where it stands, the conditions around it and its arguments."""

    def __init__(self, position, conditions, arguments):
        self.position = position
        self.conditions = conditions
        self.arguments = arguments


class _Entry:
    """The entry point of one mesh stage."""

    def __init__(self, program, target, stage, outputs):
        self.target = target
        self.function = stage.entry_point
        self.outputs = {role: item.name for role, item in outputs.items()}
        self.types = {role: item.param_type for role, item in outputs.items()}
        self.names = set(self.outputs.values())
        self.fresh = FreshNames(program)
        self.is_single = _has_one_invocation(stage)
        self.facts = ProgramFacts(program, target)
        self.index_names = {_INDEX}
        uniform = uniform_parameters(self.facts, self.function)
        self.parameters = set()
        for parameter in self.function.parameters or []:
            self.parameters.add(parameter.name)
            attributes = {str(item.name).lower() for item in parameter.attributes or []}
            if semantic(parameter) in (_INDEX, "SV_GroupIndex"):
                self.index_names.add(parameter.name)
            if attributes & _PAYLOAD or self.is_single:
                uniform.add(parameter.name)
        if self.is_single:
            uniform |= _INVOCATION
        self.uniformity = Uniformity(self.facts, self.function, uniform)
        self.locals = {}
        for node in self.function.body.walk():
            if isinstance(node, A.VariableNode):
                self.locals.setdefault(node.name, []).append(node)
        self.index_names -= self.locals.keys()
        _flag, self.indirect = exit_names(self.function)
        self.counters = set()
        self.index_writes = None
        if "indices" in self.outputs:
            element = self.types["indices"].element_type
            width = getattr(element, "size", 1) or 1
            if width > 1:
                self.index_writes = IndexWrites(
                    self.outputs["indices"], width, self.settled
                )

    def rewrite(self):
        statements = [clone(item) for item in self.function.body.statements]
        partial = False
        if self.index_writes is not None and self.index_writes.are_partial(statements):
            joined = self.index_writes.joined([clone(item) for item in statements])
            partial = self.index_writes.are_partial(joined)
            if not partial:
                statements = joined
                self.function.body.statements = statements
        if not _calls(statements):
            return 0
        if self.is_ordered(statements) and not (
            partial and not any(map(_call_of, statements))
        ):
            if not partial:
                return 0
            are_in_step = False
        else:
            try:
                statements, are_in_step = self.counted_first(statements), False
            except _NotEarlier:
                statements, are_in_step = self.counted_last(statements), True
        if partial:
            statements = self.collected_indices(statements, are_in_step)
        self.function.body.statements = statements
        return 1

    def settled(self, name):
        """The value of the local ``name`` when it never changes, or ``None``."""
        declared = self.locals.get(name, ())
        if len(declared) != 1 or name in self.parameters or name in self.indirect:
            return None
        value = declared[0].initial_value
        if value is None or not is_pure(value, self.facts.pure):
            return None
        written = self.written([self.function.body])
        reads = {n.name for n in value.walk() if isinstance(n, A.IdentifierNode)}
        return None if name in written or reads & written else value

    def written(self, statements):
        """The names of the variables that ``statements`` write."""
        found = set()
        for statement in statements:
            for node in statement.walk():
                place = written_operand(node)
                if place is not None:
                    found.add(_root(place))
                elif isinstance(node, A.FunctionCallNode):
                    found.update(map(_root, self.facts.written_arguments(node)))
        return found - {None}

    # Whether the counts come first ------------------------------------------------------------------------------
    def is_ordered(self, statements):
        try:
            return self.flow(statements, "unset", True) != "unsure"
        except _Misplaced:
            return False

    def flow(self, statements, state, same):
        """``state`` after ``statements``; ``same`` says whether the whole workgroup runs them."""
        for statement in statements:
            if isinstance(statement, A.ReturnNode):
                if state != "set":
                    raise _Misplaced
                return "left"
            if _call_of(statement) is not None:
                if state != "unset" or not same:
                    raise _Misplaced
                state = "set"
            elif isinstance(statement, A.IfNode):
                inside = same and self.uniformity.value(statement.condition)
                branches = [statement.then_branch, *statement.else_if_bodies]
                branches.append(statement.else_branch)
                ends = {self.flow(_statements(b), state, inside) for b in branches}
                ends.discard("left")
                if not ends:
                    return "left"
                state = ends.pop() if len(ends) == 1 else "unsure"
            elif _calls([statement]):
                raise _Misplaced
            elif state != "set" and (
                _returns(statement) or self.written([statement]) & self.names
            ):
                raise _Misplaced
        return state

    # Counts that are computed before the first write ------------------------------------------------------------
    def counted_first(self, statements):
        first = next(
            index
            for index, statement in enumerate(statements)
            if _returns(statement)
            or _calls([statement])
            or self.written([statement]) & self.names
        )
        found = []
        kept, _leaves = self.without_calls(clone_all(statements), (), None, found)
        for counts in found:
            stop = max(counts.position, first) + 1
            changed = self.written(statements[first:stop])
            declared = {
                node.name
                for statement in statements[first:stop]
                for node in statement.walk()
                if isinstance(node, A.VariableNode)
            }
            counts.conditions = [
                _folded(self.early(item, changed, declared))
                for item in counts.conditions
            ]
            counts.arguments = [
                self.early(item, changed, declared) for item in counts.arguments
            ]
            self.take_first_invocation(counts)
        found = [item for item in found if not any(map(_is_false, item.conditions))]
        before = [item for position, item in kept if position < first]
        after = [item for position, item in kept if position >= first]
        return [*before, *self.set_counts(found), *after]

    def without_calls(self, statements, conditions, position, found):
        """``statements`` without the calls, which go to ``found``, and the condition under which they return.

        The result pairs each statement with its position among the statements of the entry point.
        """
        kept, leaves = [], None
        for index, statement in enumerate(statements):
            place = index if position is None else position
            here = conditions if leaves is None else (*conditions, _not(leaves))
            call = _call_of(statement)
            if call is not None:
                found.append(_Counts(place, clone_all(here), clone_all(call.arguments)))
                continue
            left = None
            if isinstance(statement, A.ReturnNode):
                left = A.LiteralNode(True, _BOOL)
            elif isinstance(statement, A.IfNode):
                if not _calls([statement]) and not _returns(statement):
                    kept.append((place, statement))
                    continue
                left = self.without_branch_calls(statement, here, place, found)
                branches = [statement.then_branch, statement.else_branch]
                if not any(map(_statements, [*branches, *statement.else_if_bodies])):
                    continue
            elif _calls([statement]) or _returns(statement):
                raise _NotEarlier
            if left is not None:
                leaves = left if leaves is None else _binary(leaves, "||", left)
            kept.append((place, statement))
        return kept, leaves

    def without_branch_calls(self, node, conditions, place, found):
        """Take the calls out of the branches of ``node``; the condition under which one of them returns."""
        leaves, others = None, ()
        tests = [node.condition, *node.else_if_conditions, None]
        bodies = [node.then_branch, *node.else_if_bodies, node.else_branch]
        for index, (test, body) in enumerate(zip(tests, bodies)):
            taken = others if test is None else (*others, test)
            if test is not None:
                others = (*others, _not(test))
            if body is None:
                continue
            kept, left = self.without_calls(
                _statements(body), (*conditions, *taken), place, found
            )
            block = A.BlockNode([statement for _place, statement in kept])
            if index == 0:
                set_child(node, "then_branch", None, block)
            elif test is not None:
                node.else_if_bodies[index - 1] = block
            else:
                set_child(node, "else_branch", None, block if kept else None)
            if left is not None:
                left = _joined([*taken, left] if not _is_true(left) else taken)
                leaves = left if leaves is None else _binary(leaves, "||", left)
        return clone(leaves) if leaves is not None else None

    def early(self, node, changed, declared):
        """``node`` as an expression that has the same value before the statements that write ``changed``."""
        if isinstance(node, A.IdentifierNode) and node.name in declared:
            value = self.settled(node.name)
            if value is None:
                raise _NotEarlier
            return self.early(value, changed, declared)
        copy = clone(node)
        for parent, field, key, child in list(slots(copy)):
            if not isinstance(child, A.IdentifierNode) or _names_no_value(
                parent, field
            ):
                continue
            if child.name in declared:
                set_child(parent, field, key, self.early(child, changed, declared))
        if not is_pure(copy, self.facts.pure):
            raise _NotEarlier
        for item in copy.walk():
            if not isinstance(item, A.IdentifierNode):
                continue
            if item.name in changed or item.name in self.indirect:
                raise _NotEarlier
            if len(self.locals.get(item.name, ())) > 1:
                raise _NotEarlier
        if not self.is_steady(copy):
            raise _NotEarlier
        return copy

    def is_steady(self, node):
        """Whether ``node`` reads no memory that another invocation may write meanwhile."""
        if self.uniformity.value(node):
            return True
        return not any(
            isinstance(item, (A.ArrayAccessNode, A.PointerAccessNode))
            or isinstance(item, A.FunctionCallNode)
            and "load" in str(getattr(item.function, "name", "")).lower()
            or isinstance(item, A.IdentifierNode)
            and item.name not in self.parameters
            and item.name not in self.locals
            and not self.uniformity.name(item.name)
            and item.name not in _INVOCATION
            for item in node.walk()
            if not isinstance(item, A.LiteralNode)
        )

    def take_first_invocation(self, counts):
        """Use what the first invocation sets in all of them: its index is zero."""
        rest = [c for c in counts.conditions if not self.names_first(c)]
        if len(rest) == len(counts.conditions):
            counts.conditions = [c for c in rest if not _is_true(c)]
            return
        conditions = [_folded(self.at_first(item)) for item in rest]
        counts.conditions = [item for item in conditions if not _is_true(item)]
        counts.arguments = [self.at_first(item) for item in counts.arguments]

    def names_first(self, condition):
        if not isinstance(condition, A.BinaryOpNode) or condition.operator != "==":
            return False
        return any(
            isinstance(side, A.IdentifierNode)
            and side.name in self.index_names
            and literal_int(other) == 0
            for side, other in (
                (condition.left, condition.right),
                (condition.right, condition.left),
            )
        )

    def at_first(self, node):
        if isinstance(node, A.IdentifierNode) and node.name in self.index_names:
            return _uint(0)
        for parent, field, key, child in list(slots(node)):
            if isinstance(child, A.IdentifierNode) and child.name in self.index_names:
                set_child(parent, field, key, _uint(0))
        return node

    def set_counts(self, found):
        """The statements that set the counts of the calls ``found``."""
        plain = len(found) == 1 and not found[0].conditions
        values = [part for c in found for part in (*c.conditions, *c.arguments)]
        same = self.is_single or all(map(self.uniformity.value, values))
        if plain and same:
            return [_counts_call(*found[0].arguments)]
        name = self.counter("primitive_count")
        vertices = self.vertex_count(found)
        stores = [
            _under(item.conditions, _store(_name(name), item.arguments[1]))
            for item in found
        ]
        if same:
            zero = A.VariableNode(name, _UINT, _uint(0))
            return [zero, *stores, _counts_call(vertices, _name(name))]
        shared = self.shared_variable("group_primitive_count", _UINT)
        for store in stores:
            for parent, field, key, node in list(slots(store)):
                if isinstance(node, A.IdentifierNode) and node.name == name:
                    set_child(parent, field, key, _name(shared.name))
        return [
            shared,
            *self.cleared(shared.name),
            *stores,
            _call("workgroupBarrier"),
            A.VariableNode(name, _UINT, _name(shared.name)),
            _counts_call(vertices, _name(name)),
        ]

    def vertex_count(self, found):
        """The number of vertices, which Metal does not count: all that the entry point declares."""
        counts = {literal_int(item.arguments[0]) for item in found}
        if len(counts) == 1 and None not in counts:
            return found[0].arguments[0]
        return clone(self.types["vertices"].size)

    def shared_variable(self, stem, declared):
        """A variable of the workgroup, or of its only invocation."""
        qualifiers = [] if self.is_single else ["groupshared"]
        return A.VariableNode(self.fresh(stem), declared, qualifiers=qualifiers)

    def cleared(self, name):
        """The statements that set the shared number ``name`` to zero."""
        store = _store(_name(name), _uint(0))
        return [self.in_first([store]), _call("workgroupBarrier")]

    def in_first(self, statements):
        index = min(self.index_names - {_INDEX}, default=_INDEX)
        return A.IfNode(_binary(_name(index), "==", _uint(0)), A.BlockNode(statements))

    # Counts that are known at the end ---------------------------------------------------------------------------
    def counted_last(self, statements):
        """``statements`` with the outputs kept in arrays, then the counts and the outputs."""
        calls = _calls(statements)
        vertices = self.vertex_count([_Counts(0, (), c.arguments) for c in calls])
        statements = self.single_exit(statements)
        name = self.counter("primitive_count")
        if self.is_single:
            shared = A.VariableNode(name, _UINT, _uint(0))
            cleared, count = [], []
        else:
            shared = self.shared_variable("group_primitive_count", _UINT)
            cleared = self.cleared(shared.name)
            count = [
                _call("workgroupBarrier"),
                A.VariableNode(name, _UINT, _name(shared.name)),
            ]
        for parent, field, key, node in list(slots(A.BlockNode(statements))):
            if _is_counts(node):
                store = A.AssignmentNode(_name(shared.name), node.arguments[1])
                set_child(parent, field, key, store)
        partial = self.index_writes is not None and self.index_writes.are_partial(
            statements
        )
        declared, copies = [], []
        for role in _ROLES:
            if role in self.outputs and not (role == "indices" and partial):
                more, copy = self.kept_output(role, statements, name)
                declared += more
                copies += copy
        return [
            shared,
            *cleared,
            *declared,
            *statements,
            *count,
            _counts_call(vertices, _name(name)),
            *copies,
        ]

    def kept_output(self, role, statements, count):
        """Write the output array of ``role`` to a local array; its declarations and the copy to the output."""
        name, declared = self.outputs[role], self.types[role]
        kept, marks = self.fresh(f"kept_{role}"), self.fresh(f"has_{role}")
        body, pairs = A.BlockNode(statements), set()
        for parent, field, key, node in list(slots(body)):
            place = _root_element(written_place(node)[0])
            if place is None or place.array_expr.name != name:
                continue
            if isinstance(parent, A.ExpressionStatementNode):
                continue
            first = []
            if not is_pure(place.index_expr):
                element = self.fresh(f"{_ELEMENTS[role]}_index")
                first.append(A.VariableNode(element, _UINT, place.index_expr))
                set_child(place, "index_expr", None, _name(element))
            mark = _store(
                _element(marks, clone(place.index_expr)), A.LiteralNode(True, _BOOL)
            )
            pair = A.BlockNode([*first, node, mark])
            pairs.add(id(pair))
            set_child(parent, field, key, pair)
        for block in body.walk():
            if isinstance(block, A.BlockNode):
                block.statements[:] = [
                    part
                    for item in block.statements
                    for part in (item.statements if id(item) in pairs else [item])
                ]
        for parent, field, key, node in list(slots(body)):
            if isinstance(node, A.IdentifierNode) and node.name == name:
                set_child(parent, field, key, _name(kept))
        index = self.fresh(f"{_ELEMENTS[role]}_index")
        size = declared.size
        end = _uint(literal_int(size)) if literal_int(size) is not None else size
        clear = _store(_element(marks, _name(index)), A.LiteralNode(False, _BOOL))
        copy = _store(_element(name, _name(index)), _element(kept, _name(index)))
        marked = _element(marks, _name(index))
        stop = clone(end) if role == "vertices" else _name(count)
        return [
            A.VariableNode(kept, declared),
            A.VariableNode(marks, A.ArrayType(_BOOL, size)),
            _for_each(index, clone(end), [clear]),
        ], [_for_each(index, stop, [A.IfNode(marked, A.BlockNode([copy]))])]

    # Indices that are written one component at a time ------------------------------------------------------------
    def collected_indices(self, statements, are_in_step):
        """``statements`` with the vertex indices in shared memory, and the first invocation's copy to the output."""
        name, width = self.outputs["indices"], self.index_writes.width
        at = next(i for i, item in enumerate(statements) if _call_of(item) is not None)
        call = _call_of(statements[at])
        before, after = statements[:at], statements[at + 1 :]
        count = call.arguments[1]
        if not isinstance(count, A.IdentifierNode) or count.name not in self.counters:
            count = _name(self.counter("primitive_count"))
            before.append(A.VariableNode(count.name, _UINT, call.arguments[1]))
            call.arguments[1] = clone(count)
        if any(map(_returns, after)):
            after = self.single_exit(after)
        size = literal_int(self.types["indices"].size)
        if size is None:
            raise MeshOutputOrderError(
                self.target,
                "a mesh function writes single vertex indices of a mesh without a constant size",
                reason="index-count",
            )
        values = self.shared_variable(
            "vertex_indices", A.ArrayType(_UINT, _uint(size * width))
        )
        for body in A.BlockNode(before), A.BlockNode(after):
            for parent, field, key, node in list(slots(body)):
                stored = self.stored_components(node, values.name)
                if stored is not None:
                    set_child(parent, field, key, stored)
            if self.index_writes.are_partial(body.statements):
                raise MeshOutputOrderError(
                    self.target,
                    "a mesh function uses the value of a vertex index that it stores",
                    reason="index-value",
                )
        primitive = self.fresh("primitive")
        lanes = [
            _element(
                values.name,
                _binary(_binary(_uint(width), "*", _name(primitive)), "+", _uint(lane)),
            )
            for lane in range(width)
        ]
        vector = A.FunctionCallNode(_name(f"uvec{width}"), lanes)
        copy = _for_each(
            primitive, count, [_store(_element(name, _name(primitive)), vector)]
        )
        if not self.is_single:
            copy = self.in_first([copy])
        if not self.is_single and not are_in_step:
            after = [*after, _call("workgroupBarrier")]
        return [values, *before, statements[at], *after, copy]

    def stored_components(self, statement, values):
        """The statement that stores in ``values`` what ``statement`` writes to the vertex indices, or ``None``."""
        name, width = self.outputs["indices"], self.index_writes.width
        found = component_write(statement, name, width)
        if found is not None:
            return _store(_element(values, found[0]), found[1])
        found = write_of(statement, name)
        if found is None:
            return None
        vector, first = self.fresh("corners"), self.fresh("first_index")
        kind = self.types["indices"].element_type
        return A.BlockNode(
            [
                A.VariableNode(first, _UINT, _binary(_uint(width), "*", found[0])),
                A.VariableNode(vector, kind, found[1]),
                *(
                    _store(
                        _element(values, _binary(_name(first), "+", _uint(lane))),
                        A.MemberAccessNode(_name(vector), "xyz"[lane]),
                    )
                    for lane in range(width)
                ),
            ]
        )

    def counter(self, stem):
        """The name of a new local that holds the number of primitives."""
        name = self.fresh(stem)
        self.counters.add(name)
        return name

    def single_exit(self, statements):
        placed = single_exit_body(self.function, statements, self.fresh)
        if placed is None:
            raise MeshOutputOrderError(
                self.target,
                "a mesh function returns from inside a loop or a switch before all its outputs are stored",
                reason="return-in-loop",
            )
        if placed and isinstance(placed[-1], A.ReturnNode):
            placed.pop()
        return placed


def _root_element(place):
    """The element ``name[index]`` that ``place`` is, or is a part of, or ``None``."""
    while isinstance(place, (A.ArrayAccessNode, A.MemberAccessNode, A.SwizzleNode)):
        if isinstance(place, A.ArrayAccessNode):
            if isinstance(place.array_expr, A.IdentifierNode):
                return place
            place = place.array_expr
        elif isinstance(place, A.MemberAccessNode):
            place = place.object_expr
        else:
            place = place.vector_expr
    return None


def _has_one_invocation(stage):
    """Whether the workgroup of ``stage`` has one invocation, whatever the host chooses."""
    for attribute in stage.entry_point.attributes or []:
        if attribute.name == "max_total_threads_per_threadgroup":
            if literal_int((attribute.arguments or [None])[0]) == 1:
                return True
    sizes = workgroup_sizes(stage, "")
    return sizes is not None and all(literal_int(size) == 1 for size in sizes)


def clone_all(nodes):
    return [clone(node) for node in nodes]


def _under(conditions, statement):
    condition = _joined(clone_all(conditions))
    if condition is None:
        return statement
    return A.IfNode(condition, A.BlockNode([statement]))


def _counts_call(vertices, primitives):
    return _statement(A.MeshOpNode("SetMeshOutputCounts", [vertices, primitives]))


def _names_no_value(parent, field):
    """Whether the child ``field`` of ``parent`` names a function."""
    return isinstance(parent, A.FunctionCallNode) and field in ("function", "name")
