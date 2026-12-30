"""Which parts of a mesh output's elements a list of statements writes, and in which order.

``v[i].position = p; v[i].uv.x = 1; v[i].uv.y = 2;`` writes every part of the element ``v[i]`` of an output whose
structure has these two members. :meth:`ElementWrites.regions` finds the statements between the first and the last use
of an element, and says whether a local can stand for the element there: then the local holds the element's whole value
when it is stored behind them.
"""

from __future__ import annotations

from collections import Counter

from .. import ast as A
from .hub_types import call_name, is_pure_callee
from .rewrite import child_slot_list, clone, get_child, is_pure, set_child
from .stage_varyings import literal_int, member_type, type_name

__all__ = ["ElementWrites", "is_element", "slots_under"]

_LANES = {
    name: lane for names in ("xyzw", "rgba", "stpq") for lane, name in enumerate(names)
}
# Two values of a loop's variable may give one of these the same value.
_FOLDING = frozenset({"%", "/", ">>", "&", "|", "^"})
_LOOPS = (A.ForNode, A.ForInNode, A.WhileNode, A.DoWhileNode, A.LoopNode)
_JUMPS = (A.BreakNode, A.ContinueNode)


class _NotLocal(Exception):
    """No local can stand for an element."""


def slots_under(root):
    """``(parent, field, key, node)`` of every node under ``root``, a node before what it holds."""
    for field, key in child_slot_list(root):
        node = get_child(root, field, key)
        if isinstance(node, A.ASTNode):
            yield root, field, key, node
            yield from slots_under(node)


def names_in(node):
    return {each.name for each in node.walk() if isinstance(each, A.IdentifierNode)}


def is_element(node, name):
    """Whether ``node`` is ``name[index]``."""
    return (
        isinstance(node, A.ArrayAccessNode)
        and isinstance(node.array_expr, A.IdentifierNode)
        and node.array_expr.name == name
    )


def _spelled(node):
    """A key that two spellings of one expression share."""
    if isinstance(node, A.IdentifierNode):
        return node.name
    if isinstance(node, A.LiteralNode):
        value = literal_int(node)
        return str(node.value if value is None else value)
    own = getattr(node, "operator", None) or getattr(node, "member", None) or ""
    own = call_name(node) if isinstance(node, A.FunctionCallNode) else own
    children = [get_child(node, *slot) for slot in child_slot_list(node)]
    inner = ",".join(_spelled(each) for each in children if isinstance(each, A.ASTNode))
    return f"{type(node).__name__}{own}({inner})"


def _offset(index):
    """``index`` as the key of an expression and a number that is added to it."""
    number = literal_int(index)
    if number is not None:
        return "", number
    if isinstance(index, A.BinaryOpNode) and index.operator == "+":
        for base, other in ((index.left, index.right), (index.right, index.left)):
            if literal_int(other) is not None:
                key, number = _offset(base)
                return key, number + literal_int(other)
    return _spelled(index), 0


def _place_name(place):
    """The variable that ``place`` is, or is a part of."""
    while isinstance(place, (A.ArrayAccessNode, A.MemberAccessNode, A.SwizzleNode)):
        if isinstance(place, A.ArrayAccessNode):
            place = place.array_expr
        elif isinstance(place, A.MemberAccessNode):
            place = place.object_expr
        else:
            place = place.vector_expr
    return place.name if isinstance(place, A.IdentifierNode) else None


def _step_name(node):
    """The variable that ``node``, a statement or an expression, moves by a number other than zero."""
    node = getattr(node, "expression", node)
    if isinstance(node, A.UnaryOpNode) and str(node.operator) in ("++", "--"):
        return _place_name(node.operand)
    if isinstance(node, A.AssignmentNode) and isinstance(node.target, A.IdentifierNode):
        moved, value = str(node.operator) in ("+=", "-="), node.value
        if (
            str(node.operator) == "="
            and isinstance(value, A.BinaryOpNode)
            and value.operator in ("+", "-")
            and _place_name(value.left) == node.target.name
        ):
            moved, value = True, value.right
        if moved and literal_int(value):
            return node.target.name
    return None


def _terms(index):
    """What ``index`` adds, without the terms that are multiplied."""
    if isinstance(index, A.BinaryOpNode) and index.operator in ("+", "-"):
        return [*_terms(index.left), *_terms(index.right)]
    if isinstance(index, A.BinaryOpNode) and index.operator in ("*", "<<"):
        return []
    return [index]


class Region:
    """``statements[first:last + 1]``, in which a local stands for the element ``index``."""

    def __init__(self, statements, first, last, index, key):
        self.statements, self.first, self.last = statements, first, last
        self.index, self.key = index, key

    def use(self, name, local):
        """Write ``local`` for the element of the output ``name``."""
        for statement in self.statements[self.first : self.last + 1]:
            for parent, field, key, node in list(slots_under(statement)):
                if is_element(node, name) and _spelled(node.index_expr) == self.key:
                    set_child(parent, field, key, A.IdentifierNode(local))


class ElementWrites:
    """The uses of the output ``name`` of ``function``, an array of ``struct``.

    ``invocation`` names the parameters that differ between the invocations of a workgroup; it is ``None`` for a
    workgroup of one. ``written`` maps functions to the parameters that they write, and those that they only write.
    """

    def __init__(self, function, name, struct, structs, invocation, written):
        self.body, self.name, self.structs = function.body, name, structs
        self.parts = self._parts_of(A.NamedType(struct.name))
        self.varying, self.written = invocation, written
        self.changes = Counter(self._changed_names(self.body))
        self.definitions = {
            node.name: node.initial_value
            for node in self.body.walk()
            if isinstance(node, A.VariableNode) and node.initial_value is not None
        }
        try:
            self.writes = [
                (id(element), self._parts(place)[0], element.index_expr)
                for place, element, how in self._uses(self.body)
                if how != "read"
            ]
        except _NotLocal:
            self.writes = None  # The function uses the whole array.

    # Parts of a value ----------------------------------------------------------------------------------------------
    def _parts_of(self, kind):
        """The scalars of a value of ``kind``, as paths of member names and numbers."""
        if isinstance(kind, A.ArrayType):
            count, inner = literal_int(kind.size) or 1, self._parts_of(
                kind.element_type
            )
        elif isinstance(kind, A.MatrixType):
            count, inner = int(kind.cols), [(row,) for row in range(int(kind.rows))]
        elif isinstance(kind, A.VectorType):
            count, inner = int(kind.size), [()]
        else:
            struct = self.structs.get(type_name(kind))
            if struct is None:
                return [()]
            return [
                (member.name, *rest)
                for member in struct.members or []
                for rest in self._parts_of(member_type(member))
            ]
        return [(number, *rest) for number in range(count) for rest in inner]

    def _parts(self, place):
        """The scalars of the element that ``place`` covers, and whether it is these for certain."""
        steps, exact = [], True
        while not self._is_element(place):
            if isinstance(place, A.ArrayAccessNode):
                steps.append(literal_int(place.index_expr))
                place = place.array_expr
            elif isinstance(place, A.MemberAccessNode):
                steps.append(str(place.member))
                place = place.object_expr
            else:
                steps.append(str(place.components))
                place = place.vector_expr
        found = [(part, part) for part in self.parts]
        for step in reversed(steps):
            if step is None:
                exact = False
                found = [(part, rest[1:]) for part, rest in found]
                continue
            lanes = {step}
            if isinstance(step, str) and set(step) <= _LANES.keys():
                lanes |= {_LANES[lane] for lane in step}
            found = [
                (part, rest[1:]) for part, rest in found if rest and rest[0] in lanes
            ]
        return frozenset(part for part, _rest in found), exact

    # Uses ------------------------------------------------------------------------------------------------------------
    def _is_element(self, node):
        return is_element(node, self.name)

    def _element(self, place):
        """The element that ``place`` is a part of, or ``None``."""
        while isinstance(place, (A.ArrayAccessNode, A.MemberAccessNode, A.SwizzleNode)):
            if self._is_element(place):
                return place
            if isinstance(place, A.ArrayAccessNode):
                place = place.array_expr
            elif isinstance(place, A.MemberAccessNode):
                place = place.object_expr
            else:
                place = place.vector_expr
        return None

    def _uses(self, node, how="read"):
        """``(place, element, how)`` of each use under ``node``, in the order of evaluation.

        ``how`` is ``"write"``, ``"read"`` or ``"both"``.
        """
        element = self._element(node)
        if element is not None:
            place = node
            while place is not element:
                if isinstance(place, A.ArrayAccessNode):
                    yield from self._uses(place.index_expr)
                    place = place.array_expr
                else:
                    place = (
                        place.object_expr
                        if isinstance(place, A.MemberAccessNode)
                        else place.vector_expr
                    )
            yield from self._uses(element.index_expr)
            yield node, element, how
            return
        if isinstance(node, A.IdentifierNode) and node.name == self.name:
            raise _NotLocal
        if isinstance(node, A.AssignmentNode):
            yield from self._uses(node.value)
            yield from self._uses(
                node.target, "write" if node.operator == "=" else "both"
            )
            return
        if isinstance(node, A.UnaryOpNode) and str(node.operator) in ("++", "--"):
            yield from self._uses(node.operand, "both")
            return
        if isinstance(node, A.FunctionCallNode):
            changed, given = self.written.get(call_name(node), ((), ()))
            for position, argument in enumerate(node.arguments):
                how = "write" if position in given else "both"
                yield from self._uses(argument, how if position in changed else "read")
            return
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if isinstance(child, A.ASTNode):
                yield from self._uses(child)

    def uses(self):
        """``(place, element, how)`` of each use of the output; ``None`` where the function uses the whole array."""
        return None if self.writes is None else list(self._uses(self.body))

    def writes_wholes(self):
        """Whether each use is a statement that stores a whole element."""
        stores = {
            id(node.target)
            for node in self.body.walk()
            if isinstance(node, A.AssignmentNode) and node.operator == "="
        }
        return self.writes is not None and all(
            place is element and id(place) in stores
            for place, element, _how in self._uses(self.body)
        )

    # Regions ---------------------------------------------------------------------------------------------------------
    def regions(self):
        """The regions that hold all uses, one for each element that a list of statements writes in parts.

        ``None`` says that no locals can hold the parts of all elements.
        """
        found = []
        if self.writes is None:
            return None
        try:
            self._find(self.body.statements, None, [], found)
        except _NotLocal:
            return None
        return found

    def _find(self, statements, wanted, loops, found):
        """Find the regions of ``statements`` for the element ``wanted``, or for each one, inside ``loops``."""
        uses = {}
        for position, statement in enumerate(statements):
            for _place, element, _how in self._uses(statement):
                key = _spelled(element.index_expr)
                if wanted is None or key == wanted:
                    uses.setdefault(key, (element.index_expr, []))[1].append(position)
        for key, (index, positions) in uses.items():
            region = Region(statements, positions[0], positions[-1], index, key)
            try:
                self._check(region, loops)
            except _NotLocal:
                for position in sorted(set(positions)):
                    self._descend(statements, position, key, loops, found)
            else:
                if len(positions) > 1 or not self._stores_whole(
                    statements[positions[0]]
                ):
                    found.append(region)

    def _stores_whole(self, statement):
        node = getattr(statement, "expression", statement)
        return (
            isinstance(node, A.AssignmentNode)
            and node.operator == "="
            and self._is_element(node.target)
        )

    def _descend(self, statements, position, key, loops, found):
        """Look for regions in the blocks inside a statement; every use of ``key`` has to be in one of them."""
        statement = statements[position]
        if isinstance(statement, A.BlockNode):
            self._find(statement.statements, key, loops, found)
            return
        if isinstance(statement, _LOOPS):
            loops = [*loops, statement]
        elif not isinstance(statement, A.IfNode):
            raise _NotLocal
        for field, slot in child_slot_list(statement):
            child = get_child(statement, field, slot)
            if not isinstance(child, A.ASTNode) or not any(
                _spelled(element.index_expr) == key
                for _place, element, _how in self._uses(child)
            ):
                continue
            if field not in ("body", "then_branch", "else_branch"):
                raise _NotLocal
            if not isinstance(child, A.BlockNode):
                child = A.BlockNode([child])
                set_child(statement, field, slot, child)
            self._find(child.statements, key, loops, found)

    def _check(self, region, loops):
        """Raise :class:`_NotLocal` unless a local can stand for the element of ``region``, inside ``loops``."""
        inside = region.statements[region.first : region.last + 1]
        names = names_in(region.index)
        if not is_pure(region.index) or any(
            names.intersection(self._changed_names(statement)) for statement in inside
        ):
            raise _NotLocal
        written = self._flow(inside, frozenset(), region, 0)
        own = {
            id(element)
            for statement in inside
            for _place, element, _how in self._uses(statement)
            if _spelled(element.index_expr) == region.key
        }
        is_fixed = literal_int(region.index) is not None and not loops
        elsewhere, partly = set(), set()
        for element, parts, index in self.writes:
            if element in own:
                partly |= parts
            elif not (
                is_fixed and literal_int(index) not in (None, literal_int(region.index))
            ):
                elsewhere |= parts
        if elsewhere - written:
            raise _NotLocal
        if partly - written and not self._is_new_each_time(region.index, loops):
            raise _NotLocal

    def _changed_names(self, node):
        """The variables that ``node`` declares or may write, once for each place that does."""
        for each in node.walk():
            if isinstance(each, A.VariableNode):
                yield each.name
            elif isinstance(each, A.AssignmentNode):
                yield _place_name(each.target)
            elif isinstance(each, A.UnaryOpNode) and str(each.operator) in ("++", "--"):
                yield _place_name(each.operand)
            elif isinstance(each, A.FunctionCallNode):
                name = call_name(each)
                changed = self.written.get(
                    name, (() if is_pure_callee(name) else None,)
                )[0]
                for position, argument in enumerate(each.arguments):
                    if changed is None or position in changed:
                        yield _place_name(argument)

    def _is_new_each_time(self, index, loops):
        """Whether each iteration of ``loops`` and each invocation names another element with ``index``."""
        index = self._defined(index)
        if any(
            isinstance(node, (A.ArrayAccessNode, A.FunctionCallNode, A.TernaryOpNode))
            and not is_pure_callee(call_name(node) or "")
            or str(getattr(node, "operator", "")) in _FOLDING
            for node in index.walk()
        ):
            return False
        names, moved = names_in(index), set()
        for loop in loops:
            steps = names & self._steps(loop)
            if not steps:
                return False
            moved |= steps
        if self.varying is not None:
            if not names & self.varying:
                return False
            moved |= names & self.varying
        # ``row * 4 + lane`` tells the elements apart, ``row + lane`` does not.
        return sum(bool(names_in(term) & moved) for term in _terms(index)) <= 1

    def _defined(self, index):
        """``index`` with the value of each variable that has one value."""
        if isinstance(index, A.IdentifierNode):
            value = self.definitions.get(index.name)
            if value is None or self.changes[index.name] != 1:
                return index
            if any(self.changes[name] > 1 for name in names_in(value)):
                return index
            return self._defined(value)
        index = clone(index)
        for field, key in child_slot_list(index):
            child = get_child(index, field, key)
            if isinstance(child, A.ASTNode):
                set_child(index, field, key, self._defined(child))
        return index

    def _steps(self, loop):
        """The variables that every iteration of ``loop`` moves on."""
        if isinstance(loop, A.ForInNode):
            return {loop.pattern}
        body = loop.body
        steps = [getattr(loop, "update", None)]
        if not any(isinstance(node, A.ContinueNode) for node in body.walk()):
            steps += getattr(body, "statements", [body])
        changes = Counter(self._changed_names(loop))
        if isinstance(getattr(loop, "init", None), A.VariableNode):
            changes[loop.init.name] -= 1
        names = {_step_name(step) for step in steps if step is not None}
        return {name for name in names if name is not None and changes[name] == 1}

    def _use(self, node, written, region):
        """The parts that are written after ``node``, an expression, given those ``written`` before it."""
        for place, element, how in self._uses(node):
            if _spelled(element.index_expr) != region.key:
                (base, offset), (other, moved) = map(
                    _offset, (element.index_expr, region.index)
                )
                if base != other or offset == moved:
                    raise _NotLocal  # They may be one element.
                continue
            parts, exact = self._parts(place)
            if how != "write" and parts - written:
                raise _NotLocal
            if exact:
                written = written | parts
        return written

    def _flow(self, statements, written, region, depth):
        """The parts that are written for certain behind ``statements``; ``depth`` counts the loops around them."""
        for statement in statements:
            written = self._step(statement, written, region, depth)
        return written

    def _branch(self, node, written, region, depth):
        if node is None:
            return written
        statements = node.statements if isinstance(node, A.BlockNode) else [node]
        return self._flow(statements, written, region, depth)

    def _step(self, node, written, region, depth):
        if isinstance(node, A.BlockNode):
            return self._flow(node.statements, written, region, depth)
        if isinstance(node, A.IfNode):
            written = self._use(node.condition, written, region)
            return self._branch(
                node.then_branch, written, region, depth
            ) & self._branch(node.else_branch, written, region, depth)
        if isinstance(node, _LOOPS):
            for field, key in child_slot_list(node):
                child = get_child(node, field, key)
                if field == "body":
                    after = self._branch(child, written, region, depth + 1)
                    if isinstance(node, A.DoWhileNode) and not any(
                        isinstance(each, _JUMPS) for each in child.walk()
                    ):
                        written = after
                elif isinstance(child, A.ASTNode):
                    self._step(child, written, region, depth)
            return written
        if isinstance(node, A.SwitchNode):
            written = self._use(node.expression, written, region)
            for case in [*node.cases, node.default_case]:
                statements = getattr(case, "statements", case)
                if isinstance(statements, list):
                    self._flow(statements, written, region, depth + 1)
                elif isinstance(statements, A.ASTNode):
                    self._branch(statements, written, region, depth + 1)
            return written
        if isinstance(node, (A.ReturnNode, A.MatchNode)) or (
            isinstance(node, _JUMPS) and not depth
        ):
            raise _NotLocal
        if any(
            isinstance(each, A.TernaryOpNode)
            or isinstance(each, A.BinaryOpNode)
            and each.operator in ("&&", "||")
            for each in node.walk()
        ):
            # Only the plain store around such an expression happens for certain.
            stores = getattr(node, "expression", node)
            if not isinstance(stores, A.AssignmentNode):
                self._use(node, written, region)
                return written
            before = self._use(stores.value, written, region)
            if before != written:
                raise _NotLocal
        return self._use(node, written, region)
