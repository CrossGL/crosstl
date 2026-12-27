"""What each operation adds to the differentials of its operands in the backward mode."""

from __future__ import annotations

import copy
import re

from .slang_backward_steps import Place, Value, Variable
from .slang_derivative_rules import ONE, names_in, partial
from .slang_expression_types import matrix_parts
from .slang_object_nodes import ObjectProblem, reference
from .slang_type_names import array_element, vector_parts
from .SlangAst import (
    ArrayAccessNode,
    AssignmentNode,
    ASTNode,
    BinaryOpNode,
    CastNode,
    ForNode,
    FunctionCallNode,
    MemberAccessNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
    VectorConstructorNode,
)

__all__ = ["Rules"]

_LETTERS = "xyzw"
_SWIZZLE = re.compile(r"[xyzw]{1,4}|[rgba]{1,4}")


def times(first, second):
    return BinaryOpNode(first, "*", second)


def width(kind):
    parts = vector_parts(kind)
    return int(parts[1]) if parts else 1


class Rules:
    """Methods of the writer in :mod:`.slang_backward_derivative`."""

    def differential(self, kind):
        return self.importer.differential(kind)

    def zero(self, kind):
        """The zero of the differential of a ``kind``."""
        return self.importer.zero_differential(self.differential(kind))

    def kind_of(self, value):
        return self.steps.kind(value) if isinstance(value, str) else value.kind

    # ------------------------------------------------------------ differentials

    def adjoint_name(self, item):
        name = self.adjoints.get(id(item))
        if name is None:
            name = self.adjoints[id(item)] = self.fresh(f"d_{item.name}")
            self.steps.declare(name, self.differential(item.kind))
        return name

    def adjoint(self, item):
        """The name of the differential of a value or variable, declared as zero if nothing was added to it yet."""
        if id(item) not in self.adjoints:
            name = self.adjoint_name(item)
            self.outs[id(item.block)].append(
                AssignmentNode(
                    VariableNode(self.differential(item.kind), name),
                    self.zero(item.kind),
                )
            )
        return self.adjoints[id(item)]

    def merged(self, place):
        """``place`` from the variable or computed value it is a part of."""
        while isinstance(place.root, Value) and place.root.op in ("view", "same"):
            source = place.root.args[0]
            if isinstance(source, str):
                return None
            if place.root.op == "same":
                if source.kind != place.root.kind:
                    return place
                place = Place(source, place.steps, place.kind)
            else:
                place = Place(source.root, [*source.steps, *place.steps], place.kind)
        return place

    def adjoint_path(self, place, only_declared=False):
        """The path of the differential of ``place``, or ``None`` when it has none."""
        place = self.merged(place)
        if place is None or not place.root.is_active:
            return None
        if self.differential(place.kind) is None:
            return None
        if only_declared and id(place.root) not in self.adjoints:
            return None
        kind = self.differential(place.root.kind)
        for step in place.steps:
            struct = self.importer.struct_of(kind)
            if isinstance(step, list):
                kind = self.importer.type_of(
                    ArrayAccessNode(VariableNode(kind, "_"), "0")
                )
            elif struct is None:
                break
            else:
                found = [item for item in struct.members if item.name == step]
                if not found:
                    return None
                kind = self.importer.resolved(self.importer.member_type(found[0]))
        return self.walked(reference(self.adjoint(place.root)), place.steps, self.saved)

    def clear(self, place):
        path = self.adjoint_path(place, only_declared=True)
        if path is not None:
            self.out.append(AssignmentNode(path, self.zero(place.kind)))

    def contribute(self, target, node, kind):
        """Add ``node``, the differential of a ``kind``, to the one of ``target``."""
        if isinstance(target, str) or target is None:
            return
        if isinstance(target, (Value, Variable)):
            target = Place(target, [], target.kind)
        place = self.merged(target)
        if place is None or not place.root.is_active:
            return
        if self.differential(place.kind) is None:
            return
        node = self.narrowed(node, kind, place.kind)
        root = place.root
        if not place.steps:
            if id(root) not in self.adjoints and root.block is self.block:
                single = isinstance(root, Value) and self.shares.get(id(root)) == 1
                if single and getattr(node, "name", None) in self.unchanged:
                    self.adjoints[id(root)] = node.name
                    return
                name = self.adjoint_name(root)
                if single:
                    self.unchanged.add(name)
                self.out.append(
                    AssignmentNode(
                        VariableNode(self.differential(root.kind), name), node
                    )
                )
                return
        path = self.adjoint_path(place)
        if path is None:
            return
        last = place.steps[-1] if place.steps else None
        if (
            isinstance(last, str)
            and _SWIZZLE.fullmatch(last)
            and vector_parts(place.kind)
            and self.importer.struct_of(self.importer.type_of(path.object)) is None
        ):
            is_scalar = vector_parts(self.importer.type_of(path.object)) is None
            if is_scalar or len(set(last)) < len(last):
                node = self.hold(node, self.differential(place.kind))
                for index, letter in enumerate(last):
                    own = copy.deepcopy(path.object)
                    if not is_scalar:
                        own = MemberAccessNode(own, letter)
                    self.accumulate(
                        own,
                        MemberAccessNode(copy.deepcopy(node), _LETTERS[index]),
                        vector_parts(place.kind)[0],
                    )
                return
        self.accumulate(path, node, self.differential(place.kind))

    def accumulate(self, path, node, kind):
        """``path += node`` for a differential of type ``kind``."""
        struct = self.importer.struct_of(kind)
        element = array_element(kind)
        if struct is None and element is None:
            self.out.append(AssignmentNode(path, node, "+="))
            return
        node = self.hold(node, kind)
        if struct is not None:
            for item in self.importer.fields(struct):
                self.accumulate(
                    MemberAccessNode(copy.deepcopy(path), item.name),
                    MemberAccessNode(copy.deepcopy(node), item.name),
                    self.importer.resolved(self.importer.member_type(item)),
                )
            return
        name = self.fresh("k")
        self.steps.declare(name, "int")
        index = reference(name)
        saved = self.outs[id(self.block)]
        self.outs[id(self.block)] = body = []
        self.accumulate(
            ArrayAccessNode(copy.deepcopy(path), index),
            ArrayAccessNode(copy.deepcopy(node), copy.deepcopy(index)),
            element,
        )
        self.outs[id(self.block)] = saved
        count = str(self.importer.count(kind))
        loop = ForNode(
            AssignmentNode(VariableNode("int", name), "0"),
            BinaryOpNode(reference(name), "<", count),
            UnaryOpNode("POST_INCREMENT", reference(name)),
            body,
        )
        loop.max_iters = count
        saved.append(loop)

    def hold(self, node, kind, always=False):
        """``node`` as something that can be written more than once."""
        if not always and isinstance(node, (str, VariableNode)):
            return node
        name = self.fresh("e")
        self.steps.declare(name, kind)
        self.out.append(AssignmentNode(VariableNode(kind, name), node))
        return reference(name)

    def narrowed(self, node, kind, wanted):
        """A differential of ``kind`` as one of ``wanted``: a scalar used as a vector gets the sum of the components."""
        if kind == wanted or not isinstance(node, (str, ASTNode)):
            return node
        rows, parts = matrix_parts(kind), vector_parts(kind)
        if vector_parts(wanted) or matrix_parts(wanted):
            return CastNode(wanted, node)
        if rows is None and parts is None:
            return CastNode(wanted, node)
        node = self.hold(node, self.differential(kind))
        if rows is not None:
            items = [
                MemberAccessNode(ArrayAccessNode(copy.deepcopy(node), str(row)), letter)
                for row in range(int(rows[1]))
                for letter in _LETTERS[: int(rows[2])]
            ]
            scalar = rows[0]
        else:
            items = [
                MemberAccessNode(copy.deepcopy(node), letter)
                for letter in _LETTERS[: int(parts[1])]
            ]
            scalar = parts[0]
        made = items[0]
        for item in items[1:]:
            made = BinaryOpNode(made, "+", item)
        return made if scalar == wanted else CastNode(wanted, made)

    # ------------------------------------------------------------ rules

    def active(self, value):
        return self.steps.active(value)

    def rule(self, value, change):
        """Add to the operands of ``value``, whose differential is the variable ``change``."""
        getattr(self, f"_{value.op}")(value, change)

    def _parameter(self, value, change):
        pass

    def _read(self, value, change):
        self.contribute(value.args[0], change, value.kind)

    _view = _same = _read

    def _negate(self, value, change):
        self.contribute(value.args[0], UnaryOpNode("-", change), value.kind)

    def _choose(self, value, change):
        condition, first, second = value.args
        zero = self.zero(value.kind)
        for item, arms in ((first, (change, zero)), (second, (zero, change))):
            if self.active(item):
                self.contribute(
                    item,
                    TernaryOpNode(self.saved(condition), *copy.deepcopy(arms)),
                    value.kind,
                )

    def _binary(self, value, change):
        first, second = value.args
        kind = value.kind
        if value.detail in ("+", "-"):
            self.contribute(first, change, kind)
            if value.detail == "-":
                change = UnaryOpNode("-", change)
            self.contribute(second, copy.deepcopy(change), kind)
            return
        if value.detail == "*":
            if self.active(first):
                self.contribute(first, times(change, self.saved(second)), kind)
            if self.active(second):
                self.contribute(
                    second, times(self.saved(first), copy.deepcopy(change)), kind
                )
            return
        if not self.active(second):
            self.contribute(first, BinaryOpNode(change, "/", self.saved(second)), kind)
            return
        divisor = times(self.saved(second), self.saved(second))
        share = self.hold(BinaryOpNode(change, "/", divisor), self.differential(kind))
        if self.active(first):
            self.contribute(first, times(self.saved(second), share), kind)
        self.contribute(second, times(self.saved(first), UnaryOpNode("-", share)), kind)

    def _build(self, value, change):
        kind = value.kind
        struct = self.importer.struct_of(kind)
        if struct is not None:
            wanted = {
                item.name
                for item in self.importer.struct_of(self.differential(kind)).members
            }
            for field, item in zip(self.importer.fields(struct), value.args):
                if field.name in wanted:
                    self.contribute(
                        item,
                        MemberAccessNode(copy.deepcopy(change), field.name),
                        self.importer.resolved(self.importer.member_type(field)),
                    )
            return
        element = array_element(kind)
        if element is not None:
            for index, item in enumerate(value.args):
                self.contribute(
                    item, ArrayAccessNode(copy.deepcopy(change), str(index)), element
                )
            return
        if matrix_parts(kind):
            self.build_matrix(value, change)
            return
        size, offset = width(kind), 0
        if len(value.args) == 1:
            (item,) = value.args
            own = width(self.kind_of(item))
            if own > size:
                item = Place(item, [_LETTERS[:size]], kind)
            self.contribute(item, change, kind)
            return
        scalar = vector_parts(kind)[0]
        for item in value.args:
            own = width(self.kind_of(item))
            letters = _LETTERS[offset : offset + own]
            offset += own
            self.contribute(
                item,
                MemberAccessNode(copy.deepcopy(change), letters),
                f"{scalar}{own}" if own > 1 else scalar,
            )

    def build_matrix(self, value, change):
        scalar, rows, columns = matrix_parts(value.kind)
        rows, columns = int(rows), int(columns)
        if len(value.args) == 1:
            own = matrix_parts(self.kind_of(value.args[0]))
            if own and (int(own[1]), int(own[2])) != (rows, columns):
                raise ObjectProblem("the derivative of a part of a matrix")
            self.contribute(value.args[0], change, value.kind)
            return
        position = 0
        for item in value.args:
            own = width(self.kind_of(item))
            row = ArrayAccessNode(copy.deepcopy(change), str(position // columns))
            start = position % columns
            if own + start > columns:
                raise ObjectProblem(
                    "the derivative of a matrix made of vectors that cross its rows"
                )
            if own < columns:
                row = MemberAccessNode(row, _LETTERS[start : start + own])
            self.contribute(item, row, f"{scalar}{own}" if own > 1 else scalar)
            position += own

    def _builtin(self, value, change):
        name = value.detail
        special = getattr(self, f"_{name}", None)
        if name in ("dot", "cross", "mul", "transpose", "select"):
            special(value, change)
            return
        kind = value.kind
        for index, item in enumerate(value.args):
            if not self.active(item):
                continue
            # Only the operands the rule reads are kept.
            marks = [reference(f"@{position}") for position in range(len(value.args))]
            factor = partial(name, index, marks, reference("@r"), kind)
            if factor is None:
                continue
            if factor != ONE:
                read = names_in(factor)
                factor = partial(
                    name,
                    index,
                    [
                        self.saved(argument) if f"@{position}" in read else "0.0"
                        for position, argument in enumerate(value.args)
                    ],
                    self.saved(value) if "@r" in read else "0.0",
                    kind,
                )
                self.contribute(item, times(factor, copy.deepcopy(change)), kind)
            else:
                self.contribute(item, copy.deepcopy(change), kind)

    def _select(self, value, change):
        condition, first, second = value.args
        zero = self.zero(value.kind)
        for item, arms in ((first, (change, zero)), (second, (zero, change))):
            if self.active(item):
                made = [self.saved(condition), *copy.deepcopy(arms)]
                self.contribute(item, FunctionCallNode("select", made), value.kind)

    def _dot(self, value, change):
        first, second = value.args
        for item, other in ((first, second), (second, first)):
            if self.active(item):
                kind = max(item.kind, self.kind_of(other), key=width)
                self.contribute(
                    item, times(self.saved(other), copy.deepcopy(change)), kind
                )

    def _cross(self, value, change):
        first, second = value.args
        if self.active(first):
            self.contribute(
                first,
                FunctionCallNode("cross", [self.saved(second), change]),
                value.kind,
            )
        if self.active(second):
            self.contribute(
                second,
                FunctionCallNode("cross", [copy.deepcopy(change), self.saved(first)]),
                value.kind,
            )

    def _transpose(self, value, change):
        (item,) = value.args
        self.contribute(item, FunctionCallNode("transpose", [change]), item.kind)

    def _mul(self, value, change):
        first, second = value.args
        kinds = self.kind_of(first), self.kind_of(second)
        left, right = (matrix_parts(kind) for kind in kinds)
        if left is None and right is None:
            vectors = [vector_parts(kind) for kind in kinds]
            if all(vectors):
                self._dot(value, change)
                return
        if (
            left is None
            and right is None
            or not all(matrix_parts(kind) or vector_parts(kind) for kind in kinds)
        ):
            for item, other in ((first, second), (second, first)):
                if self.active(item):
                    self.contribute(
                        item,
                        times(copy.deepcopy(change), self.saved(other)),
                        value.kind,
                    )
            return
        if self.active(first):
            if right is None:
                made = self.outer(change, self.saved(second), kinds[0], value.kind)
            elif left is None:
                made = FunctionCallNode("mul", [self.saved(second), change])
            else:
                other = FunctionCallNode("transpose", [self.saved(second)])
                made = FunctionCallNode("mul", [change, other])
            self.contribute(first, made, kinds[0])
        if self.active(second):
            change = copy.deepcopy(change)
            if left is None:
                made = self.outer(self.saved(first), change, kinds[1], kinds[0])
            elif right is None:
                made = FunctionCallNode("mul", [change, self.saved(first)])
            else:
                other = FunctionCallNode("transpose", [self.saved(first)])
                made = FunctionCallNode("mul", [other, change])
            self.contribute(second, made, kinds[1])

    def outer(self, first, second, kind, first_kind):
        """The matrix whose row ``i`` is ``first[i] * second``."""
        first = self.hold(first, first_kind)
        return VectorConstructorNode(
            kind,
            [
                times(
                    MemberAccessNode(copy.deepcopy(first), letter),
                    copy.deepcopy(second),
                )
                for letter in _LETTERS[: int(matrix_parts(kind)[1])]
            ],
        )
