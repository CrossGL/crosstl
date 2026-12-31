"""Subscripts with side effects of places that a target reads or stores in several steps.

``list[atomicAdd(count, 1u)] = item`` runs ``atomicAdd`` once. HLSL and Slang output hold a GLSL buffer block as bytes and
store a structure member by member, each at an offset that repeats the subscript, so there the atomic ran once for each
member. Other places have to be named twice in every target:

* the place of a step or a compound assignment, which wraps signed arithmetic as ``n = wrap(n + 1)``, and a component that
  is passed to an ``inout`` parameter (CUDA and HIP output name both once);
* the place of an assignment whose value is used, ``x = (list[next()] = 4)``;
* an array that is assigned as a whole, and in Metal one that is passed to a function, element by element;
* an element that Metal's reader loads with ``buffer_load(b, i)``, whose members may lie in words of their own.

:func:`keep_subscripts` evaluates such a subscript into a local, in the order of the source language, as
:mod:`.value_steps` does for the steps of buffer elements::

    uint index_0 = atomicAdd(count, 1u); list[index_0] = item;

A subscript that is itself a step of a block element, ``list[b.count++]``, gets its local from :mod:`.block_increments`.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX
from ..refusals import TargetRefusal
from .block_increments import TARGETS as _BYTE_TARGETS
from .block_increments import block_types
from .expression_effects import LazyExpressionEffects
from .hub_types import call_name, element_type_node
from .rewrite import get_child
from .value_steps import (
    ValueStepSplitter,
    ValueStepTypes,
    changed_place,
    has_effects,
    indices,
    place_path,
)

__all__ = ["RepeatedSubscriptError", "keep_subscripts"]

_PLACES = (A.ArrayAccessNode, A.MemberAccessNode, A.SwizzleNode)
# Targets whose output reads and stores the elements of a block through a pointer.
_POINTER_TARGETS = frozenset({"metal"})
# Targets that step and pass a place as it is, or whose generator evaluates its subscripts once.
_KEEPS_PLACES = frozenset({"cuda", "hip"})


class RepeatedSubscriptError(TargetRefusal):
    """A subscript with side effects that the output would evaluate several times."""

    code = f"{CODE_PREFIX}repeated-subscript"


def keep_subscripts(program, target) -> int:
    """Evaluate the subscripts of ``program`` once that ``target`` would repeat; returns how many statements changed."""
    if not isinstance(program, A.ShaderNode):
        return 0
    target = str(target or "").lower()
    found = _Repeated(program, target)
    found.run_program()
    if not found.holders:
        return 0
    changed = ValueStepSplitter(program, found).run()
    left = _Repeated(program, target)
    left.run_program()
    if left.repeated:
        raise RepeatedSubscriptError(
            f"an element of {left.repeated[0]} is read or stored in parts, and its subscript has side effects that cannot "
            f"run ahead of the statement for {target}",
            target=target,
        )
    return changed


class _Repeated(ValueStepTypes):
    """Finds the places that ``target`` names several times, and their subscripts with side effects."""

    def __init__(self, program, target):
        super().__init__(program)
        in_bytes = target in _BYTE_TARGETS
        self.byte_blocks = block_types(program) if in_bytes else {}
        self.in_parts = in_bytes and target not in _POINTER_TARGETS
        self.copies_arrays = target == "metal"
        self.keeps_places = target in _KEEPS_PLACES
        self.effects = LazyExpressionEffects(program)
        # The names of the blocks whose elements are read or stored in parts.
        self.repeated = []

    def is_buffer(self, name, declared):
        return False

    visit_empty_slots = True

    def visit_slots(self, node, slots):
        self.keep(node, slots)
        if isinstance(node, A.VariableNode):
            return
        super().visit(node, slots)
        if call_name(node) == "buffer_load" and len(node.arguments) == 2:
            index = node.arguments[1]
            if has_effects(index, self.effects):
                self.keep_load(node, index)

    def keep_load(self, load, index):
        """Have the index of ``load`` kept, when it loads a structure."""
        element = element_type_node(self.scope.node_type(load.arguments[0]))
        if getattr(element, "name", None) not in self.scope.structs:
            return
        self.kept_indices.add(id(index))
        self.record(index, index)
        for node in (index, load):
            self.holders[id(node)] = node

    def keep(self, node, slots):
        """Note the subscripts of the places that ``node`` uses."""
        for place, repeats in self.used_places(node, slots):
            root = place_path(place)[0]
            in_block = self.in_parts and self.is_block(root)
            if root is None or not (repeats or in_block and not self.is_word(place)):
                continue
            subscripts = self.evaluated(place)
            kept = [
                access.index_expr
                for access in subscripts
                if has_effects(access.index_expr, self.effects)
                and not self.is_block_step(access.index_expr)
            ]
            if not kept:
                continue
            if in_block:
                self.repeated.append(root)
            self.kept_indices.update(map(id, kept))
            while not isinstance(place, A.ArrayAccessNode):
                self.holders[id(place)] = place
                place = _holder(place)
            self.holders[id(place)] = place
            self.accesses.add(id(place))
            self.record_place(place, subscripts)

    def used_places(self, node, slots):
        """The places that ``node`` reads or stores, each with whether every target names it more than once."""
        changed = changed_place(node)
        if changed is not None:
            array = isinstance(self.scope.node_type(changed), A.ArrayType)
            step = getattr(node, "operator", None) != "="
            yield changed, array or step and not self.keeps_places
        holder = _holder(node) if isinstance(node, _PLACES) else None
        written = ()
        if isinstance(node, A.FunctionCallNode) and not self.keeps_places:
            written = self.written.get((call_name(node), len(node.arguments)), ())
        for field, key in slots:
            child = get_child(node, field, key)
            if isinstance(child, _PLACES):
                if child is not changed and child is not holder:
                    passed = field == "arguments"
                    yield child, passed and (key in written or self.is_copied(child))
            elif not isinstance(node, A.StatementNode):
                inner = changed_place(child)
                if inner is not None:
                    if isinstance(child, A.AssignmentNode) and self.has_effects(inner):
                        # The assignment becomes a statement, and a local has its value.
                        self.changes[id(child)] = self.holders[id(child)] = child
                        self.record(child, inner)
                    yield inner, True

    def is_copied(self, argument):
        """Whether the output passes a copy of the array ``argument`` that it makes element by element."""
        return self.copies_arrays and isinstance(
            self.scope.node_type(argument), A.ArrayType
        )

    def has_effects(self, place):
        return any(has_effects(index, self.effects) for index in indices(place))

    def is_block(self, name):
        declared = self.byte_blocks.get(name)
        return declared is not None and self.scope.lookup(name) is declared

    def is_block_step(self, index):
        """Whether ``index`` is a step of a block element that this target holds as bytes."""
        place = changed_place(index)
        return place is not None and self.is_block(place_path(place)[0])

    def is_word(self, place):
        """Whether ``place`` is a scalar of 32 bits, or a vector of them that is read and stored as one."""
        stored = self.scope.infer(place)
        if stored is None or stored.bits != 32:
            return False
        holders = []
        inner = place
        while isinstance(inner, _PLACES):
            inner = _holder(inner)
            holders.append(self.scope.node_type(inner))
        if any(isinstance(holder, A.MatrixType) for holder in holders):
            return False
        return stored.lanes == 1 or not isinstance(holders[0], A.VectorType)


def _holder(place):
    return next(
        getattr(place, field)
        for field in ("array_expr", "object_expr", "vector_expr")
        if hasattr(place, field)
    )
