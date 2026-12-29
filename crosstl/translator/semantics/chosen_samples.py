"""Which texture reads a fragment shader makes for both resources of a conditional.

``(near ? a : b).sample(s, uv)`` samples once, at the level that the change of ``uv`` to the neighbouring pixels gives.
Written ``near ? texture(a, uv) : texture(b, uv)``, a pixel whose neighbour chooses the other texture samples in
non-uniform control flow, where that change is undefined (GLSL 4.60 section 8.14, HLSL, SPIR-V 2.16) and which WGSL
refuses (section 15.2). Such a call is made for both, and ``select`` takes the result of one. A condition with one
value in the whole draw, such as a member of a constant buffer, keeps the conditional and with it a single read.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.call_graph import CallGraph
from .exits_before_barriers import _Program as Facts
from .exits_before_barriers import _uniform_memory, _Uniformity
from .hub_types import call_name, is_pure_callee
from .implicit_lod import (
    _FRAGMENT_ONLY_OPERATIONS,
    _fragment_only_closure,
    _StageReach,
)
from .rewrite import is_pure
from .statement_split import subtree

__all__ = ["ChosenSamples"]

_MEMORY = (A.PointerType, A.ReferenceType)
_TEXTURE_READS = _FRAGMENT_ONLY_OPERATIONS | {
    "texelFetch",
    "texelFetchOffset",
    "textureGather",
    "textureGatherOffset",
    "textureGrad",
    "textureGradOffset",
    "textureLod",
    "textureLodOffset",
    "textureQueryLevels",
    "textureSize",
}


class ChosenSamples:
    """Finds the calls that need the derivatives of their coordinates although a conditional chooses the resource."""

    def __init__(self, program, target):
        graph = CallGraph(program)
        reach = _StageReach(program, graph)
        self.facts = Facts(program, target)
        self.entries = set()
        self.in_fragments = set()
        self.sampling = set(_FRAGMENT_ONLY_OPERATIONS)
        for index, needs in enumerate(_fragment_only_closure(graph)):
            function = graph.functions[index]
            if needs:
                self.sampling.add(function.name)
            if "fragment" in reach.stages[index]:
                self.in_fragments.add(id(function))
            if graph.stage_of(index) is not None:
                self.entries.add(id(function))
        self.silent = _TEXTURE_READS | _silent_functions(self.facts.functions)
        self.values = {}

    def needs_both(self, function, name, condition, calls):
        """Whether ``function`` makes both ``calls`` of ``name``, between whose resources ``condition`` chooses."""
        return (
            id(function) in self.in_fragments
            and name in self.sampling
            and not self._uniformity(function).value(condition)
            and all(is_pure(node, self.silent) for node in (condition, *calls))
        )

    def _uniformity(self, function):
        if id(function) not in self.values:
            same = {
                parameter.name
                for parameter in function.parameters or []
                if id(function) in self.entries
                and _uniform_memory(parameter.param_type)
            }
            self.values[id(function)] = _Uniformity(self.facts, function, same)
        return self.values[id(function)]


def _silent_functions(functions):
    """The names in ``functions`` that only return a value: they change no memory and discard no pixel."""
    silent = {
        name
        for name, overloads in functions.items()
        if all(_changes_locals_only(function) for function in overloads)
    }
    while True:
        known = {
            name
            for name in silent
            if all(
                call_name(node) in silent | _TEXTURE_READS
                or is_pure_callee(call_name(node))
                for function in functions[name]
                for node in subtree(function.body)
                if isinstance(node, A.FunctionCallNode)
            )
        }
        if known == silent:
            return frozenset(silent)
        silent = known


def _changes_locals_only(function):
    if function.body is None:
        return False
    own = {
        node.name
        for node in subtree(function.body)
        if isinstance(node, A.VariableNode) and not isinstance(node.var_type, _MEMORY)
    }
    for parameter in function.parameters or []:
        if {"out", "inout"} & set(parameter.qualifiers or []):
            return False
        if not isinstance(parameter.param_type, _MEMORY):
            own.add(parameter.name)
    for node in subtree(function.body):
        if isinstance(node, A.IdentifierNode) and node.name == "discard":
            return False
        place = None
        if isinstance(node, A.AssignmentNode):
            place = node.target
        elif isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--", "&"):
            place = node.operand
        if place is not None and not _names_in(place) <= own:
            return False
    return True


def _names_in(place):
    return {node.name for node in subtree(place) if isinstance(node, A.IdentifierNode)}
