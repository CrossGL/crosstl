"""Copies of Metal functions for pointers to three-component vectors that a cast makes from other memory.

``load(device packed_float3* p, uint i)`` is called with a buffer of packed vectors in one place and with
``(device packed_float3*)(floats + 4)`` in another. :mod:`.array_pointers` reads the second pointer as one to scalars,
three of them to a vector, which is another parameter type in every language that CrossTL writes. Such a call gets a
copy of the function that takes the scalars, and the calls with a buffer of vectors keep the function of the source.

``(device float*)vertices`` goes the other way: it reads a buffer of vectors as its scalars. Few languages can cast a
buffer, but all can declare this one as the scalars it consists of. :func:`scalar_pointers` finds the parameters and
local pointers for which that has to be done.
"""

from __future__ import annotations

import copy

from .MetalAst import (
    AssignmentNode,
    CastNode,
    FunctionCallNode,
    FunctionNode,
    VariableNode,
)
from .vector_pointers import pointer_root, pointer_values, pointer_vector

__all__ = ["VectorViewFunctions", "scalar_pointers"]


def _vector_parameters(function):
    """The vectors that the pointer parameters of ``function`` point to, by position."""
    if getattr(function, "generics", None) or not getattr(function, "body", None):
        return {}
    return {
        position: vector
        for position, param in enumerate(function.params or [])
        if not getattr(param, "array_sizes", None)
        for vector in [pointer_vector(param.vtype, param.qualifiers)]
        if vector is not None
    }


def _pointed_name(node, vectors):
    """The pointer of ``vectors`` whose memory ``node`` points into, as the same vectors, or ``None``."""
    while isinstance(node, CastNode):
        vector = pointer_vector(node.target_type, node.qualifiers)
        name = _pointed_name(node.expression, vectors)
        return name if vector is not None and vectors.get(name) == vector else None
    name = pointer_root(node)
    return name if name in vectors else None


class _VectorPointers:
    """The pointers to vectors that one function declares, and what it does with them."""

    def __init__(self, function, nodes):
        self.vectors = {}
        self.links = []
        self.calls = []
        self.scalars = set()
        for node in nodes:
            if isinstance(node, VariableNode) and node.vtype not in (None, ""):
                vector = pointer_vector(node.vtype, node.qualifiers)
                if vector is not None and not getattr(node, "array_sizes", None):
                    self.vectors[node.name] = vector
        if not self.vectors:
            return
        for node in nodes:
            if isinstance(node, CastNode):
                self.cast(node)
            elif isinstance(node, FunctionCallNode):
                name = str(getattr(node.name, "name", node.name))
                for position, argument in enumerate(node.args or []):
                    for value in pointer_values(argument):
                        root = _pointed_name(value, self.vectors)
                        if root is not None:
                            self.calls.append((name, position, root))
            elif isinstance(node, AssignmentNode) and node.operator == "=":
                name = getattr(node.left, "name", None)
                if isinstance(node.left, VariableNode) and name in self.vectors:
                    for value in pointer_values(node.right):
                        root = _pointed_name(value, self.vectors)
                        if root is not None:
                            self.links.append((name, root))

    def cast(self, node):
        if not str(node.target_type or "").rstrip().endswith("*"):
            return
        for value in pointer_values(node.expression):
            root = _pointed_name(value, self.vectors)
            if root is not None and self.vectors[root] != pointer_vector(
                node.target_type, node.qualifiers
            ):
                self.scalars.add(root)

    def spread(self):
        """Add the pointers that one of the scalars is set to, or that are set to one."""
        while True:
            found = {
                name
                for link in self.links
                if self.scalars.intersection(link)
                for name in link
            } - self.scalars
            if not found:
                return
            self.scalars |= found


def scalar_pointers(functions, nodes_of):
    """The names of the pointers to vectors that have to point to scalars, by the id of each of ``functions``.

    These are the pointers that a cast reads as another type, those set to or from one of them, and the arguments for
    a parameter that is one. ``nodes_of`` lists the nodes of a function.
    """
    pointers = {
        id(function): _VectorPointers(function, list(nodes_of(function)))
        for function in functions
    }
    named = {}
    for function in functions:
        named.setdefault(function.name, []).append(function)
    changed = any(found.scalars for found in pointers.values())
    while changed:
        changed = False
        for found in pointers.values():
            found.spread()
        for found in pointers.values():
            for name, position, root in found.calls:
                called = named.get(name, ())
                if root in found.scalars or len(called) != 1:
                    continue
                parameters = called[0].params or []
                if (
                    position in _vector_parameters(called[0])
                    and parameters[position].name in pointers[id(called[0])].scalars
                ):
                    found.scalars.add(root)
                    changed = True
    return {
        key: frozenset(found.scalars)
        for key, found in pointers.items()
        if found.scalars
    }


class VectorViewFunctions:
    """The functions of one parsed unit that take pointers to vectors, and the copies its calls ask for."""

    def __init__(self, ast, scalars=None):
        self.functions = getattr(ast, "functions", None) or []
        by_name = {}
        for function in self.functions:
            if isinstance(function, FunctionNode):
                by_name.setdefault(function.name, []).append(function)
        self.names = set(by_name)
        self.parameters = {}
        self.originals = {}
        for name, found in by_name.items():
            parameters = _vector_parameters(found[0]) if len(found) == 1 else None
            if parameters:
                self.parameters[name] = parameters
                self.originals[name] = found[0]
        self.scalars = scalars or {}
        self.copies = {}
        self.waiting = []

    def scalar_parameters(self, name):
        """The parameters of ``name`` that the function itself needs as scalars, by position."""
        original = self.originals.get(name)
        if original is None:
            return {}
        function = original[0]
        names = self.scalars.get(id(function), ())
        return {
            position: (vector, list(function.params[position].qualifiers or []))
            for position, vector in self.parameters[name].items()
            if function.params[position].name in names
        }

    def keep_sources(self):
        """Keep the functions as the source has them, before any of them is rewritten."""
        self.originals = {
            name: (function, copy.deepcopy(function))
            for name, function in self.originals.items()
        }

    def copy_name(self, name, views):
        """The copy of ``name`` whose parameters take scalars in place of ``views``, vectors by position, or ``None``."""
        parameters = self.parameters.get(name)
        if parameters is None or any(
            parameters.get(position) != vector for position, vector in views.items()
        ):
            return None
        key = (name, frozenset(views))
        if key not in self.copies:
            original, source = self.originals[name]
            function = copy.deepcopy(source)
            base = f"{name}_scalars"
            function.name = base
            count = 1
            while function.name in self.names:
                count += 1
                function.name = f"{base}{count}"
            self.names.add(function.name)
            self.copies[key] = function.name
            # The parameters stay the source's here, so that a copy that calls itself finds them.
            self.parameters[function.name] = parameters
            self.functions.insert(self.functions.index(original) + 1, function)
            names = {function.params[position].name for position in views}
            self.waiting.append(
                (function, names.union(self.scalars.get(id(original), ())))
            )
        return self.copies[key]
