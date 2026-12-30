"""Unions made from the value of their first member, written as a function.

``Words w = { value };`` gives a C union its first member. A structure of 32-bit words, which HLSL, GLSL and the other
targets without unions have in its place, takes no such value: HLSL output set every member of the union one after
another, and a first member that word storage splits was refused (:mod:`.union_word_views`).
:func:`write_union_constructors` calls a function instead, which stores the member as any other statement does:

.. code-block:: glsl

    Words cgl_Words_of(uvec2 value) { Words made; made.whole = value; return made; }

A constant outside of the functions keeps its form, since it can't call one.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, element_type_node, iter_functions
from .lane_reads import parse_helper_function
from .rewrite import child_slots, clone, get_child, set_child
from .union_word_views import _attribute, _int, _Rewriter, _type_name, _Unions

__all__ = ["write_union_constructors"]

# The targets that declare unions themselves.
_KEEP = frozenset({"cgl", "crossgl", "cuda", "hip", "metal", "msl", "opencl"})


class _Constructors(_Rewriter):
    """Replaces the constructors of unions in the functions of a program."""

    def __init__(self, program, unions, target, makers):
        super().__init__(program, unions, target)
        self.makers = makers
        self.returned = None
        self.returns = {
            function.name: function.return_type for function in iter_functions(program)
        }

    def _type_of(self, expr):
        found = super()._type_of(expr)
        if found is None and isinstance(expr, A.FunctionCallNode):
            return self.returns.get(call_name(expr))
        return found

    def _walk(self, node):
        if node is None or isinstance(node, (A.FunctionNode, A.StructNode)):
            return
        scoped = isinstance(node, (A.BlockNode, A.ForNode))
        if scoped:
            self.scope.push()
        for field, key in list(child_slots(node)):
            child = get_child(node, field, key)
            self._walk(child)
            made = self._made(child)
            if made is not None:
                set_child(node, field, key, made)
        if isinstance(node, A.VariableNode):
            if isinstance(node.initial_value, A.ArrayLiteralNode):
                node.initial_value = self._list(node.initial_value, node.var_type)
            self.scope.declare(node.name, node.var_type)
        elif isinstance(node, A.ReturnNode):
            if isinstance(node.value, A.ArrayLiteralNode) and self.returned:
                node.value = self._list(node.value, self.returned)
        elif isinstance(node, A.AssignmentNode):
            if isinstance(node.value, A.ArrayLiteralNode):
                assigned = self._type_of(node.target)
                if assigned is not None:
                    value = self._list(node.value, assigned)
                    set_child(node, "value", None, value)
        if scoped:
            self.scope.pop()

    def run(self, function, stage):
        self.returned = function.return_type
        super().run(function, stage)

    def _list(self, values, expected):
        """``values``, a brace list for the type ``expected``, with the unions in it made by their functions."""
        if not isinstance(values, A.ArrayLiteralNode) or not values.elements:
            return values
        struct = self.unions.struct_named(expected)
        element = element_type_node(expected)
        if struct is None and element is None:
            return values
        if struct is None:
            types = [element] * len(values.elements)
        elif struct.name in self.makers:
            return self._call(struct.name, values.elements, values) or values
        else:
            types = [member.member_type for member in struct.members]
        values.elements = [
            self._list(value, type_node)
            for value, type_node in zip(values.elements, types)
        ]
        return values

    def _made(self, node):
        """The call that makes the union which ``node`` constructs, or ``None``."""
        if isinstance(node, A.FunctionCallNode):
            name = call_name(node)
        elif isinstance(node, A.ConstructorNode):
            name = _type_name(node.constructor_type)
        else:
            return None
        if getattr(node, "named_arguments", None):
            return None
        if name not in self.makers:
            struct = self.unions.structs.get(name)
            if struct is not None:  # A structure that may hold unions.
                for position, member in enumerate(
                    struct.members[: len(node.arguments)]
                ):
                    value = self._list(node.arguments[position], member.member_type)
                    node.arguments[position] = value
            return None
        return self._call(name, node.arguments or [], node)

    def _call(self, name, values, place):
        """The call that makes the union ``name`` from ``values``, or ``None`` where they are none of its member's."""
        if len(values) == 1:
            struct = self.unions.struct_named(self._type_of(values[0]))
            if struct is not None and struct.name == name:
                return None  # A copy.
            if isinstance(values[0], A.ArrayLiteralNode):
                values = values[0].elements
        made = self.makers[name].call(list(values))
        if made is not None:
            made.source_location = getattr(place, "source_location", None)
            self.changed += 1
        return made


class _Maker:
    """The function that makes a union from the value of its first member."""

    def __init__(self, struct, name):
        self.struct, self.name = struct, name
        self.member = struct.members[0]
        self.used = False
        held = self.member.member_type
        self.extent = _int(held.size) if isinstance(held, A.ArrayType) else None
        self.is_array = isinstance(held, A.ArrayType)

    def call(self, values):
        """The call with ``values``, one for each element of an array; ``None`` for a list of another length."""
        if len(values) != (self.extent if self.is_array else 1):
            return None
        self.used = True
        return A.FunctionCallNode(A.IdentifierNode(self.name), values)

    def function(self):
        union, member = self.struct.name, self.member.name
        held = self.member.member_type
        if self.is_array:
            held = held.element_type
            names = [f"value{i}" for i in range(self.extent)]
            places = [f"made.{member}[{i}]" for i in range(self.extent)]
        else:
            names, places = ["value"], [f"made.{member}"]
        parameters = ", ".join(f"uint {name}" for name in names)
        writes = " ".join(f"{p} = {n};" for p, n in zip(places, names))
        function = parse_helper_function(
            f"{union} {self.name}({parameters}) {{ {union} made; {writes} return made; }}"
        )
        for parameter in function.parameters:
            parameter.param_type = clone(held)
        return function


def write_union_constructors(program, target) -> int:
    """Call a function where ``program`` makes a union from a value; returns how many such places there are."""
    if str(target or "").lower() in _KEEP or not isinstance(program, A.ShaderNode):
        return 0
    structs = [
        node
        for node in program.structs or []
        if _attribute(node, "union_layout") is not None and node.members
    ]
    if not structs:
        return 0
    taken = {node.name for node in program.structs or []}
    taken.update(function.name for function in iter_functions(program))
    makers = {}
    for struct in structs:
        name = f"cgl_{struct.name}_of"
        while name in taken:
            name += "_"
        taken.add(name)
        makers[struct.name] = _Maker(struct, name)
    rewriter = _Constructors(
        program, _Unions(program, plans=False), str(target), makers
    )
    rewriter.run_program()
    made = [maker.function() for maker in makers.values() if maker.used]
    program.functions[0:0] = made
    return rewriter.changed
