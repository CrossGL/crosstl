"""Brace lists that initialize structures, vectors and arrays, with every value where its member is.

C++ allows a structure or array to take values from an enclosing initializer list (brace elision, [dcl.init.aggr]).
HLSL extends this to vector lanes. Given ``struct P { float a; float2 b; };``, HLSL accepts ``P p = {1.0, 2.0, 3.0};``.
Metal requires a separate initializer for the vector, for example ``{1.0, float2(2.0, 3.0)}``. The importers preserve
the original list.

The other targets have no such rule. GLSL (4.60 section 4.1.11) and WGSL need one value for each member, a SPIR-V
``OpCompositeConstruct`` takes constituents of the member types, and Rust and Mojo build a structure only with its
constructor. :func:`type_brace_initializers` gives a brace list the shape of the type it initializes:

- a vector's components become a constructor call, ``vec2(2.0, 3.0)``;
- the values of an inner structure or array become a list of their own;
- in Rust, Mojo and OpenCL C output a structure's list becomes a constructor call, ``P(1.0, vec2(2.0, 3.0))``;
- a list that is an argument of one of the program's functions becomes a constructor call;
- members the list does not reach are zero, except in an array, whose tail the generators fill.

HLSL ignores the inner braces altogether. When a list does not fit its type brace by brace but gives exactly one
scalar per component, the scalars are distributed in order (``{{1.0, 2.0}, 3.0}`` for ``P``).

A list is left as it is when a value's type is unknown where it matters, when it initializes a matrix from scalars,
whose order depends on the source language, or when it has too many values: the generators report those. Metal, CUDA,
HIP and Slang output keep a list whose braces already match, since those languages have the rule.
"""

from __future__ import annotations

import operator

from .. import ast as A
from .hub_types import HubType, call_name, iter_functions, type_from_node
from .narrow import _is_union_layout
from .rewrite import call, child_slot_list, get_child, is_pure, set_child
from .scoped_walk import ScopedWalker, program_stages
from .type_aliases import type_constructor_name

__all__ = ["type_brace_initializers"]

_CARRYING = frozenset({"", "cgl", "crossgl"})
# These targets accept braced values directly at calls. A Metal vector
# nested in an aggregate still requires a constructor for its components.
_ELIDING_TARGETS = frozenset({"metal", "opencl"})
_CONSTRUCTOR_TARGETS = frozenset({"rust", "mojo"})
# These importers write ``P{x, y}`` as the call ``P(x, y)`` too, and a call of a constructor the structure declares as
# the call of a function. HLSL and Slang convert the ``x`` of ``P(x)`` to every member (:mod:`.struct_scalar_splats`).
_BRACED_CALL_SOURCES = frozenset({"metal", "cuda", "hip", "opencl"})
_COMPONENTS = "xyzw"
_ZEROS = {"f": 0.0, "i": 0, "u": 0, "b": False}
_ZERO_TYPES = {"f": "float", "i": "int", "u": "uint", "b": "bool"}


class _Unfit(Exception):
    """The list does not have the shape of its type, or a type that matters is unknown."""


def type_brace_initializers(program, source, target) -> int:
    """Give each brace list of ``program`` the shape of its type in place; returns how many changed."""
    source = str(source or "").lower()
    target = str(target or "").lower()
    if target in _CARRYING or not isinstance(program, A.ShaderNode):
        return 0
    walker = _BraceWalker(program, source, target)
    walker.run_declarations()
    walker.run_program()
    return walker.changed


def _plain_structs(program):
    """The members of each structure a brace list can initialize: one definition, without bases or type parameters."""
    found = {}
    declared = list(getattr(program, "structs", None) or [])
    for stage in program_stages(program):
        declared.extend(getattr(stage, "local_structs", None) or [])
    for struct in declared:
        if isinstance(struct, A.StructNode) and isinstance(struct.name, str):
            if not getattr(struct, "is_forward_declaration", False):
                found.setdefault(struct.name, []).append(struct)
    structs = {}
    for name, same in found.items():
        struct = same[0]
        members = list(struct.members or [])
        if (
            len(same) == 1
            and not getattr(struct, "generic_params", None)
            and not getattr(struct, "is_union", False)
            and not _is_union_layout(struct)
            and members
            and all(isinstance(member, A.StructMemberNode) for member in members)
        ):
            structs[name] = [
                member.member_type for member in members if not _is_static(member)
            ]
    return structs


def parameter_types_by_call(program):
    """``(name, count)`` of each function without an overload of as many parameters, and the parameters' types."""
    found = {}
    for function in iter_functions(program):
        types = [
            getattr(p, "param_type", None) or getattr(p, "vtype", None)
            for p in function.parameters or []
        ]
        key = (function.name, len(types))
        if key in found and [str(t) for t in found[key] or ()] != list(map(str, types)):
            types = None
        found[key] = types
    return found


def _is_static(member):
    marks = [*(member.attributes or []), *(getattr(member, "qualifiers", None) or [])]
    return "static" in {str(getattr(mark, "name", mark)).lower() for mark in marks}


class _Values:
    """The values of one brace list, taken in order."""

    def __init__(self, elements):
        self.elements = list(elements)
        self.index = 0

    def __bool__(self):
        return self.index < len(self.elements)

    @property
    def next(self):
        return self.elements[self.index]

    def take(self):
        self.index += 1
        return self.elements[self.index - 1]


class _BraceWalker(ScopedWalker):
    def __init__(self, program, source, target):
        super().__init__(program)
        self.braced_calls = source in _BRACED_CALL_SOURCES
        self.structs = _plain_structs(program)
        self.parameters = parameter_types_by_call(program)
        self.constructs = target in _CONSTRUCTOR_TARGETS
        self.elides = target in _ELIDING_TARGETS
        self.keep_scalar_lists = target == "metal"
        # The OpenCL C generator writes a list with values as a compound literal, ``(P){x, y}``, from a constructor.
        self.constructs_lists = target == "opencl"
        # Slang repeats the one value of ``float2 v = {1.0}``, and so do some generators for CrossGL's own lists.
        self.fills_vectors = target == "slang" or self.braced_calls
        self.changed = 0
        self.elided = False
        self.shaped_vector = False
        self.return_type = None

    # Where a brace list has a type -----------------------------------------------------------------------------
    def run_declarations(self):
        """Program and stage scope, which no function body contains."""
        for constant in getattr(self.program, "constants", None) or []:
            if isinstance(constant, A.ConstantNode):
                self._walk(constant.value)
                self._initialize(constant, "value", constant.const_type)
        variables = list(getattr(self.program, "global_variables", None) or [])
        for stage in program_stages(self.program):
            variables.extend(getattr(stage, "local_variables", None) or [])
        for variable in variables:
            if isinstance(variable, A.VariableNode):
                self._walk(getattr(variable, "initial_value", None))
                self._initialize(variable, "initial_value", variable.var_type)

    def run(self, function, stage):
        self.return_type = getattr(function, "return_type", None)
        super().run(function, stage)

    def _walk(self, node):
        if isinstance(node, A.VariableNode):
            for field, key in child_slot_list(node):
                self._walk(get_child(node, field, key))
            self._write_plain_values(node)
            if not getattr(node, "is_type_alias", False):
                self._initialize(node, "initial_value", node.var_type)
            self.scope.declare(node.name, node.var_type)
            return
        super()._walk(node)

    def _write_plain_values(self, node):
        """``float4{v.xy, 0.0, 1.0}`` below ``node`` as ``vec4(v.xy, 0.0, 1.0)``, and the copy ``P{p}`` as ``p``."""
        if self.elides:
            return
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            declared = self._braced_type(child)
            if declared is None:
                continue
            vector = type_from_node(declared)
            if vector is not None:
                given = [self.scope.infer(argument) for argument in child.arguments]
                name = type_constructor_name(declared)
                if name is None or None in given:
                    continue
                if sum(type_.lanes for type_ in given) == vector.lanes:
                    set_child(node, field, key, call(name, child.arguments))
            elif self._copies(declared, child.arguments):
                set_child(node, field, key, child.arguments[0])

    def _braced_type(self, node):
        """The type ``T`` when ``node`` is a source's ``T{x, y}``, which the C++ importers write as a call as well."""
        if isinstance(node, A.ConstructorNode):
            if (node.arguments or self.constructs) and not node.named_arguments:
                return node.constructor_type
        elif isinstance(node, A.FunctionCallNode) and self.braced_calls:
            if call_name(node) in self.structs and (node.arguments or self.constructs):
                return A.NamedType(call_name(node))
        return None

    def _copies(self, declared, arguments):
        """Whether ``T{x}`` is a copy of the structure ``x``."""
        if len(arguments) != 1 or self._members(declared) is None:
            return False
        try:
            return self._is_whole(declared, arguments[0])
        except _Unfit:
            return False

    def visit(self, node):
        self._write_plain_values(node)
        if isinstance(node, A.AssignmentNode) and node.operator == "=":
            self._initialize(node, "value", self._declared_type(node.target))
        elif isinstance(node, A.ReturnNode):
            self._initialize(node, "value", self.return_type)
        elif self._braced_type(node) is not None:
            self._constructor(node, self._braced_type(node))
        elif isinstance(node, A.FunctionCallNode) and not self.elides:
            self._arguments(node)

    def _arguments(self, node):
        """``f({x, y})``: the list becomes the constructor call of the parameter's type."""
        parameters = self.parameters.get((call_name(node), len(node.arguments or [])))
        for index, declared in enumerate(parameters or ()):
            value = node.arguments[index]
            if not isinstance(value, A.ArrayLiteralNode) or not value.elements:
                continue
            try:
                shaped = self._from_list(declared, value)
            except _Unfit:
                continue
            if isinstance(shaped, A.ArrayLiteralNode):
                if self._members(declared) is None:
                    continue
                shaped = call(declared.name, shaped.elements)
            # ``arguments`` and its ``args`` alias share one list.
            node.arguments[index] = shaped
            self.changed += 1

    def _constructor(self, node, declared):
        """``P{1.0, 2.0, 3.0}``."""
        arguments = node.arguments
        vector = type_from_node(declared)
        if vector is None and self._members(declared) is None:
            return
        self.elided = False
        values = _Values(arguments)
        try:
            if vector is not None:
                given = self._components(vector, values)
                if values:
                    return
            elif self._copies(declared, arguments):
                return
            else:
                shaped = self._from_list(declared, A.ArrayLiteralNode(arguments))
                given = shaped.arguments if self.constructs else shaped.elements
        except _Unfit:
            return
        if self.elides and not self.elided:
            return
        if len(given) == len(arguments) and all(map(operator.is_, given, arguments)):
            return
        # ``arguments`` and its ``args`` alias share one list.
        arguments[:] = given
        self.changed += 1

    def _initialize(self, node, field, declared):
        value = getattr(node, field, None)
        shaped = self._shaped(value, declared)
        if shaped is value:
            return
        # An assignment names its value twice.
        for name, attribute in vars(node).items():
            if attribute is value:
                setattr(node, name, shaped)

    def _shaped(self, value, declared):
        if not isinstance(value, A.ArrayLiteralNode):
            return value
        self.elided = False
        try:
            if not value.elements:
                # These have no ``{}`` for a structure or vector. The generators write an array's zeros.
                if not self.constructs or isinstance(declared, A.ArrayType):
                    return value
                return self._zero(declared)
            self.shaped_vector = False
            shaped = self._constructed_list(declared, value)
            # Leave elided array and structure braces intact on Metal
            # unless a vector in the list needs to collect its lanes.
            if self.keep_scalar_lists and not self.shaped_vector:
                return value
        except _Unfit:
            try:
                shaped = self._distributed(declared, value)
            except _Unfit:
                return value
        if not (self.constructs or self.constructs_lists or self.elided):
            return value
        self.changed += 1
        return shaped

    def _constructed_list(self, declared, value):
        constructs = self.constructs
        self.constructs = constructs or self.constructs_lists
        try:
            return self._from_list(declared, value)
        finally:
            self.constructs = constructs

    # Types ----------------------------------------------------------------------------------------------------
    def _members(self, declared):
        if isinstance(declared, (A.NamedType, A.PrimitiveType)):
            if not getattr(declared, "generic_args", None):
                return self.structs.get(declared.name)
        return None

    def _is_aggregate(self, declared):
        return isinstance(declared, A.ArrayType) or self._members(declared) is not None

    def _declared_type(self, expression):
        """The type node of an expression, or ``None``: a declared name, a member, an element, or a structure's call."""
        if isinstance(expression, A.FunctionCallNode):
            name = call_name(expression)
            if name in self.structs:
                return A.NamedType(name)
            return self.scope.functions.get(name)
        if isinstance(expression, A.TernaryOpNode):
            return self._declared_type(expression.true_expr)
        declared = self.scope.node_type(expression)
        while isinstance(declared, A.ReferenceType):
            # ``F t[2] = {f, f}`` copies the structures that the references name.
            declared = declared.referenced_type
        return declared

    # Brace by brace -------------------------------------------------------------------------------------------
    def _from_list(self, declared, value):
        """The initializer of ``declared`` that the brace list ``value`` writes."""
        values = _Values(value.elements)
        vector = type_from_node(declared)
        if len(value.elements) == 1 and self._members(declared) is not None:
            if self._is_whole(declared, values.next):
                self.elided = True
                return values.take()
        if vector is not None and vector.lanes == 1:
            if len(value.elements) != 1:
                raise _Unfit
            return self._take(declared, values)
        shaped = self._aggregate(declared, vector, values)
        if values:
            raise _Unfit
        return shaped

    def _take(self, declared, values):
        """The initializer of ``declared`` from the next of ``values``, or from as many as it has members."""
        value = values.next
        if isinstance(value, A.ArrayLiteralNode):
            values.take()
            return (
                self._from_list(declared, value)
                if value.elements
                else self._zero(declared)
            )
        if _is_pointer(declared):
            return values.take()
        given = self.scope.infer(value)
        vector = type_from_node(declared)
        if vector is not None:
            if given is None:
                if vector.lanes > 1 or self._is_aggregate(self._declared_type(value)):
                    raise _Unfit
                return values.take()
            if given.lanes == vector.lanes:
                return values.take()
            if given.lanes > vector.lanes:
                raise _Unfit
        elif given is None:
            if self._is_whole(declared, value):
                return values.take()
            if not self._is_aggregate(declared):
                raise _Unfit
        elif isinstance(declared, A.MatrixType):
            raise _Unfit
        self.elided = True
        return self._aggregate(declared, vector, values)

    def _is_whole(self, declared, value):
        """Whether ``value`` initializes all of ``declared``, a structure, array or matrix, and not its first member."""
        if isinstance(value, A.ArrayLiteralNode) or self.scope.infer(value) is not None:
            return False
        own = self._declared_type(value)
        if own is None:
            if isinstance(declared, A.MatrixType):
                return True
            raise _Unfit
        if isinstance(declared, A.ArrayType) != isinstance(own, A.ArrayType):
            return False
        return isinstance(declared, A.ArrayType) or type_constructor_name(
            own
        ) == type_constructor_name(declared)

    def _aggregate(self, declared, vector, values):
        if vector is not None:
            return self._vector(declared, vector, values)
        members = self._members(declared)
        if members is not None:
            shaped = [
                self._take(member, values) if values else self._zero(member)
                for member in members
            ]
            if self.constructs:
                return call(declared.name, shaped)
            return A.ArrayLiteralNode(shaped)
        if isinstance(declared, A.ArrayType):
            size = _extent(declared)
            shaped = []
            while values and (size is None or len(shaped) < size):
                shaped.append(self._take(declared.element_type, values))
            return A.ArrayLiteralNode(shaped)
        raise _Unfit

    def _vector(self, declared, vector, values):
        self.shaped_vector = True
        name = type_constructor_name(declared)
        if name is None:
            raise _Unfit
        components = self._components(vector, values)
        return components[0] if len(components) == 1 else call(name, components)

    def _components(self, vector, values):
        """The next of ``values`` that make up one ``vector``, with a zero for each component they do not reach."""
        components, lanes = [], 0
        while lanes < vector.lanes:
            if not values:
                self.elided = self.elided or self.fills_vectors
                components.append(_zero_literal(vector))
                lanes += 1
                continue
            value = values.take()
            while isinstance(value, A.ArrayLiteralNode) and len(value.elements) == 1:
                value = value.elements[0]
            given = self.scope.infer(value)
            if given is None or lanes + given.lanes > vector.lanes:
                raise _Unfit
            components.append(value)
            lanes += given.lanes
            self.elided = self.elided or given.lanes > 1
        return components

    def _zero(self, declared):
        vector = type_from_node(declared)
        if vector is not None:
            if vector.lanes == 1:
                return _zero_literal(vector)
            name = type_constructor_name(declared)
            if name is None:
                raise _Unfit
            return call(name, [_zero_literal(vector)])
        members = self._members(declared)
        if members is not None:
            shaped = [self._zero(member) for member in members]
            if self.constructs:
                return call(declared.name, shaped)
            return A.ArrayLiteralNode(shaped)
        if isinstance(declared, A.ArrayType) and _extent(declared):
            return A.ArrayLiteralNode([self._zero(declared.element_type)])
        raise _Unfit

    # Scalar by scalar -----------------------------------------------------------------------------------------
    def _distributed(self, declared, value):
        """HLSL's reading: the list's scalars, whatever its braces, one for each component of ``declared``."""
        scalars = _Values(self._scalars(value, _holds_pointers(declared)))
        shaped = self._fill(declared, scalars)
        if scalars:
            raise _Unfit
        self.elided = True
        return shaped

    def _scalars(self, value, pointers=False):
        if isinstance(value, A.ArrayLiteralNode):
            return [
                scalar
                for element in value.elements
                for scalar in self._scalars(element, pointers)
            ]
        if pointers:
            return [value]
        given = self.scope.infer(value)
        if given is None:
            raise _Unfit
        if given.lanes == 1:
            return [value]
        if (
            isinstance(value, A.FunctionCallNode)
            and len(value.arguments or []) == given.lanes
        ):
            types = [self.scope.infer(argument) for argument in value.arguments]
            if all(type_ == given.scalar for type_ in types):
                return list(value.arguments)
        if not is_pure(value):
            raise _Unfit
        return [A.MemberAccessNode(value, lane) for lane in _COMPONENTS[: given.lanes]]

    def _fill(self, declared, scalars):
        if _is_pointer(declared) and scalars:
            return scalars.take()
        vector = type_from_node(declared)
        if vector is None and isinstance(declared, A.ArrayType):
            size = _extent(declared)
            if size is None:
                raise _Unfit
            return A.ArrayLiteralNode(
                [self._fill(declared.element_type, scalars) for _ in range(size)]
            )
        if vector is None and self._members(declared) is not None:
            shaped = [self._fill(member, scalars) for member in self._members(declared)]
            if self.constructs:
                return call(declared.name, shaped)
            return A.ArrayLiteralNode(shaped)
        if vector is None or len(scalars.elements) - scalars.index < vector.lanes:
            raise _Unfit
        if vector.lanes == 1:
            return scalars.take()
        return self._vector(declared, vector, scalars)


def _is_pointer(declared):
    """Whether ``declared`` is a pointer, ``device float*`` or ``ptr<f32>``, which one value initializes."""
    if isinstance(declared, A.PointerType):
        return True
    return isinstance(declared, A.NamedType) and declared.name == "ptr"


def _holds_pointers(declared):
    """Whether ``declared`` is an array of pointers, of any number of dimensions."""
    is_array = isinstance(declared, A.ArrayType)
    while isinstance(declared, A.ArrayType):
        declared = declared.element_type
    return is_array and _is_pointer(declared)


def _extent(declared):
    size = declared.size
    if isinstance(size, A.LiteralNode):
        size = size.value
    if isinstance(size, str) and size.isdigit():
        size = int(size)
    return size if isinstance(size, int) and not isinstance(size, bool) else None


def _zero_literal(value: HubType):
    return A.LiteralNode(_ZEROS[value.kind], A.PrimitiveType(_ZERO_TYPES[value.kind]))
