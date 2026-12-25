"""Constants the host supplies before a kernel runs, for the targets where no other constant can follow one.

``constant uint tile [[function_constant(3)]];`` in MSL has a value only once the host builds the pipeline (MSL 3.2
section 5.8.1), and ``constant uint twice = tile * 2;`` follows it. Some targets cannot declare the second:

* CUDA and HIP declare ``__constant__ uint tile;``, which the host writes through ``cuModuleGetGlobal`` or
  ``hipModuleGetGlobal``. No program-scope initializer may read it, because its value is not known when the module is
  compiled.
* OpenCL C and Mojo have no program-scope memory the host can name, so the constant is a kernel argument, as a
  ``uniform`` of the program is.
* rust-gpu reads a specialization constant, also one with a default value, only as a parameter of the entry point.

:func:`lower_host_constants` therefore replaces each read of a constant that follows a host constant with its
initializer, converted to the constant's type, and removes the declaration. A constant that is no scalar or vector is
refused when it follows one. On the targets other than rust-gpu, a constant with a default value, as GLSL's
``constant_id`` has, keeps the default.

A ``uniform`` with an initializer, as ``__constant int M = N * 2;`` is in OpenCL C, is a ``__constant__`` variable in
CUDA and HIP, and that needs a static initializer: one of literals, scalar arithmetic and vector constructors, which
reads no other variable. :func:`lower_uniform_initializers` replaces the constants an initializer reads with their
values, those of a brace list included, and computes a constant that is still not static where it is read.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.specialization_constants import (
    SpecializationConstantError,
    declares_specialization_id,
    identifier_names,
)
from .hub_types import call_name, type_from_name, type_from_node
from .rewrite import call, child_slots, clone, get_child, set_child
from .scoped_walk import program_stages

__all__ = ["lower_host_constants", "lower_uniform_initializers"]

_TARGETS = frozenset({"cuda", "hip", "opencl", "mojo"})
# Targets with specialization constants that no program-scope constant can follow.
_ENTRY_TARGETS = frozenset({"rust"})
_VECTORS = {
    "float": "vec",
    "half": "f16vec",
    "double": "dvec",
    "int": "ivec",
    "uint": "uvec",
    "bool": "bvec",
}
# Targets where a uniform with an initializer is a variable of the module.
_STATIC_INITIALIZER_TARGETS = frozenset({"cuda", "hip"})
_CONSTANT_QUALIFIERS = frozenset({"const", "constant"})


def lower_host_constants(program, target) -> int:
    """Rewrite the host constants of ``program`` for ``target``; returns how many it declares."""
    target = str(target or "").lower()
    if target not in _TARGETS | _ENTRY_TARGETS:
        return 0
    if not isinstance(program, A.ShaderNode):
        return 0
    variables = [
        v
        for v in program.global_variables or []
        if isinstance(getattr(v, "name", None), str)
    ]
    if target in _ENTRY_TARGETS:
        supplied = [
            c
            for c in [*variables, *(program.constants or [])]
            if declares_specialization_id(c)
        ]
    else:
        supplied = [
            v
            for v in variables
            if v.initial_value is None and declares_specialization_id(v)
        ]
    if not supplied:
        return 0
    followers = _followers({v.name for v in supplied}, program, variables)
    _Inliner(followers, target).run_program(program)
    program.global_variables = [
        v for v in program.global_variables if getattr(v, "name", None) not in followers
    ]
    program.constants = [c for c in program.constants or [] if c.name not in followers]
    if target in _ENTRY_TARGETS:
        return len(supplied)
    for variable in supplied:
        variable.qualifiers = [
            q for q in variable.qualifiers or [] if q not in _CONSTANT_QUALIFIERS
        ] + ["uniform"]
        variable.attributes = [
            a
            for a in variable.attributes or []
            if not declares_specialization_id(_Attributes([a]))
        ]
    return len(supplied)


def lower_uniform_initializers(program, target) -> int:
    """Give the initialized uniforms of ``program`` static initializers; returns how many are computed at their reads."""
    if str(target or "").lower() not in _STATIC_INITIALIZER_TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return 0
    values, computed = {}, {}
    known = _Inliner(values, target)
    for constant in program.constants or []:
        shape = type_from_node(constant.const_type)
        if shape is None or shape.lanes != 1 or constant.value is None:
            continue
        holder = A.VariableNode(
            constant.name, constant.const_type, clone(constant.value)
        )
        known.run_expression(holder, "initial_value")
        if _is_static(holder.initial_value):
            values[constant.name] = (constant.const_type, holder.initial_value)
    for variable in program.global_variables or []:
        if getattr(variable, "initial_value", None) is None or "uniform" not in (
            getattr(variable, "qualifiers", None) or []
        ):
            continue
        known.run_expression(variable, "initial_value")
        if _constructor(variable.var_type) is None:
            continue
        entry = (variable.var_type, _constructed(variable))
        values[variable.name] = entry
        if not _is_static(entry[1]):
            computed[variable.name] = entry
    if computed:
        _Inliner(computed, target).run_program(program)
        program.global_variables = [
            v
            for v in program.global_variables
            if getattr(v, "name", None) not in computed
        ]
    return len(computed)


def _constructed(variable):
    """The initializer of a scalar or vector as an expression: a brace list becomes a constructor call."""
    value = variable.initial_value
    lanes = type_from_node(variable.var_type).lanes
    if not isinstance(value, A.ArrayLiteralNode) or len(value.elements) > lanes:
        return value
    zeros = [A.LiteralNode(0, A.PrimitiveType("int"))] * (lanes - len(value.elements))
    if lanes == 1 and not zeros:
        return value.elements[0]
    return call(_constructor(variable.var_type), [*value.elements, *zeros])


def _is_static(value):
    """Whether C++ initializes a variable with ``value`` when it compiles the module."""
    if isinstance(value, A.LiteralNode):
        return True
    if isinstance(value, A.UnaryOpNode):
        return _is_static_scalar(value.operand)
    if isinstance(value, A.BinaryOpNode):
        return _is_static_scalar(value.left) and _is_static_scalar(value.right)
    if isinstance(value, A.CastNode):
        return _is_static_scalar(value.expression)
    return (
        isinstance(value, (A.FunctionCallNode, A.ConstructorNode))
        and _constructed_type(value) is not None
        and all(_is_static_scalar(argument) for argument in value.arguments or [])
    )


def _is_static_scalar(value):
    constructed = _constructed_type(value)
    return (constructed is None or constructed.lanes == 1) and _is_static(value)


def _constructed_type(value):
    """The scalar or vector type that ``value`` constructs, or ``None``."""
    if isinstance(value, A.FunctionCallNode):
        return type_from_name(call_name(value))
    if isinstance(value, A.ConstructorNode):
        return type_from_node(value.constructor_type)
    return None


class _Attributes:
    def __init__(self, attributes):
        self.attributes = attributes


def _followers(names, program, variables):
    """``{name: (type, initializer)}`` of the constants whose value follows one of ``names``."""
    declared = [(c.name, c.const_type, c.value) for c in program.constants or []]
    declared += [
        (v.name, v.var_type, v.initial_value)
        for v in variables
        if _CONSTANT_QUALIFIERS & set(v.qualifiers or [])
    ]
    followers = {}
    reached = set(names)
    found = True
    while found:
        found = False
        for name, declared_type, value in declared:
            if name not in reached and identifier_names(value) & reached:
                followers[name] = (declared_type, value)
                reached.add(name)
                found = True
    return followers


def _constructor(type_node):
    """The conversion constructor of a scalar or vector type; None for another type."""
    if isinstance(type_node, A.VectorType):
        prefix = _VECTORS.get(getattr(type_node.element_type, "name", None))
        return None if prefix is None else f"{prefix}{type_node.size}"
    if type_from_node(type_node) is None or getattr(type_node, "generic_args", None):
        return None
    return type_node.name


class _Inliner:
    """Replaces the reads of the followers that no parameter or local of the same name hides."""

    def __init__(self, followers, target):
        self.followers = followers
        self.target = target

    def run_program(self, program):
        functions = list(program.functions or [])
        for stage in program_stages(program):
            functions += [*(stage.local_functions or []), stage.entry_point]
        for function in functions:
            if isinstance(function, A.FunctionNode) and function.body is not None:
                hidden = {p.name for p in function.parameters or []}
                self._statement(function, "body", None, hidden)

    def run_expression(self, owner, field):
        self._statement(owner, field, None, set())

    def _statement(self, owner, field, key, hidden):
        node = get_child(owner, field, key)
        if isinstance(node, A.IdentifierNode):
            if node.name in self.followers and node.name not in hidden:
                set_child(owner, field, key, self.value(node.name))
            return
        if isinstance(node, (A.BlockNode, A.ForNode)):
            hidden = set(hidden)
        for slot in list(child_slots(node)):
            self._statement(node, *slot, hidden)
        if isinstance(node, A.VariableNode):
            hidden.add(node.name)

    def value(self, name):
        """The initializer of the constant ``name``, itself free of followers, as a value of its type."""
        declared_type, initializer = self.followers[name]
        spelling = _constructor(declared_type)
        if spelling is None:
            raise SpecializationConstantError(
                f"constant '{name}' follows a constant the host supplies, and {self.target} can compute only a scalar "
                "or a vector where it is read",
                target=self.target,
                constant_name=name,
                kind="dependent",
            )
        holder = call(spelling, [clone(initializer)])
        for slot in list(child_slots(holder)):
            self._statement(holder, *slot, set())
        return holder
