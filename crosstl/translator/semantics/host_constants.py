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
values, writes arithmetic on constructed vectors lane by lane, and computes a constant that is still not static where
it is read.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.specialization_constants import (
    SpecializationConstantError,
    declares_specialization_id,
    identifier_names,
)
from .hub_types import call_name, type_from_name, type_from_node
from .resource_shadows import rename_shadows
from .rewrite import call, child_slots, clone, get_child, set_child
from .scoped_walk import program_stages
from .static_locals import _declared_names, _fresh_name

__all__ = ["lower_host_constants", "lower_uniform_initializers"]

_TARGETS = frozenset({"cuda", "hip", "opencl", "mojo"})
# Targets with specialization constants that no program-scope constant can follow.
_ENTRY_TARGETS = frozenset({"rust"})
_VECTORS = {
    "float": "vec",
    "f32": "vec",
    "half": "f16vec",
    "f16": "f16vec",
    "double": "dvec",
    "f64": "dvec",
    "int": "ivec",
    "i32": "ivec",
    "uint": "uvec",
    "u32": "uvec",
    "bool": "bvec",
    "int8": "i8vec",
    "uint8": "u8vec",
    "int16": "i16vec",
    "uint16": "u16vec",
    "int64": "i64vec",
    "uint64": "u64vec",
}
_LANE_OPERATORS = frozenset({"+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>"})
_SCALARS = {
    "f16": "half",
    "f32": "float",
    "f64": "double",
    "i32": "int",
    "u32": "uint",
}
_ZEROS = {"f": 0.0, "i": 0, "u": 0, "b": False}
_ZERO_TYPES = {"f": "float", "i": "int", "u": "uint", "b": "bool"}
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
        if (
            isinstance(constant, A.ConstantNode)
            and getattr(constant, "value", None) is not None
            and _constructor(constant.const_type) is not None
        ):
            values[constant.name] = (constant.const_type, constant.value)
    for variable in program.global_variables or []:
        if getattr(variable, "initial_value", None) is None:
            continue
        qualifiers = set(getattr(variable, "qualifiers", None) or [])
        if qualifiers & _CONSTANT_QUALIFIERS and "uniform" not in qualifiers:
            if _constructor(variable.var_type) is not None:
                values[variable.name] = (variable.var_type, variable.initial_value)
            continue
        if "uniform" not in qualifiers:
            continue
        known.run_expression(variable, "initial_value")
        _write_lanes(variable, "initial_value")
        if _constructor(variable.var_type) is None:
            continue
        entry = (variable.var_type, variable.initial_value)
        values[variable.name] = entry
        if not _is_static_for_type(variable.initial_value, variable.var_type):
            computed[variable.name] = entry
    if computed:
        _Inliner(computed, target).run_program(program)
        program.global_variables = [
            v
            for v in program.global_variables
            if getattr(v, "name", None) not in computed
        ]
    return len(computed)


def _write_lanes(owner, field, key=None):
    """Write the vector arithmetic of an initializer as constructors: ``vec2(a, b) * s`` is ``vec2(a * s, b * s)``."""
    node = get_child(owner, field, key)
    for slot in list(child_slots(node)):
        _write_lanes(node, *slot)
    if isinstance(node, A.UnaryOpNode) and node.operator in {"+", "-", "~"}:
        operands = [node.operand]
    elif isinstance(node, A.BinaryOpNode) and node.operator in _LANE_OPERATORS:
        operands = [node.left, node.right]
    else:
        return
    constructed = [_constructed_type(operand) for operand in operands]
    vectors = [t for t in constructed if t is not None and t.lanes > 1]
    if not vectors or not all(_is_static(operand) for operand in operands):
        return
    if vectors[0].bits != 32 or any(t != vectors[0] for t in vectors):
        return
    lanes = []
    for lane in range(vectors[0].lanes):
        values = []
        for operand, hub_type in zip(operands, constructed):
            if hub_type is None or hub_type.lanes == 1:
                values.append(clone(operand))
            elif len(operand.arguments) in (1, hub_type.lanes):
                argument = clone(operand.arguments[lane % len(operand.arguments)])
                if type_from_node(getattr(argument, "literal_type", None)) != (
                    hub_type.scalar
                ):
                    argument = call(_ZERO_TYPES[hub_type.kind], [argument])
                values.append(argument)
            else:
                return
        lanes.append(
            A.UnaryOpNode(node.operator, values[0])
            if len(values) == 1
            else A.BinaryOpNode(values[0], node.operator, values[1])
        )
    vector = next(o for o, t in zip(operands, constructed) if t is vectors[0])
    result = clone(vector)
    result.arguments = result.args = lanes
    set_child(owner, field, key, result)


def _is_static_for_type(value, declared_type):
    """Whether C++ statically initializes ``declared_type`` with ``value`` in both CUDA and HIP."""
    if isinstance(value, A.ArrayLiteralNode):
        declared = type_from_node(declared_type)
        if declared is None:
            return False
        if declared.lanes == 1:
            return len(value.elements) == 1 and _is_static_scalar(value.elements[0])
        return len(value.elements) == declared.lanes and all(
            _is_static_scalar(element) for element in value.elements
        )
    return _is_static(value)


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
    alias = _SCALARS.get(type_node.name, None)
    return type_node.name if alias is None else alias


def _zero_literal(hub_type):
    return A.LiteralNode(
        _ZEROS[hub_type.kind], A.PrimitiveType(_ZERO_TYPES[hub_type.kind])
    )


def _constructor_arguments(declared_type, initializer):
    """Arguments to pass to ``_constructor(declared_type)`` so brace initializers unpack cleanly."""
    if not isinstance(initializer, A.ArrayLiteralNode):
        return [clone(initializer)]
    declared = type_from_node(declared_type)
    elements = [clone(element) for element in initializer.elements]
    if declared is None:
        return [clone(initializer)]
    if declared.lanes == 1:
        if not elements:
            return [_zero_literal(declared)]
        if len(elements) == 1:
            return elements
        return [clone(initializer)]
    if not elements:
        return [_zero_literal(declared) for _ in range(declared.lanes)]
    if len(elements) < declared.lanes and all(
        (_constructed_type(element) is None or _constructed_type(element).lanes == 1)
        for element in elements
    ):
        elements.extend(
            _zero_literal(declared) for _ in range(declared.lanes - len(elements))
        )
    return elements


class _Inliner:
    """Replaces the reads of the followers that no parameter or local of the same name hides."""

    def __init__(self, followers, target):
        self.followers = followers
        self.target = target
        self.program = None
        # The names that the current function's parameters hide, and the functions that compute a follower for it.
        self.captured = frozenset()
        self.helpers = {}

    def run_program(self, program):
        self.program = program
        reads = self._reads()
        rename_shadows(program, reads)
        functions = list(program.functions or [])
        for stage in program_stages(program):
            functions += [*(stage.local_functions or []), stage.entry_point]
        for function in functions:
            if isinstance(function, A.FunctionNode) and function.body is not None:
                hidden = {p.name for p in function.parameters or []}
                self.captured = reads & hidden
                self._statement(function, "body", None, hidden, frozenset())
        self.captured = frozenset()
        program.functions = [
            *(helper for helper in self.helpers.values()),
            *(program.functions or []),
        ]

    def _reads(self):
        """The names that the values of the followers read."""
        return {
            name
            for _type_node, initializer in self.followers.values()
            for name in identifier_names(initializer)
            if name not in self.followers
        }

    def run_expression(self, owner, field):
        self._statement(owner, field, None, set(), frozenset())

    def _statement(self, owner, field, key, hidden, expanding):
        node = get_child(owner, field, key)
        if isinstance(node, A.IdentifierNode):
            if (
                node.name in self.followers
                and node.name not in hidden
                and node.name not in expanding
            ):
                set_child(
                    owner, field, key, self._read(node.name, expanding | {node.name})
                )
            return
        if isinstance(node, (A.BlockNode, A.ForNode)):
            hidden = set(hidden)
        for slot in list(child_slots(node)):
            self._statement(node, *slot, hidden, expanding)
        if isinstance(node, A.VariableNode):
            hidden.add(node.name)

    def _read(self, name, expanding):
        """What a function reads for ``name``: its value, or a call where a parameter hides a name in that value."""
        value = self.value(name, expanding)
        if not self.captured & identifier_names(value):
            return value
        helper = self.helpers.get(name)
        if helper is None:
            taken = _declared_names(self.program)
            taken |= {function.name for function in self.helpers.values()}
            helper = self.helpers[name] = A.FunctionNode(
                _fresh_name(f"{name}_value", taken),
                self.followers[name][0],
                [],
                A.BlockNode([A.ReturnNode(value)]),
            )
        return call(helper.name, [])

    def value(self, name, expanding=frozenset()):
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
        holder = call(spelling, _constructor_arguments(declared_type, initializer))
        for slot in list(child_slots(holder)):
            self._statement(holder, *slot, set(), expanding)
        constructed = _constructed_type(holder.arguments[0])
        if len(holder.arguments) == 1 and constructed == type_from_node(declared_type):
            return holder.arguments[0]
        return holder
