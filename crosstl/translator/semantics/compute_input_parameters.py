"""Built-in inputs a compute entry takes as parameters, read from CrossGL's built-in variables.

HLSL, Slang and WGSL let a compute entry group its built-in inputs in a structure
(``struct CSInput { uint3 id : SV_DispatchThreadID; uint index : SV_GroupIndex; }``), and HLSL and Slang give a
built-in fewer components than it has, or signed ones (``int2 id : SV_DispatchThreadID``). Other targets place less:

- GLSL output declared no variable for the structure and read an undeclared ``input``;
- an MSL kernel parameter takes its attribute itself, and a structure one needs ``[[stage_in]]``, whose members are
  vertex attributes (MSL 4.0 section 5.2.4). Metal output wrote ``CSInput input``, which no compiler accepts;
- CUDA, HIP and Mojo output made the structure a kernel argument, which holds whatever the host passes;
- HLSL and Slang output refused a structure with the dispatch's group count, which has no system value;
- a built-in inside a nested structure is one HLSL and Slang alone accept, and WGSL and SPIR-V give each built-in
  one type; their output kept both and failed validation;
- CUDA, HIP, Rust, Mojo and Slang output refused most built-ins declared with another type than their own, and GLSL,
  HLSL and Metal output signed ones (Metal's attributes take ``uint`` and ``ushort``);
- OpenCL C output refused every built-in parameter, although it reads the built-in variables.

There :func:`lower_compute_input_parameters` replaces the parameter with a local variable of the same name and type at
the start of the body, whose members are set from the built-in variables, converted to the declared type as HLSL
converts them: the leading components, and a signed integer from the unsigned one of equal bits. The entry may write
the variable like any parameter. A parameter that the body never reads is dropped.

A compute stage can also declare an input under another name, as in ``uint3 gid @input @gl_GlobalInvocationID;``.
:func:`bind_compute_input_aliases` resolves reads of such names before the target renames stage variables, so
:mod:`.builtin_input_reads` can pass each built-in to the helpers that need it.

A structure that holds a built-in input next to a member that is none, or a built-in that no compute stage has, is
refused with :class:`ComputeInputParameterError`. A structure without any built-in is a kernel argument, which
:mod:`.compute_entry_values` and the generators place.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .builtin_input_reads import (
    _COMPUTE_INPUTS,
    _METAL_COMPUTE_INPUTS,
    _builtin_of,
    _type_node,
    _walk,
    stage_entries,
)
from .builtin_stage_identifiers import _stage_functions
from .builtin_values import glsl_builtin_name
from .declaration_scopes import FreshNames, ScopedRenamer, declared_names
from .hub_types import iter_functions, iter_structs, type_from_node
from .stage_varyings import stage_name, stages

__all__ = [
    "ComputeInputParameterError",
    "bind_compute_input_aliases",
    "lower_compute_input_parameters",
]

_GLSL_TARGETS = frozenset({"opengl", "glsl", "webgl", "gles", "essl"})
_HLSL_TARGETS = frozenset({"directx", "hlsl", "dx11", "dx12", "d3d11", "d3d12"})
# The compute inputs HLSL and Slang have a system value for; the generators read the others from elsewhere.
_SYSTEM_VALUES = frozenset(
    {
        "gl_GlobalInvocationID",
        "gl_LocalInvocationID",
        "gl_WorkGroupID",
        "gl_LocalInvocationIndex",
    }
)
# Targets that take a structure of built-in inputs, each member of the built-in's own type.
_FLAT_STRUCT_TARGETS = frozenset({"wgsl", "vulkan", "spirv"})
# Targets whose generator places a built-in parameter of the built-in's own type, and these ones also with fewer
# unsigned components.
_NARROWED_INPUTS = {
    **dict.fromkeys(
        ("cuda", "hip", "rust", "mojo"), frozenset({"gl_GlobalInvocationID"})
    ),
    "slang": _SYSTEM_VALUES,
}
# Targets whose kernel parameters are arguments the host passes (or that refuse the parameter); their generators read these built-ins elsewhere only.
_KERNEL_ARGUMENT_TARGETS = frozenset({"cuda", "hip", "rust"})
_TARGETS = (
    _GLSL_TARGETS
    | _HLSL_TARGETS
    | _FLAT_STRUCT_TARGETS
    | frozenset(_NARROWED_INPUTS)
    | frozenset({"metal", "opencl"})
)
_INPUTS = {**_COMPUTE_INPUTS, **_METAL_COMPUTE_INPUTS}
_BIND_ALIASES = _HLSL_TARGETS | {"slang", "wgsl", "metal", "cuda", "hip"}
_COMPONENTS = "xyz"


class ComputeInputParameterError(TranslationDiagnostic):
    """A compute input declaration the target cannot bind unambiguously."""

    code = CODE_PREFIX + "compute-input-parameter-unsupported"


def _shape(type_node, bits=32):
    """``(is signed, component count)`` of an integer scalar or vector of ``bits``, or ``None`` for others."""
    value_type = type_from_node(type_node)
    if value_type is None or value_type.kind not in "iu" or value_type.bits != bits:
        return None
    return value_type.kind == "i", value_type.lanes


def _narrow_shape(type_node):
    """``(bits, is signed, component count)`` of an 8- or 16-bit integer (``ushort3``), or ``None``."""
    for bits in (8, 16):
        shape = _shape(type_node, bits)
        if shape is not None:
            return (bits, *shape)
    return None


def _has_own_type(builtin, declared):
    return _shape(declared) == _shape(_type_node(_INPUTS[builtin]))


def _places_structure(target, leaves):
    """Whether ``target`` takes a parameter of a structure with these ``(member path, member)`` built-in inputs."""
    if target in _HLSL_TARGETS or target == "slang":
        return all(_builtin_of(member) in _SYSTEM_VALUES for _, member in leaves)
    return target in _FLAT_STRUCT_TARGETS and all(
        len(path) == 1
        and _builtin_of(member) in _INPUTS
        and _has_own_type(_builtin_of(member), member.member_type)
        for path, member in leaves
    )


def _places_value(target, builtin, declared):
    """Whether ``target``'s generator takes ``builtin`` as a parameter of type ``declared``."""
    if target == "opencl":
        return False
    shape = _shape(declared)
    signed = shape is not None and shape[0]
    narrow = _narrow_shape(declared)
    if target == "slang" and narrow is not None:
        return False
    if target == "metal" and narrow is not None:
        # An attribute takes ``ushort`` components as well as ``uint`` ones (MSL 4.1 section 5.2.3.6).
        return narrow[:2] == (16, False)
    if target in _KERNEL_ARGUMENT_TARGETS and builtin not in _COMPUTE_INPUTS:
        return False
    if target in _NARROWED_INPUTS:
        return _has_own_type(builtin, declared) or (
            builtin in _NARROWED_INPUTS[target] and not signed
        )
    return target in _FLAT_STRUCT_TARGETS or not signed


def _value(builtin, declared):
    """The expression that reads ``builtin`` as ``declared``, or ``None`` when no conversion is defined."""
    narrow = _narrow_shape(declared)
    shape = narrow[1:] if narrow else _shape(declared)
    own_signed, own_count = _shape(_type_node(_INPUTS[builtin]))
    if shape is None or shape[1] > own_count:
        return None
    signed, count = shape
    value = A.IdentifierNode(builtin)
    if count < own_count:
        value = A.MemberAccessNode(value, _COMPONENTS[:count])
    if narrow:
        prefix = "i" if signed else "u"
        name = f"{prefix}{narrow[0]}vec{count}"
        if count == 1:
            name = f"{'' if signed else 'u'}int{narrow[0]}"
        value = A.FunctionCallNode(A.IdentifierNode(name), [value])
    elif signed != own_signed:
        constructor = "int" if count == 1 else f"ivec{count}"
        value = A.FunctionCallNode(A.IdentifierNode(constructor), [value])
    return value


class _AliasReads(ScopedRenamer):
    """Find free variable reads, respecting local declarations and keeping called functions intact."""

    def __init__(self, function, aliases):
        super().__init__(set(), lambda _: False)
        self.reads = {}
        names = set(aliases) - {p.name for p in function.parameters or []}
        self.visit(function.body, dict.fromkeys(names))

    def visit(self, node, renames):
        if isinstance(node, A.IdentifierNode) and node.name in renames:
            self.reads.setdefault(node.name, []).append(node)
        else:
            super().visit(node, renames)


def _aliases(stage, target):
    """Compute inputs declared under a different name from the system value."""
    aliases = {}
    variables = getattr(stage, "local_variables", None) or []
    for variable in variables:
        if not isinstance(variable, A.VariableNode):
            continue
        attributes = variable.attributes or []
        if not any(getattr(a, "name", "").lower() == "input" for a in attributes):
            continue
        names = {glsl_builtin_name(a) for a in attributes} - {None}
        if not names & _SYSTEM_VALUES or names == {variable.name}:
            continue
        name = variable.name
        if (
            len(names) != 1
            or name in _INPUTS
            or variable.initial_value is not None
            or any(
                v is not variable and getattr(v, "name", None) == name
                for v in variables
            )
        ):
            raise ComputeInputParameterError(
                f"conflicting declarations for compute input {name}", target=target
            )
        builtin = names.pop()
        if any(
            getattr(v, "name", None) == builtin and _builtin_of(v) != builtin
            for v in variables
        ):
            raise ComputeInputParameterError(
                f"conflicting declaration of {builtin}", target=target
            )
        if _value(builtin, variable.var_type) is None:
            raise ComputeInputParameterError(
                f"compute input {name} declares {builtin} with a type other than integers of at most its size",
                target=target,
            )
        aliases[name] = (builtin, variable.var_type)
    return aliases


def _full_inputs(entry, aliases, target):
    """An existing scalar parameter cannot also supply the other components of an alias."""
    inputs = {builtin for builtin, _ in aliases.values()}
    kept = []
    for parameter in entry.parameters or []:
        builtin = _builtin_of(parameter)
        if (
            parameter.name in aliases
            and builtin
            and builtin != aliases[parameter.name][0]
        ):
            raise ComputeInputParameterError(
                f"conflicting declarations for compute input {parameter.name}",
                target=target,
            )
        if builtin not in inputs or _has_own_type(builtin, parameter.param_type):
            kept.append(parameter)
            continue
        value = _value(builtin, parameter.param_type)
        if value is None:
            raise ComputeInputParameterError(
                f"conflicting input type for {builtin}", target=target
            )
        entry.body.statements.insert(
            0, A.VariableNode(parameter.name, parameter.param_type, value)
        )
    entry.parameters = kept


def _collect_reads(function, aliases, globals_, pending, target):
    reads = _AliasReads(function, aliases).reads
    if not reads:
        return
    hidden = declared_names(function.body) | globals_
    hidden.update(p.name for p in function.parameters or [] if p.name != _builtin_of(p))
    for name, identifiers in reads.items():
        builtin, declared = aliases[name]
        if name in globals_ or builtin in hidden:
            raise ComputeInputParameterError(
                f"conflicting declaration for {name} or {builtin} in {function.name}",
                target=target,
            )
        previous, prior_type, *_ = pending.setdefault(
            (id(function), name), (builtin, declared, identifiers, function)
        )
        if previous != builtin or type_from_node(prior_type) != type_from_node(
            declared
        ):
            raise ComputeInputParameterError(
                f"shared helper {function.name} reads conflicting declarations of {name}",
                target=target,
            )


def bind_compute_input_aliases(program, target):
    """Resolve free reads before stage names can be changed to avoid module-level function names."""
    if target not in _BIND_ALIASES or not isinstance(program, A.ShaderNode):
        return
    blocks = stages(program)
    bindings = [
        (stage, aliases)
        for stage in blocks
        if stage_name(stage) == "compute"
        and stage.entry_point is not None
        and (aliases := _aliases(stage, target))
    ]
    if not bindings:
        return
    module = {}
    for function in program.functions or []:
        module.setdefault(function.name, []).append(function)
    globals_ = {
        v.name
        for v in [*program.global_variables, *program.constants]
        if getattr(v, "name", None)
    }
    # Leave the bodies intact until all stages that call a shared helper have agreed on its inputs.
    pending = {}
    for stage, aliases in bindings:
        functions = (
            iter_functions(program)
            if len(blocks) == 1
            else _stage_functions(stage, module)
        )
        for function in functions:
            _collect_reads(function, aliases, globals_, pending, target)
        _full_inputs(stage.entry_point, aliases, target)
        stage.local_variables = [
            v for v in stage.local_variables if getattr(v, "name", None) not in aliases
        ]

    names = None
    for (_, name), (builtin, declared, reads, function) in pending.items():
        replacement = builtin
        if not _has_own_type(builtin, declared):
            if names is None:
                names = FreshNames(program)
                names.taken.update(f.name for f in iter_functions(program))
            replacement = names.fresh(f"cgl_input_{name}")
            function.body.statements.insert(
                0, A.VariableNode(replacement, declared, _value(builtin, declared))
            )
        for read in reads:
            read.name = replacement


class _Structures:
    """The structures of a program and the built-in inputs their members name."""

    def __init__(self, program, target):
        self.by_name = {struct.name: struct for struct in iter_structs(program)}
        self.target = target

    def of(self, type_node):
        return self.by_name.get(getattr(type_node, "name", None))

    def leaves(self, struct, path=(), enclosing=()):
        """``(member path, member)`` of every member of ``struct`` that is no structure itself."""
        for member in getattr(struct, "members", None) or []:
            nested = self.of(getattr(member, "member_type", None))
            if (
                nested is not None
                and _builtin_of(member) is None
                and nested.name not in enclosing
            ):
                yield from self.leaves(
                    nested, (*path, member.name), (*enclosing, struct.name)
                )
            else:
                yield (*path, member.name), member

    def inputs(self, function, parameter, struct):
        """``(member path, value)`` for each built-in in ``struct``, or ``None`` when the target places it."""
        leaves = list(self.leaves(struct))
        if not any(_builtin_of(member) in _INPUTS for _, member in leaves):
            return None
        if _places_structure(self.target, leaves):
            return None
        assignments = []
        for path, member in leaves:
            builtin = _builtin_of(member)
            value = _value(builtin, member.member_type) if builtin in _INPUTS else None
            if value is None:
                raise ComputeInputParameterError(
                    f"compute entry {function.name} takes {parameter.name}, whose member {'.'.join(path)} "
                    + (
                        f"declares {builtin} with a type other than integers of at most its size"
                        if builtin in _INPUTS
                        else "is not a built-in input of a compute stage"
                    ),
                    target=self.target,
                )
            assignments.append((path, value))
        return assignments


def _reads(function, name):
    return any(
        isinstance(node, A.IdentifierNode) and node.name == name
        for node in _walk(getattr(function, "body", None))
    )


def _statement(target, value):
    return A.ExpressionStatementNode(A.AssignmentNode(target, value))


def _lower_struct(parameter, assignments):
    statements = [A.VariableNode(parameter.name, parameter.param_type)]
    for path, value in assignments:
        member = A.IdentifierNode(parameter.name)
        for name in path:
            member = A.MemberAccessNode(member, name)
        statements.append(_statement(member, value))
    return statements


def _lower_parameter(function, parameter, structures, target):
    """The statements that stand for ``parameter``, or ``None`` when the generator places it."""
    struct = structures.of(parameter.param_type)
    if struct is not None:
        if getattr(parameter, "attributes", None):
            return None
        assignments = structures.inputs(function, parameter, struct)
        if assignments is None:
            return None
        return (
            _lower_struct(parameter, assignments)
            if _reads(function, parameter.name)
            else []
        )
    builtin = _builtin_of(parameter)
    if builtin not in _INPUTS:
        return None
    if _places_value(target, builtin, parameter.param_type) and not (
        # Metal reads the built-in variable from this parameter, which has to hold all of it then.
        target == "metal"
        and builtin != parameter.name
        and not _has_own_type(builtin, parameter.param_type)
        and _reads(function, builtin)
    ):
        return None
    value = _value(builtin, parameter.param_type)
    if value is None:
        return None
    if not _reads(function, parameter.name):
        return []
    return [A.VariableNode(parameter.name, parameter.param_type, value)]


def _clear_input_semantics(structures, struct):
    """Drop the built-in attributes of a structure that is a plain value from now on."""
    for _, member in structures.leaves(struct):
        member.attributes = [
            attribute
            for attribute in member.attributes or []
            if glsl_builtin_name(attribute) not in _INPUTS
        ]


def _uses_simd_rows(parameters):
    # thread_position_in_threadgroup and thread_index_in_simdgroup may
    # address the same row. Do not change a coordinate in isolation when
    # a second input exposes the original linear or global position.
    names = {
        glsl_builtin_name(attr)
        for parameter in parameters or []
        for attr in parameter.attributes or []
    }
    return {
        "gl_LocalInvocationID",
        "gl_SubgroupInvocationID",
    } <= names and names.isdisjoint(
        {"gl_GlobalInvocationID", "gl_LocalInvocationIndex"}
    )


def lower_compute_input_parameters(program, target, source=None) -> int:
    """Replace the compute entry parameters ``target`` cannot place with locals set from the built-in variables."""
    if target not in _TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    structures = _Structures(program, target)
    lowered = []
    for kind, function, _helpers, _stage in stage_entries(program):
        if kind != "compute" or function is None:
            continue
        statements = getattr(getattr(function, "body", None), "statements", None)
        if not isinstance(statements, list):
            continue
        kept, prologue = [], []
        for parameter in function.parameters or []:
            replacement = _lower_parameter(function, parameter, structures, target)
            if replacement is None:
                kept.append(parameter)
                continue
            prologue += replacement
            lowered.append(parameter)
        if (
            source == "metal"
            and target in _HLSL_TARGETS
            and _uses_simd_rows(function.parameters)
        ):
            function.annotations["metal_simd_rows"] = True
        function.parameters = kept
        statements[:0] = prologue
    for parameter in lowered:
        struct = structures.of(parameter.param_type)
        if struct is not None:
            _clear_input_semantics(structures, struct)
    return len(lowered)
