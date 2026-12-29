"""The quad of a thread in a compute kernel, for the targets that have no such input.

Metal numbers the quads of a threadgroup, ``[[quadgroup_index_in_threadgroup]]``, and the four threads of each,
``[[thread_index_in_quadgroup]]``, and ``quad_sum`` adds the values of a quad. No other target has these two inputs.

:func:`lower_quad_inputs` writes them with the subgroup inputs that the targets have. A quad is four lanes of a
subgroup that follow each other, as in ``subgroupClusteredAdd(x, 4)``, so the numbers fit the quad operations::

    thread = gl_SubgroupInvocationID % 4
    quad = gl_SubgroupID * (gl_SubgroupSize / 4) + gl_SubgroupInvocationID / 4

A program without operations between lanes has no use for the lanes themselves. It gets four threads that follow each
other in the threadgroup, ``gl_LocalInvocationIndex``, which needs no subgroups.

The HLSL and GLSL generators may replace subgroups by groups of threads (``software_subgroup_width``) and write quads for
those by themselves, so they call :func:`lower_quad_lanes` only where they keep subgroups.
"""

from __future__ import annotations

from .. import ast as A
from .builtin_input_reads import stage_entries
from .hub_types import type_from_node
from .rewrite import call

__all__ = ["lower_quad_inputs", "lower_quad_lanes"]

_QUAD = "gl_QuadGroupID"
_THREAD = "gl_QuadGroupInvocationID"
_LANE, _SUBGROUP, _SIZE = "gl_SubgroupInvocationID", "gl_SubgroupID", "gl_SubgroupSize"
_INDEX = "gl_LocalInvocationIndex"
# Metal has the inputs, and the other generators write them where they keep no subgroups.
_OWN = frozenset(
    {"metal", "cgl", "crossgl", "", "directx", "hlsl", "opengl", "glsl"}
    | {"webgl", "gles", "essl"}
)
# These have the sum over clusters of lanes, but no sum over quads.
_CLUSTERED = frozenset({"opencl", "mojo"})


def lower_quad_inputs(program, target) -> None:
    """Write the quad inputs of the kernels of ``program`` for ``target``."""
    target = str(target or "").lower()
    if target in _OWN or not isinstance(program, A.ShaderNode):
        return
    _lower(program, lanes=_has_lane_operations(program))
    if target in _CLUSTERED:
        _write_clustered_sums(program)


def lower_quad_lanes(program, clustered=False) -> None:
    """Write the quad inputs with the lanes of a subgroup where ``program`` adds the values of quads.

    With ``clustered`` the sums become ``WaveClusteredSum(value, 4)``. A function that reads the inputs without a
    parameter keeps them, and the generator writes or refuses both as it did.
    """
    if not isinstance(program, A.ShaderNode) or not any(
        getattr(node, "operation", None) == "QuadActiveSum" for node in program.walk()
    ):
        return
    if any(
        isinstance(node, A.IdentifierNode) and node.name in (_QUAD, _THREAD)
        for node in program.walk()
    ):
        return
    _lower(program, lanes=True)
    if clustered:
        _write_clustered_sums(program)


def _write_clustered_sums(program):
    for node in program.walk():
        if isinstance(node, A.WaveOpNode) and node.operation == "QuadActiveSum":
            node.operation = "WaveClusteredSum"
            node.arguments = [*node.arguments, _uint(4)]


def _has_lane_operations(program):
    return any(
        isinstance(node, A.WaveOpNode)
        or (
            isinstance(node, (A.AttributeNode, A.IdentifierNode))
            and str(node.name).startswith("gl_Subgroup")
        )
        for node in program.walk()
    )


def _lower(program, lanes):
    """Replace the quad parameters of each kernel by variables, computed from the lanes or from the thread index."""
    for stage, function, _helpers, _block in stage_entries(program):
        if stage != "compute" or function is None:
            continue
        statements = getattr(getattr(function, "body", None), "statements", None)
        inputs = [
            (parameter, name)
            for parameter in function.parameters or []
            for name in (_THREAD, _QUAD)
            if _input_name(parameter, (name,))
        ]
        if not inputs or not isinstance(statements, list):
            continue
        sources = _Sources(function)
        values = {
            _THREAD: lambda: _operation(_lane(sources, lanes), "%", _uint(4)),
            _QUAD: lambda: _quad(sources, lanes),
        }
        written = [
            A.VariableNode(
                parameter.name,
                parameter.param_type,
                _converted(parameter, values[name]),
            )
            for parameter, name in inputs
        ]
        replaced = {id(parameter) for parameter, _name in inputs}
        function.parameters = [
            parameter
            for parameter in function.parameters
            if id(parameter) not in replaced
        ] + sources.added
        statements[:0] = written


def _lane(sources, lanes):
    return sources.read(_LANE if lanes else _INDEX)


def _quad(sources, lanes):
    quad = _operation(_lane(sources, lanes), "/", _uint(4))
    if not lanes:
        return quad
    before = _operation(sources.read(_SIZE), "/", _uint(4))
    return _operation(_operation(sources.read(_SUBGROUP), "*", before), "+", quad)


def _converted(parameter, value):
    """``value()`` as the type of ``parameter``, which Metal lets be ``ushort``."""
    declared = type_from_node(parameter.param_type)
    if declared is None or (declared.kind, declared.bits) == ("u", 32):
        return value()
    width = "" if declared.bits == 32 else str(declared.bits)
    return call(f"{'u' if declared.kind == 'u' else ''}int{width}", [value()])


def _uint(value):
    return A.LiteralNode(value, A.PrimitiveType("uint"))


def _operation(left, operator, right):
    return A.BinaryOpNode(left, operator, right)


def _input_name(parameter, names):
    return next(
        (
            str(attribute.name)
            for attribute in getattr(parameter, "attributes", None) or []
            if str(getattr(attribute, "name", "")) in names
        ),
        None,
    )


class _Sources:
    """The subgroup inputs of an entry point: its own parameters, or new ones."""

    def __init__(self, function):
        self.parameters = {
            name: parameter.name
            for parameter in function.parameters or []
            if (name := _input_name(parameter, (_LANE, _SUBGROUP, _SIZE, _INDEX)))
            and _is_uint(parameter.param_type)
        }
        self.added = []
        self.taken = {
            str(node.name) for node in function.walk() if getattr(node, "name", None)
        }

    def read(self, name):
        if name not in self.parameters:
            parameter = f"crosstl_{name[3:]}"
            while parameter in self.taken:
                parameter += "_"
            self.added.append(
                A.ParameterNode(
                    parameter,
                    A.PrimitiveType("uint"),
                    attributes=[A.AttributeNode(name)],
                )
            )
            self.parameters[name] = parameter
        return A.IdentifierNode(self.parameters[name])


def _is_uint(declared):
    value = type_from_node(declared)
    return value is not None and (value.kind, value.bits, value.lanes) == ("u", 32, 1)
