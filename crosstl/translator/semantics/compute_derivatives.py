"""Derivatives in compute shaders for the targets that have them only in fragment shaders.

Shader Model 6.6 and GL_KHR_compute_shader_derivatives give a compute shader derivatives across the quads that its
thread group forms (:mod:`.derivative_groups`), and an implicit level of detail that comes from them. Metal, WGSL and
rust-gpu have neither. For them :func:`write_compute_derivatives` computes both:

* ``dFdx(v)`` is ``QuadReadLaneAt(v, 1) - QuadReadLaneAt(v, 0)`` and ``dFdy(v)`` the same with lane 2, the coarse
  derivatives, which HLSL's ``ddx`` is and which GLSL allows for ``dFdx``. The fine ones subtract across the row and
  the column of the invocation itself.
* ``texture(t, s, P)`` becomes ``textureGrad(t, s, P, dFdx(P), dFdy(P))``, and so do its forms with an offset, a
  projection and a comparison. A bias scales both gradients with a power of two, which adds it to the level.

A stage with a derivative but without a declared group gets the group that HLSL forms from its thread group size.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.call_graph import CallGraph
from .derivative_groups import (
    LINEAR,
    QUADS,
    declared_derivative_group,
    sized_derivative_group,
    thread_group_size,
)
from .hub_types import call_name
from .implicit_lod import (
    COMPUTE_WITH_QUADS,
    FRAGMENT_ONLY_REASONS,
    ImplicitLodStageUnsupportedError,
    _BaseLevelRewriter,
    _calls,
    _fragment_only_closure,
    _rename,
    _StageReach,
    rewrite_stage_functions,
)
from .lod_queries import _shape
from .rewrite import call, clone, is_pure
from .webgl_sampler_arrays import parsed_function

__all__ = ["DERIVATIVE_WORDS", "write_compute_derivatives"]

DERIVATIVE_WORDS = ("dfdx", "dfdy", "ddx", "ddy", "dpdx", "dpdy", "fwidth")
_TARGETS = frozenset({"metal", "wgsl", "webgpu", "rust"})
_PREFIX = "cgl_quad_"
# A derivative function: its axes and whether it is a fine one.
_FUNCTIONS = {
    name + precision: (axes, precision.lower().endswith("fine"))
    for name, axes in (("dFdx", "x"), ("dFdy", "y"), ("fwidth", "xy"))
    for precision in ("", "Coarse", "Fine", "_coarse", "_fine")
}
_FUNCTIONS.update(
    {
        name + precision: (axes, precision == "_fine")
        for name, axes in (("ddx", "x"), ("ddy", "y"))
        for precision in ("", "_coarse", "_fine")
    }
)
# An implicit sample: its form with gradients, and its operands before and after them.
_SAMPLES = {
    "texture": ("textureGrad", 0, 0),
    "textureOffset": ("textureGradOffset", 0, 1),
    "textureProj": ("textureProjGrad", 0, 0),
    "textureProjOffset": ("textureProjGradOffset", 0, 1),
    "textureCompare": ("textureCompareGrad", 1, 0),
    "textureCompareOffset": ("textureCompareGradOffset", 1, 1),
}
_DIMENSIONS = {"1d": 1, "2d": 2, "3d": 3, "cube": 3}
_LAYOUTS = {QUADS: "derivative_group_quadsKHR", LINEAR: "derivative_group_linearKHR"}
# Whether the invocation is in the second column and in the second row of its quad.
_PLACES = {
    QUADS: ("gl_LocalInvocationID.x & 1u", "gl_LocalInvocationID.y & 1u"),
    LINEAR: (
        "gl_LocalInvocationIndex & 1u",
        "(gl_LocalInvocationIndex >> 1u) & 1u",
    ),
}
_COARSE = """{kind} {name}({kind} value) {{
    return QuadReadLaneAt(value, {lane}) - QuadReadLaneAt(value, 0);
}}"""
_FINE = """{kind} {name}({kind} value) {{
    {kind} step = {across}(value) - value;
    return ({place}) == 0u ? step : -step;
}}"""


class _QuadDerivatives(_BaseLevelRewriter):
    """Writes the derivatives of the functions that compute stages with quads reach."""

    def __init__(self, graph, target, groups, clone_names):
        super().__init__(graph, target, True, clone_names)
        self.groups = groups
        self.helpers = {}

    def _visit_call(self, node):
        operation = call_name(node)
        if operation in _FUNCTIONS and operation not in self.clone_names:
            axes, is_fine = _FUNCTIONS[operation]
            if is_fine and len(self.groups) > 1:
                self._refuse(
                    node, operation, "the program's stages form quads in two ways"
                )
            (value,) = node.arguments
            lanes = self._float_lanes(value)
            if lanes is None:
                self._refuse(node, operation, "the type of its operand is not known")
            _rename(node, self._helper(axes, lanes, is_fine))
        elif operation in _SAMPLES and operation not in self.clone_names:
            self._write_gradients(node, operation)
        elif operation in self.clone_names:
            _rename(node, self.clone_names[operation])
        elif operation in FRAGMENT_ONLY_REASONS:
            self._refuse(node, operation, FRAGMENT_ONLY_REASONS[operation])

    def _refuse(self, node, operation, reason):
        raise ImplicitLodStageUnsupportedError(
            self.target,
            operation,
            "compute",
            reason,
            source_location=getattr(node, "source_location", None),
        )

    def _float_lanes(self, value):
        inferred = self.scope.infer(value)
        if inferred is None or inferred.kind != "f" or inferred.bits != 32:
            return None
        return inferred.lanes

    def _write_gradients(self, node, operation):
        explicit, before, after = _SAMPLES[operation]
        arguments = node.arguments
        place = 2 if self._is_separate_sampler(arguments[1]) else 1
        coordinate = arguments[place]
        texture = self.scope.node_type(arguments[0])
        while isinstance(texture, A.ArrayType):
            texture = texture.element_type
        shape = _shape(str(getattr(texture, "name", "")))
        given = self.scope.infer(coordinate)
        if shape is None or given is None or not is_pure(coordinate):
            self._refuse(
                node, operation, "its gradients need a coordinate of a known type"
            )
        lanes = _DIMENSIONS[shape]
        moving = self._components(coordinate, given.lanes, lanes)
        if "Proj" in operation:
            last = A.MemberAccessNode(clone(coordinate), "xyzw"[given.lanes - 1])
            moving = A.BinaryOpNode(moving, "/", last)
        if given.kind != "f":
            moving = call(_float_type(lanes), [moving])
        extra = arguments[place + 1 :]
        bias = extra[before + after :]
        gradients = [
            call(self._helper(axis, lanes, False), [clone(moving)]) for axis in "xy"
        ]
        if bias:
            gradients = [
                A.BinaryOpNode(
                    gradient, "*", call("exp2", [call("float", [clone(bias[0])])])
                )
                for gradient in gradients
            ]
        node.arguments = [
            *arguments[: place + 1],
            *extra[:before],
            *gradients,
            *extra[before : before + after],
        ]
        _rename(node, explicit)

    @staticmethod
    def _components(coordinate, given, lanes):
        """The first ``lanes`` components, without the layer, the reference value or the divisor."""
        if given == lanes:
            return clone(coordinate)
        return A.MemberAccessNode(clone(coordinate), "xyz"[:lanes])

    def _helper(self, axes, lanes, is_fine):
        """The name of the function that takes the derivative along ``axes`` of a vector of ``lanes`` floats."""
        kind = _float_type(lanes)
        name = f"{_PREFIX}{'fine' if is_fine else 'coarse'}_d{axes}_{kind}"
        if name in self.helpers:
            return name
        if len(axes) == 2:
            parts = [
                f"abs({self._helper(axis, lanes, is_fine)}(value))" for axis in axes
            ]
            text = f"{kind} {name}({kind} value) {{ return {' + '.join(parts)}; }}"
        elif is_fine:
            text = _FINE.format(
                kind=kind,
                name=name,
                across=f"QuadReadAcross{axes.upper()}",
                place=_PLACES[self.groups[0]]["xy".index(axes)],
            )
        else:
            text = _COARSE.format(kind=kind, name=name, lane=1 + "xy".index(axes))
        self.helpers[name] = clone(parsed_function(text))
        return name


def _float_type(lanes):
    return "float" if lanes == 1 else f"vec{lanes}"


def _declare_groups(program, graph, reach, target):
    """Give each compute stage with a derivative its group; returns the groups of the stages that have one."""
    taking = {
        id(graph.stage_of(index))
        for index in range(len(graph.functions))
        if graph.stage_of(index) is not None and reach[index]
    }
    groups = set()
    for stage in program.stages.values():
        if getattr(stage.stage, "value", None) != A.ShaderStage.COMPUTE.value:
            continue
        group = declared_derivative_group(stage)
        if group is None and id(stage) in taking:
            size = thread_group_size(stage)
            group = sized_derivative_group(size) if size else None
            if group is None and target in {"wgsl", "webgpu"}:
                # Metal's and Rust's generators refuse the function by themselves.
                raise ImplicitLodStageUnsupportedError(
                    target,
                    "dFdx",
                    "compute",
                    "derivatives need a thread group whose x and y are even, or whose size is a multiple of four",
                    source_location=getattr(
                        stage.entry_point, "source_location", None
                    ),
                )
            if group is not None:
                stage.layout_qualifiers = [
                    *(getattr(stage, "layout_qualifiers", None) or []),
                    A.LayoutQualifierNode([A.AttributeNode(_LAYOUTS[group])], "in"),
                ]
        if group is not None:
            groups.add(group)
    return groups


def _derivative_closure(graph):
    """Which functions take a derivative by its function, directly or through calls."""
    takes = [
        any(call_name(node) in _FUNCTIONS for node in _calls(function.body))
        for function in graph.functions
    ]
    changed = True
    while changed:
        changed = False
        for index, edges in enumerate(graph.edges):
            if not takes[index] and any(takes[callee] for callee in edges):
                takes[index] = changed = True
    return takes


def write_compute_derivatives(program, target) -> bool:
    """Write the derivatives and implicit samples of compute stages with quads as quad reads; returns whether any."""
    target = str(target or "").lower()
    if target not in _TARGETS or not getattr(program, "stages", None):
        return False
    graph = CallGraph(program)
    groups = _declare_groups(program, graph, _derivative_closure(graph), target)
    needs = _fragment_only_closure(graph)
    if not groups or not any(needs):
        return False
    rewriters = []

    def rewriter_for(clone_names):
        rewriters.append(_QuadDerivatives(graph, target, sorted(groups), clone_names))
        return rewriters[0]

    rewrite_stage_functions(
        program,
        graph,
        _StageReach(program, graph, quads=True),
        needs,
        frozenset({COMPUTE_WITH_QUADS}),
        rewriter_for,
    )
    helpers = rewriters[0].helpers
    program.functions[:0] = helpers.values()
    return bool(helpers)
