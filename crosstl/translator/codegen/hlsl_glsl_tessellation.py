"""GLSL-form tessellation stages raised into the hull and domain form HLSL and Slang output takes.

The GLSL and SPIR-V importers write a tessellation stage as GLSL declares one (GLSL 4.60 sections 4.3.4, 4.3.6,
4.4.1.2, 4.4.2.1, 7.1.3 and 8.16): the patch size in ``layout(vertices = N) out``, the domain, spacing and winding in a
stage ``layout(...) in`` (SPIR-V may carry them on either stage, which the SPIR-V importer writes as the entry's
``@domain``, ``@partitioning`` and ``@outputtopology``), per-vertex inputs and outputs as arrays
(``in vec4 position @location(0)[];`` or ``float4 position[32] @input @location(0);``), per-patch values as ``patch``
variables and ``gl_TessLevelOuter``/``gl_TessLevelInner``, all read and written by a parameterless ``void main()``.
HLSL has none of these (HLSL shader model 5 hull and domain shaders): a hull shader returns one control point per
invocation of its entry, takes the input patch as an ``InputPatch<T, N>`` parameter and names a patch-constant
function that runs once per patch, after every control point, and returns the tessellation factors and the other
per-patch values; a domain shader takes the patch constants, the domain location and the ``OutputPatch<T, N>`` as
parameters and returns its outputs. :func:`raise_glsl_tessellation_stages` rewrites both GLSL-form stages into the form
the HLSL importer writes, which the HLSL emitter lowers. Slang's hull and domain shaders are HLSL's, so Slang output
takes the same form.

Control stage:

* each per-vertex input array becomes a member of a ``HullInput`` control-point structure and each per-vertex output
  array a member of ``HullOutput``; ``gl_in[i].gl_Position`` and ``gl_out[gl_InvocationID].gl_Position`` become a
  member carrying ``gl_Position``. Patch outputs become members of the patch-constant structure ``HullPatchConstants``,
  after ``SV_TessFactor`` and ``SV_InsideTessFactor`` members sized to the domain (D3D11 functional specification
  section 10.3);
* when the stage ends by assigning every active tessellation level a literal, either unconditionally or in lane
  zero, and the control point calculation is independent of them, the patch-constant function returns the literals
  directly. This includes calls that only build a returned struct from float literals. The hull entry computes
  its own control point once.
* otherwise the body of ``main`` moves into a helper that takes the input patch, the invocation index, the control point it
  writes and a ``HullPatchState`` structure that holds every per-patch value with GLSL's sizes (``float[4]`` and
  ``float[2]`` levels). The entry point keeps its name, takes ``InputPatch<HullInput, M>`` and
  ``SV_OutputControlPointID``, calls the helper and returns the control point. The new patch-constant function calls the
  helper once for each invocation of the patch, in invocation order, with the control point the hull wrote for it, and
  returns the per-patch values with the levels the domain reads. GLSL leaves a per-patch output undefined when
  invocations write it with different values, so the last invocation's value is a valid result, and an invocation's
  own reads see its own writes in both functions;
* ``barrier()`` is dropped: with the reads refused below, no invocation reads a value another invocation wrote, so
  the barrier orders nothing;
* ``layout(vertices = N)`` becomes ``@outputcontrolpoints(N)``. HLSL names the domain, partitioning and output topology
  on the hull and GLSL on the evaluation stage: they come from the hull's own entry attributes or layout, else from the
  program's evaluation stage, else GLSL's defaults (``equal_spacing``, which HLSL calls ``integer``, and ``ccw``), with
  the domain taken from the tessellation levels the stage writes (``gl_TessLevelInner[1]`` or ``gl_TessLevelOuter[3]``
  only exist for quads, ``gl_TessLevelInner[0]`` and ``gl_TessLevelOuter[2]`` for triangles, two outer levels alone
  for isolines). ``M``, the input patch size, is the size the per-vertex input arrays declare when they declare one
  below ``gl_MaxPatchVertices`` (as SPIR-V from DXC does), otherwise ``N``: GLSL takes it from the draw, HLSL from the
  shader.

Evaluation stage:

* per-vertex inputs become members of a ``DomainInput`` control-point structure read from the
  ``OutputPatch<DomainInput, N>`` parameter, patch inputs and the levels members of ``DomainPatch``, the stage outputs
  and ``gl_Position`` members of the returned ``DomainOutput``; ``gl_TessCoord`` reads the ``SV_DomainLocation``
  parameter, which is a ``float2`` for quads and isolines, so those read ``vec3(location, 0.0)``, as GLSL defines its
  third component. ``N`` is the program's control stage's patch size, else one more than the highest control point the
  stage reads, and a stage that reads one with a non-constant index, reads none or reads ``gl_PatchVerticesIn``
  without its control stage is refused: the patch size is the hull's, which the domain shader must repeat. With its
  control stage, the domain shader always takes the hull's ``OutputPatch``, read or not. ``@domain`` comes from
  the stage layout; spacing, winding and ``point_mode`` belong to the hull in HLSL and are dropped from the domain.

A function that uses the stage interface takes what it uses as parameters (:mod:`.hlsl_glsl_tessellation_helpers`).

Reads of the levels past the domain's count, reads of another invocation's per-vertex output in a control stage,
reads of per-patch outputs in a control stage that calls ``barrier()``, functions that use the interface of two stages,
``gl_PointSize``, clip and cull distances, ``.length()`` of the patch arrays, interface blocks and control stages that
write memory or a module-scope variable (the patch-constant function runs the body again) are refused with
:class:`HlslTessellationStageError`. The program is rewritten in place: the caller passes a copy.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from ..semantics.hub_types import call_name
from ..semantics.rewrite import get_child, set_child
from ..semantics.stage_varyings import (
    FreshNames,
    attribute_text,
    explicit_location,
    function_local_names,
    int_literal,
    literal_int,
    rewrite_array_reads,
    slots,
)
from ..semantics.stage_varyings import stage_name as _stage_name
from ..semantics.stage_varyings import stages as _stages
from .hlsl_glsl_invocation_ids import invocation_id_copies, is_invocation_id
from .hlsl_glsl_tessellation_helpers import identifier_names as _identifier_names
from .hlsl_glsl_tessellation_helpers import (
    pass_stage_values,
    separate_shadowing_names,
    split_literal_levels,
)

__all__ = ["HlslTessellationStageError", "raise_glsl_tessellation_stages"]

HLSL_TARGETS = frozenset({"directx", "hlsl", "dx11", "dx12", "d3d11", "d3d12", "slang"})
_CONTROL = "tessellation_control"
_EVALUATION = "tessellation_evaluation"
_DOMAINS = {"triangles": "tri", "quads": "quad", "isolines": "isoline"}
_SPACINGS = {
    "equal_spacing": "integer",
    "fractional_odd_spacing": "fractional_odd",
    "fractional_even_spacing": "fractional_even",
}
_WINDINGS = {"cw": "triangle_cw", "ccw": "triangle_ccw"}
# The levels each domain's tessellator reads: (outer, inner).
_LEVEL_COUNTS = {"tri": (3, 1), "quad": (4, 2), "isoline": (2, 0)}
_OUTER, _INNER = "gl_TessLevelOuter", "gl_TessLevelInner"
# GLSL's sizes of the level arrays.
_LEVEL_SIZES = {_OUTER: 4, _INNER: 2}
_LEVEL_MEMBERS = {_OUTER: "tessLevelOuter", _INNER: "tessLevelInner"}
# gl_MaxPatchVertices; an input array declared with this size takes its size from the draw.
_MAX_PATCH_VERTICES = 32
_HULL_ATTRIBUTES = (
    "domain",
    "partitioning",
    "outputtopology",
    "outputcontrolpoints",
    "patchconstantfunc",
)
# Built-ins neither form carries yet; GLSL's per-vertex block members other than gl_Position among them.
_REFUSED_BUILTINS = {
    "gl_PointSize": "point-size",
    "gl_ClipDistance": "clip-distance",
    "gl_CullDistance": "cull-distance",
    "gl_Layer": "layer",
    "gl_ViewportIndex": "viewport-index",
}
_STAGE_BUILTINS = frozenset(
    {"gl_in", "gl_out", "gl_TessCoord", "gl_InvocationID", "gl_PrimitiveID"}
    | {"gl_PatchVerticesIn", "gl_Position", _OUTER, _INNER}
)
# Calls that write memory; the patch-constant function would repeat them.
_MEMORY_WRITE_PREFIXES = ("atomic", "imageAtomic", "imageStore", "Interlocked")
_MEMORY_WRITES = frozenset({"printf", "debugPrintfEXT"})
_POINT_MEMBERS = frozenset({"gl_Position"})
_PER_VERTEX_BLOCK_MEMBERS = frozenset(
    {"gl_Position", "gl_PointSize", "gl_ClipDistance", "gl_CullDistance"}
)
_DROPPED_ATTRIBUTES = frozenset({"input", "output", "in", "out", "patch", "stream"})
_INTERPOLATION = frozenset({"flat", "noperspective", "centroid", "sample", "smooth"})
_FLOAT = A.PrimitiveType("float")
_VEC4 = A.VectorType(A.PrimitiveType("float"), 4)


class HlslTessellationStageError(TranslationDiagnostic):
    """A GLSL-form tessellation stage construct the HLSL hull or domain form cannot carry."""

    def __init__(self, target, stage, detail, *, reason):
        self.reason_code = reason
        self.missing_capabilities = (f"{target}.glsl-tessellation.{reason}",)
        shader = "hull" if stage == _CONTROL else "domain"
        slang = target == "slang"
        super().__init__(
            f"{detail}; an HLSL {shader} shader takes its control points as a patch parameter and returns its "
            f"outputs, and {'Slang' if slang else 'HLSL'} output cannot express this GLSL-form tessellation stage that way",
            target=target,
            code=f"{CODE_PREFIX}{'slang' if slang else 'directx'}-glsl-tessellation-unsupported",
        )


def raise_glsl_tessellation_stages(program, target) -> int:
    """Rewrite the GLSL-form tessellation stages of ``program`` for HLSL and Slang; returns how many stages changed."""
    target = str(target or "").lower()
    if not isinstance(program, A.ShaderNode) or target not in HLSL_TARGETS:
        return 0
    tessellation = [
        stage
        for stage in _stages(program)
        if _stage_name(stage) in (_CONTROL, _EVALUATION)
    ]
    raised = [stage for stage in tessellation if is_glsl_form(stage)]
    if not raised:
        return 0
    # Every stage's modes are read before any rewrite clears them: the hull takes the domain, spacing and winding
    # the evaluation stage declares, and the domain the patch size the hull declares.
    modes = {id(stage): stage_modes(stage) for stage in tessellation}
    controls = [stage for stage in raised if _stage_name(stage) == _CONTROL]
    links = [
        _HullRaising(program, stage, target, modes, tessellation).run()
        for stage in controls
    ]
    # HLSL links a domain shader to its hull by type: the domain's OutputPatch holds the hull's output control
    # points and its patch-constant parameter is the hull's patch-constant structure.
    link = links[0] if len(links) == 1 else None
    for stage in raised:
        if _stage_name(stage) == _EVALUATION:
            _DomainRaising(program, stage, target, modes, tessellation, link).run()
    return len(raised)


def is_glsl_form(stage):
    entry = getattr(stage, "entry_point", None)
    if entry is None or getattr(entry, "parameters", None):
        return False
    return isinstance(getattr(entry, "body", None), A.BlockNode) and _is_void(
        getattr(entry, "return_type", None)
    )


def stage_modes(stage):
    """The tessellation modes a stage states, in HLSL's names, and the layout entries this pass does not know."""
    modes = {"unknown": []}
    entry = getattr(stage, "entry_point", None)
    for attribute in getattr(entry, "attributes", None) or []:
        name = str(getattr(attribute, "name", "")).lower()
        arguments = list(getattr(attribute, "arguments", None) or [])
        if name in _HULL_ATTRIBUTES and len(arguments) == 1:
            value = literal_int(arguments[0])
            modes[name] = (
                value if name == "outputcontrolpoints" else attribute_text(arguments[0])
            )
    for layout in getattr(stage, "layout_qualifiers", None) or []:
        for item in getattr(layout, "entries", None) or []:
            name = str(getattr(item, "name", ""))
            arguments = list(getattr(item, "arguments", None) or [])
            if name in _DOMAINS:
                modes.setdefault("domain", _DOMAINS[name])
            elif name in _SPACINGS:
                modes.setdefault("partitioning", _SPACINGS[name])
            elif name in _WINDINGS:
                modes.setdefault("winding", name)
            elif name == "point_mode":
                modes["point_mode"] = True
            elif name == "vertices" and len(arguments) == 1:
                modes["vertices"] = literal_int(arguments[0])
            else:
                modes["unknown"].append(name)
    return modes


def written_domain(uses, count, refuse, levels=None):
    """The domain whose levels a control stage writes, for a stage translated without its evaluation stage.

    ``uses`` are the :func:`slots` of the stage's functions, ``count`` its output points and ``levels`` the names it
    has for the level arrays, their own when it is ``None``. A patch of three points is a triangle, whose stage may
    set the levels that only a quad has as well.
    """
    levels = levels or {_OUTER: _OUTER, _INNER: _INNER}
    highest = {_OUTER: -1, _INNER: -1}
    for parent, field, _key, node in uses:
        if not isinstance(node, A.IdentifierNode) or node.name not in levels:
            continue
        level = levels[node.name]
        index = _constant_index(parent, field)
        if isinstance(parent, A.ArrayAccessNode) and is_invocation_id(
            parent.index_expr
        ):
            # Each invocation writes its own level, the last one the highest.
            index = count - 1
        if index is None or not 0 <= index < _LEVEL_SIZES[level]:
            refuse(
                f"the control stage uses {level} other than at a constant index, and the program has no "
                "tessellation evaluation stage to name the domain"
            )
        highest[level] = max(highest[level], index)
    if highest[_INNER] >= 1 or highest[_OUTER] >= 3:
        return "tri" if count == 3 else "quad"
    if highest[_INNER] == 0 or highest[_OUTER] == 2:
        return "tri"
    if highest[_OUTER] >= 0:
        return "isoline"
    refuse(
        "the control stage writes no tessellation level, and the program has no tessellation evaluation stage to "
        "name the domain"
    )


class _Raising:
    """What both stages' rewrites share: the interface, the helpers and the refusals."""

    def __init__(self, program, stage, target, modes, tessellation, link=None):
        self.link = link
        self.program = program
        self.stage = stage
        self.target = target
        self.kind = _stage_name(stage)
        self.entry = stage.entry_point
        self.modes = modes
        self.own = modes[id(stage)]
        self.tessellation = tessellation
        self.fresh = FreshNames(program)
        functions = list(getattr(program, "functions", None) or []) + list(
            getattr(stage, "local_functions", None) or []
        )
        self.functions, self.overloads = {}, {}
        for function in functions:
            if isinstance(function, A.FunctionNode):
                self.functions[function.name] = function
                self.overloads.setdefault(function.name, []).append(function)
        self.declared = []
        self.builtin_types = {}
        self.helpers = self.reachable([self.entry])[1:]
        variables = list(getattr(stage, "local_variables", None) or []) + list(
            getattr(program, "global_variables", None) or []
        )
        separate_shadowing_names(
            [self.entry, *self.helpers],
            {variable.name for variable in variables if _direction(variable)}
            | _STAGE_BUILTINS,
            self.fresh.names,
        )
        self.used = _identifier_names(*self.bodies())

    def bodies(self):
        return [function.body for function in (self.entry, *self.helpers)]

    def uses(self):
        """:func:`slots` of the entry and of every function it calls."""
        for body in self.bodies():
            yield from slots(body)

    def refuse(self, detail, reason):
        raise HlslTessellationStageError(self.target, self.kind, detail, reason=reason)

    def other_modes(self, kind):
        for stage in self.tessellation:
            if stage is not self.stage and _stage_name(stage) == kind:
                return self.modes[id(stage)]
        return {}

    def reachable(self, roots):
        found, pending = [], list(roots)
        while pending:
            function = pending.pop(0)
            if any(function is seen for seen in found):
                continue
            found.append(function)
            for _parent, _field, _key, node in slots(function.body):
                if isinstance(node, A.FunctionCallNode):
                    pending += [
                        callee
                        for callee in self.overloads.get(call_name(node), [])
                        if callee is not self.entry
                    ]
        return found

    def other_stage_functions(self):
        roots = [
            stage.entry_point
            for stage in _stages(self.program)
            if stage is not self.stage
            and getattr(stage, "entry_point", None) is not None
        ]
        return self.reachable(roots) if roots else []

    def other_stage_names(self):
        return _identifier_names(
            *(function.body for function in self.other_stage_functions())
        )

    def gather(self, used):
        """The stage's interface variables other than built-ins, as ``[(variable, direction, patch)]``."""
        local = list(getattr(self.stage, "local_variables", None) or [])
        shared = list(getattr(self.program, "global_variables", None) or [])
        single_stage = len(_stages(self.program)) == 1
        others = self.other_stage_names() if not single_stage else set()
        found = []
        for variable in local + shared:
            direction = _direction(variable)
            if direction is None:
                continue
            if _is_builtin(variable):
                self.declared.append(variable)
                self.builtin_types[variable.name] = getattr(variable, "var_type", None)
                continue
            is_shared = any(variable is other for other in shared)
            # An unused varying still occupies its slot of the signature the neighbouring stages link with, so every
            # one the stage declares is kept; a shader-level one belongs to this stage when no other stage could own it.
            if is_shared and not single_stage and variable.name not in used:
                continue
            if is_shared and variable.name in others:
                self.refuse(
                    f"interface variable '{variable.name}' is used by the {self.kind} stage and another stage",
                    "shared-interface-variable",
                )
            found.append((variable, direction, _is_patch(variable)))
        return found

    def check_interface(self, names, used):
        """Refuse helpers that two stages share, interface blocks and refused built-ins."""
        shared = self.other_stage_functions()
        for helper in self.helpers:
            touched = sorted(_identifier_names(helper.body) & names)
            if touched and any(helper is other for other in shared):
                self.refuse(
                    f"helper '{helper.name}' uses the stage variable '{touched[0]}' and another stage calls it too",
                    "helper-interface",
                )
        for struct in getattr(self.program, "structs", None) or []:
            block = _interface_block_names(struct)
            if block is not None and block & used:
                self.refuse(
                    f"interface block '{struct.name}' is used by the {self.kind} stage",
                    "interface-block",
                )
        for builtin, reason in _REFUSED_BUILTINS.items():
            if builtin in used:
                self.refuse(
                    f"the {self.kind} stage uses {builtin}, which HLSL output does not carry yet",
                    reason,
                )
        for _parent, _field, _key, node in self.uses():
            if isinstance(node, A.MemberAccessNode) and _per_vertex_array(
                node.object_expr, ("gl_in", "gl_out")
            ):
                if node.member not in _POINT_MEMBERS:
                    self.refuse(
                        f"the {self.kind} stage uses {node.object_expr.array_expr.name}[].{node.member}",
                        _REFUSED_BUILTINS.get(node.member, "per-vertex-builtin"),
                    )
            if _is_length_call(node):
                self.refuse(
                    f"the {self.kind} stage takes the length of "
                    f"'{node.function.object_expr.name}', which GLSL sizes as gl_MaxPatchVertices and HLSL "
                    "as the patch",
                    "patch-length",
                )
        unknown = self.own.get("unknown") or []
        if unknown:
            self.refuse(
                f"{self.kind} layout '{unknown[0]}' has no HLSL form", "layout-entry"
            )

    def builtin_type(self, name):
        declared = self.builtin_types.get(name)
        return declared if declared is not None else A.PrimitiveType("int")

    def inout(self, name, struct):
        return A.ParameterNode(name, A.NamedType(struct), qualifiers=["inout"])

    def replace_identifiers(self, body, replacements):
        """Replace each read of a name in ``replacements`` by ``replacements[name]()``."""
        for parent, field, key, node in list(slots(body)):
            if not isinstance(node, A.IdentifierNode) or node.name not in replacements:
                continue
            if isinstance(parent, A.FunctionCallNode) and field == "function":
                continue
            if get_child(parent, field, key) is node:
                set_child(parent, field, key, replacements[node.name]())

    def drop_interface(self):
        gathered = {id(variable) for variable in self.dropped}
        self.stage.local_variables = [
            variable
            for variable in getattr(self.stage, "local_variables", None) or []
            if id(variable) not in gathered
        ]
        self.program.global_variables = [
            variable
            for variable in getattr(self.program, "global_variables", None) or []
            if id(variable) not in gathered
        ]
        self.program.structs = [
            struct
            for struct in getattr(self.program, "structs", None) or []
            if not _is_per_vertex_block(struct)
        ]
        self.stage.layout_qualifiers = []

    def entry_attributes(self, added):
        kept = [
            attribute
            for attribute in getattr(self.entry, "attributes", None) or []
            if str(getattr(attribute, "name", "")).lower() not in _HULL_ATTRIBUTES
        ]
        self.entry.attributes = added + kept


class _DomainRaising(_Raising):
    def run(self):
        self.domain = self.own.get("domain")
        if self.domain not in _LEVEL_COUNTS:
            self.refuse(
                "the tessellation_evaluation stage declares no triangles, quads or isolines domain",
                "domain",
            )
        self.classify()
        self.check_interface(
            set(self.inputs)
            | set(self.patch_inputs)
            | set(self.outputs)
            | {"gl_in", "gl_TessCoord", "gl_PrimitiveID", "gl_PatchVerticesIn"}
            | {"gl_Position", _OUTER, _INNER},
            self.used,
        )
        self.count = self.patch_size()
        self.names = {
            key: self.fresh(preferred)
            for key, preferred in (
                ("point", "DomainInput"),
                ("patch_struct", "DomainPatch"),
                ("output_struct", "DomainOutput"),
                ("patch", "patch"),
                ("constants", "constants"),
                ("location", "tessCoord"),
                ("output", "output"),
            )
        }
        structs = self.structures()
        prologue = self.rewrite()
        self.rebuild_entry(prologue)
        self.program.structs = (
            list(getattr(self.program, "structs", None) or []) + structs
        )
        self.drop_interface()

    def classify(self):
        self.inputs, self.patch_inputs, self.outputs = {}, {}, {}
        variables = self.gather(self.used)
        for variable, direction, patch in variables:
            if direction == "output" and patch:
                self.refuse(
                    f"the evaluation stage declares the patch output '{variable.name}'",
                    "patch-output",
                )
            if direction == "input" and not patch:
                if not isinstance(getattr(variable, "var_type", None), A.ArrayType):
                    self.refuse(
                        f"per-vertex input '{variable.name}' is not an array of the patch's control points",
                        "input-array",
                    )
                self.inputs[variable.name] = variable
            elif direction == "input":
                self.patch_inputs[variable.name] = variable
            else:
                self.outputs[variable.name] = variable
        self.dropped = [variable for variable, _d, _p in variables] + self.declared

    def linked_inputs(self):
        """Read the control points and patch constants from the structures the program's hull declares."""
        link = self.link
        self.names["point"], self.names["patch_struct"] = (
            link["points"],
            link["constants"],
        )
        self.point_sources, self.constants = {}, {}
        for sources, found, variables, what in (
            (self.point_sources, link["point_members"], self.inputs, "per-vertex"),
            (self.constants, link["constant_members"], self.patch_inputs, "patch"),
        ):
            for name, variable in variables.items():
                location = explicit_location(variable)
                if location not in found:
                    self.refuse(
                        f"the evaluation stage reads the {what} input '{name}' at location {location}, which "
                        "the program's tessellation control stage does not write",
                        "linked-interface",
                    )
                sources[name] = found[location]
        if "gl_in" in self.used:
            if link["position"] is None:
                self.refuse(
                    "the evaluation stage reads gl_in[].gl_Position, which the program's tessellation control "
                    "stage does not write",
                    "linked-interface",
                )
            self.point_sources["gl_in"] = link["position"]
        self.levels = dict(link["levels"])
        # The domain shader takes the hull's patch even when it reads no control point: DXIL records the patch
        # size as the domain's input control point count, which must be the hull's output control point count.
        return True

    def structures(self):
        """The control-point, patch-constant and output structures, recording the member each name reads."""
        if self.link is not None:
            self.has_points = self.linked_inputs()
            return self.output_structure([])
        point_members, taken, self.point_sources = [], set(), {}
        for name, variable in self.inputs.items():
            self.point_sources[name] = _unique(name, taken)
            point_members.append(
                _member(
                    self.point_sources[name],
                    variable.var_type.element_type,
                    variable,
                    False,
                )
            )
        if "gl_in" in self.used:
            self.point_sources["gl_in"] = _unique("position", taken)
            point_members.append(
                _builtin_member(self.point_sources["gl_in"], _VEC4, "gl_Position")
            )
        patch_members, taken, self.levels = [], set(), {}
        for level, size in zip((_OUTER, _INNER), _LEVEL_COUNTS[self.domain]):
            if size:
                self.levels[level] = (_unique(_LEVEL_MEMBERS[level], taken), size)
                patch_members.append(
                    _builtin_member(
                        self.levels[level][0],
                        A.ArrayType(_FLOAT, int_literal(size)),
                        level,
                    )
                )
        self.constants = {}
        for name, variable in self.patch_inputs.items():
            self.constants[name] = _unique(name, taken)
            patch_members.append(
                _member(self.constants[name], variable.var_type, variable, False)
            )
        self.has_points = bool(point_members)
        structs = [A.StructNode(self.names["patch_struct"], patch_members)]
        if point_members:
            structs.insert(0, A.StructNode(self.names["point"], point_members))
        return self.output_structure(structs)

    def output_structure(self, structs):
        output_members, taken, self.results = [], set(), {}
        for name, variable in self.outputs.items():
            self.results[name] = _unique(name, taken)
            output_members.append(
                _member(self.results[name], variable.var_type, variable, True)
            )
        if "gl_Position" in self.used:
            self.results["gl_Position"] = _unique("position", taken)
            output_members.append(
                _builtin_member(self.results["gl_Position"], _VEC4, "gl_Position")
            )
        self.has_outputs = bool(output_members)
        if output_members:
            structs.append(A.StructNode(self.names["output_struct"], output_members))
        return structs

    def rewrite(self):
        """Rewrite the reads and writes of the interface; returns the statements to prepend to the entry."""
        self.primitive = (
            self.fresh("primitiveID") if "gl_PrimitiveID" in self.used else None
        )
        prologue = self.rewrite_function(self.entry)
        for helper in self.helpers:
            helper.body.statements[0:0] = self.rewrite_function(helper)
        return prologue

    def rewrite_function(self, function):
        names, prologue = self.names, []
        used = _identifier_names(function.body)
        if "gl_in" in used:
            source = _patch_member(names["patch"], self.point_sources["gl_in"])
            if rewrite_array_reads(
                function,
                "gl_in",
                None,
                self.count,
                {"gl_Position": source},
                self.refuse,
            ):
                self.refuse(
                    "the evaluation stage uses gl_in other than through gl_in[i].gl_Position",
                    "per-vertex-builtin",
                )
        for name, variable in self.inputs.items():
            if name in used:
                prologue += rewrite_array_reads(
                    function,
                    name,
                    variable.var_type.element_type,
                    self.count,
                    {None: _patch_member(names["patch"], self.point_sources[name])},
                    self.refuse,
                )
        self.rewrite_levels(function.body)
        replacements = {
            name: _member_reader(names["constants"], member)
            for name, member in self.constants.items()
        }
        replacements.update(
            {
                name: _member_reader(names["output"], member)
                for name, member in self.results.items()
            }
        )
        replacements["gl_TessCoord"] = lambda: A.IdentifierNode(names["location"])
        replacements["gl_PatchVerticesIn"] = lambda: int_literal(self.count)
        if self.primitive is not None:
            kind = self.builtin_type("gl_PrimitiveID")
            replacements["gl_PrimitiveID"] = lambda: _convert(
                kind, A.IdentifierNode(self.primitive)
            )
        self.replace_identifiers(function.body, replacements)
        return prologue

    def rebuild_entry(self, prologue):
        entry, names = self.entry, self.names
        parameters = [
            A.ParameterNode(names["constants"], A.NamedType(names["patch_struct"]))
        ]
        if self.domain == "tri":
            location = names["location"]
            location_type = A.VectorType(_FLOAT, 3)
        else:
            # SV_DomainLocation is a float2 for quads and isolines; GLSL's third component is 0.0 there.
            location = self.fresh("domainLocation")
            location_type = A.VectorType(_FLOAT, 2)
            prologue.insert(
                0,
                A.VariableNode(
                    names["location"],
                    A.VectorType(_FLOAT, 3),
                    initial_value=A.FunctionCallNode(
                        A.IdentifierNode("vec3"),
                        [A.IdentifierNode(location), A.LiteralNode(0.0, _FLOAT)],
                    ),
                ),
            )
        parameters.append(
            A.ParameterNode(
                location, location_type, attributes=[A.AttributeNode("gl_TessCoord")]
            )
        )
        if self.has_points:
            parameters.append(
                A.ParameterNode(
                    names["patch"],
                    _patch_type("OutputPatch", names["point"], self.count),
                    qualifiers=["const"],
                )
            )
        if self.primitive is not None:
            parameters.append(_system_value(self.primitive, "gl_PrimitiveID"))
        if self.has_outputs:
            prologue.insert(
                0, A.VariableNode(names["output"], A.NamedType(names["output_struct"]))
            )
            _return_value(entry.body, names["output"])
        entry.body.statements[0:0] = prologue
        entry.parameters = parameters
        values = [
            (
                A.ParameterNode(names["location"], A.VectorType(_FLOAT, 3))
                if parameter.name == location
                else A.ParameterNode(
                    parameter.name,
                    parameter.param_type,
                    qualifiers=parameter.qualifiers,
                )
            )
            for parameter in parameters
        ]
        if self.has_outputs:
            values.append(self.inout(names["output"], names["output_struct"]))
        pass_stage_values(entry, self.helpers, values)
        entry.return_type = (
            A.NamedType(names["output_struct"])
            if self.has_outputs
            else A.PrimitiveType("void")
        )
        self.entry_attributes([_string_attribute("domain", self.domain)])

    def patch_size(self):
        """The control points of the patch: the control stage's, else the fewest the stage reads."""
        control = self.other_modes(_CONTROL)
        size = control.get("vertices") or control.get("outputcontrolpoints")
        if isinstance(size, int) and size > 0:
            return size
        if "gl_PatchVerticesIn" in self.used:
            self.refuse(
                "the evaluation stage reads gl_PatchVerticesIn, and without the program's tessellation control "
                "stage the patch size is the draw's",
                "patch-size",
            )
        highest = -1
        arrays = set(self.inputs) | {"gl_in"}
        for parent, field, _key, node in self.uses():
            if not isinstance(node, A.IdentifierNode) or node.name not in arrays:
                continue
            index = _constant_index(parent, field)
            if index is None or index < 0:
                self.refuse(
                    f"the evaluation stage uses '{node.name}' other than with a constant index, and without the "
                    "program's tessellation control stage the patch size is the draw's",
                    "patch-size",
                )
            highest = max(highest, index)
        if highest < 0:
            self.refuse(
                "the evaluation stage reads no control point, and without the program's tessellation control stage "
                "the patch size and control-point structure the domain shader must repeat are the hull's",
                "patch-size",
            )
        return highest + 1

    def rewrite_levels(self, body):
        for parent, field, key, node in list(slots(body)):
            if not isinstance(node, A.IdentifierNode) or node.name not in (
                _OUTER,
                _INNER,
            ):
                continue
            index = _constant_index(parent, field)
            member, size = self.levels.get(node.name, (None, 0))
            if index is None or not 0 <= index < size:
                self.refuse(
                    f"the evaluation stage reads {node.name} other than at a constant index below the "
                    f"{size} levels its domain has, which HLSL's patch constants do not carry",
                    "level-index",
                )
            set_child(
                parent,
                field,
                key,
                A.MemberAccessNode(A.IdentifierNode(self.names["constants"]), member),
            )


class _HullRaising(_Raising):
    def run(self):
        self.count = self.own.get("vertices") or self.own.get("outputcontrolpoints")
        if not isinstance(self.count, int) or self.count <= 0:
            self.refuse(
                "the tessellation_control stage declares no layout(vertices = N) out",
                "output-vertices",
            )
        self.classify()
        self.check_interface(
            set(self.inputs)
            | set(self.outputs)
            | set(self.patch_outputs)
            | {"gl_in", "gl_out", "gl_InvocationID", "gl_PrimitiveID"}
            | {"gl_PatchVerticesIn", _OUTER, _INNER},
            self.used,
        )
        self.domain, partitioning, topology = self.tessellator()
        self.input_count = self.input_patch_size()
        self.check_barrier(set(self.patch_outputs) | {_OUTER, _INNER})
        self.check_memory_writes(
            set(self.inputs)
            | set(self.outputs)
            | set(self.patch_outputs)
            | {"gl_in", "gl_out", _OUTER, _INNER}
        )
        entry = self.entry
        self.names = {
            key: self.fresh(preferred)
            for key, preferred in (
                ("input_struct", "HullInput"),
                ("output_struct", "HullOutput"),
                ("state_struct", "HullPatchState"),
                ("constants_struct", "HullPatchConstants"),
                ("invocation_function", f"{entry.name}_invocation"),
                ("constants_function", f"{entry.name}_patch_constants"),
                ("patch", "patch"),
                ("points", "points"),
                ("point", "controlPoint"),
                ("state", "patchState"),
                ("result", "result"),
                ("invocation", "invocationID"),
                ("loop", "invocation"),
            )
        }
        self.primitive = (
            self.fresh("primitiveID") if "gl_PrimitiveID" in self.used else None
        )
        structs = self.structures()
        helper = self.invocation_function()
        split = None
        if not (self.state or self.primitive):
            split = split_literal_levels(
                helper.body,
                self.names,
                self.levels,
                # Helpers have their own local copies of the invocation ID.
                # With helpers, require the entry's built-in ID itself.
                self.own_indices if not self.helpers else frozenset(),
                helpers=self.helpers,
                structs=self.program.structs,
            )
        if split is None:
            point = None
            functions = [helper, self.constants_function()]
        else:
            point, writes = split
            names = self.names
            # Preserve the source ID type. SV_OutputControlPointID itself is unsigned.
            self.replace_identifiers(
                point,
                {
                    names["invocation"]: lambda: _convert(
                        self.builtin_type("gl_InvocationID"),
                        A.IdentifierNode(names["invocation"]),
                    )
                },
            )
            self.replace_identifiers(
                writes, {names["state"]: lambda: A.IdentifierNode(names["result"])}
            )
            structs = [
                struct for struct in structs if struct.name != names["state_struct"]
            ]
            functions = [self.constants_function(writes)]
        self.rebuild_entry(partitioning, topology, point)
        self.stage.local_functions = (
            list(getattr(self.stage, "local_functions", None) or []) + functions
        )
        self.program.structs = (
            list(getattr(self.program, "structs", None) or []) + structs
        )
        self.drop_interface()
        return {
            "points": self.names["output_struct"],
            "point_members": {
                explicit_location(variable): self.point_members[name]
                for name, variable in self.outputs.items()
            },
            "position": self.point_members.get("gl_out"),
            "constants": self.names["constants_struct"],
            "constant_members": {
                explicit_location(variable): self.state[name]
                for name, variable in self.patch_outputs.items()
            },
            "levels": {
                level: entry for level, entry in self.levels.items() if entry[1]
            },
        }

    def classify(self):
        self.inputs, self.outputs, self.patch_outputs = {}, {}, {}
        variables = self.gather(self.used)
        for variable, direction, patch in variables:
            if direction == "input" and patch:
                self.refuse(
                    f"the control stage declares the patch input '{variable.name}'",
                    "patch-input",
                )
            if not patch and not isinstance(
                getattr(variable, "var_type", None), A.ArrayType
            ):
                self.refuse(
                    f"per-vertex {direction} '{variable.name}' is not an array of the patch's control points",
                    f"{direction}-array",
                )
            if direction == "input":
                self.inputs[variable.name] = variable
            elif patch:
                self.patch_outputs[variable.name] = variable
            else:
                self.outputs[variable.name] = variable
        self.dropped = [variable for variable, _d, _p in variables] + self.declared

    def structures(self):
        """The input and output control points, the per-patch state and the patch constants."""
        input_members, taken, self.input_sources = [], set(), {}
        for name, variable in self.inputs.items():
            self.input_sources[name] = _unique(name, taken)
            input_members.append(
                _member(
                    self.input_sources[name],
                    variable.var_type.element_type,
                    variable,
                    False,
                )
            )
        if "gl_in" in self.used:
            self.input_sources["gl_in"] = _unique("position", taken)
            input_members.append(
                _builtin_member(self.input_sources["gl_in"], _VEC4, "gl_Position")
            )
        output_members, taken, self.point_members = [], set(), {}
        for name, variable in self.outputs.items():
            self.point_members[name] = _unique(name, taken)
            output_members.append(
                _member(
                    self.point_members[name],
                    variable.var_type.element_type,
                    variable,
                    False,
                )
            )
        if "gl_out" in self.used:
            self.point_members["gl_out"] = _unique("position", taken)
            output_members.append(
                _builtin_member(self.point_members["gl_out"], _VEC4, "gl_Position")
            )
        state_members, constant_members, taken = [], [], set()
        self.levels, self.state = {}, {}
        for level, size in zip((_OUTER, _INNER), _LEVEL_COUNTS[self.domain]):
            self.levels[level] = (_unique(_LEVEL_MEMBERS[level], taken), size)
            state_members.append(
                A.StructMemberNode(
                    self.levels[level][0],
                    A.ArrayType(_FLOAT, int_literal(_LEVEL_SIZES[level])),
                )
            )
            if size:
                constant_members.append(
                    _builtin_member(
                        self.levels[level][0],
                        A.ArrayType(_FLOAT, int_literal(size)),
                        level,
                    )
                )
        for name, variable in self.patch_outputs.items():
            self.state[name] = _unique(name, taken)
            state_members.append(
                A.StructMemberNode(self.state[name], variable.var_type)
            )
            constant_members.append(
                _member(self.state[name], variable.var_type, variable, False)
            )
        names = self.names
        return [
            A.StructNode(names["input_struct"], input_members),
            A.StructNode(names["output_struct"], output_members),
            A.StructNode(names["state_struct"], state_members),
            A.StructNode(names["constants_struct"], constant_members),
        ]

    def invocation_function(self):
        """The helper that runs the stage's ``main`` for one invocation."""
        names = self.names
        parameters = [
            A.ParameterNode(names["patch"], self.input_patch_type()),
            A.ParameterNode(names["invocation"], self.builtin_type("gl_InvocationID")),
        ]
        if self.primitive is not None:
            parameters.append(
                A.ParameterNode(self.primitive, self.builtin_type("gl_PrimitiveID"))
            )
        parameters += [
            self.inout(names["point"], names["output_struct"]),
            self.inout(names["state"], names["state_struct"]),
        ]
        helper = A.FunctionNode(
            names["invocation_function"],
            A.PrimitiveType("void"),
            parameters,
            self.entry.body,
        )
        replacements = {
            name: _member_reader(names["state"], member)
            for name, member in self.state.items()
        }
        replacements.update(
            {
                name: _member_reader(names["state"], member)
                for name, (member, _size) in self.levels.items()
            }
        )
        replacements["gl_InvocationID"] = lambda: A.IdentifierNode(names["invocation"])
        replacements["gl_PatchVerticesIn"] = lambda: int_literal(self.input_count)
        if self.primitive is not None:
            replacements["gl_PrimitiveID"] = lambda: A.IdentifierNode(self.primitive)
        for function in (helper, *self.helpers):
            self.rewrite_body(function, replacements)
        pass_stage_values(helper, self.helpers, parameters)
        return helper

    def invoke(self, invocation):
        names = self.names
        arguments = [
            A.IdentifierNode(names["patch"]),
            _convert(self.builtin_type("gl_InvocationID"), invocation),
        ]
        if self.primitive is not None:
            arguments.append(
                _convert(
                    self.builtin_type("gl_PrimitiveID"),
                    A.IdentifierNode(self.primitive),
                )
            )
        arguments += [
            A.IdentifierNode(names["point"]),
            A.IdentifierNode(names["state"]),
        ]
        return A.ExpressionStatementNode(
            A.FunctionCallNode(
                A.IdentifierNode(names["invocation_function"]), arguments
            )
        )

    def replay_patch(self):
        """Run each invocation in order, then copy the active patch values."""
        names = self.names
        loop = A.IdentifierNode(names["loop"])
        copies = []
        for member, size in self.levels.values():
            for index in range(size):
                copies.append(
                    A.AssignmentNode(
                        A.ArrayAccessNode(
                            _member_reader(names["result"], member)(),
                            int_literal(index),
                        ),
                        A.ArrayAccessNode(
                            _member_reader(names["state"], member)(),
                            int_literal(index),
                        ),
                    )
                )
        copies += [
            A.AssignmentNode(
                _member_reader(names["result"], member)(),
                _member_reader(names["state"], member)(),
            )
            for member in self.state.values()
        ]
        each_invocation = A.ForNode(
            A.VariableNode(
                names["loop"], A.PrimitiveType("int"), initial_value=int_literal(0)
            ),
            A.BinaryOpNode(
                A.IdentifierNode(names["loop"]), "<", int_literal(self.count)
            ),
            A.UnaryOpNode("++", A.IdentifierNode(names["loop"]), is_postfix=True),
            A.BlockNode(
                [
                    A.VariableNode(
                        names["point"],
                        A.NamedType(names["output_struct"]),
                        initial_value=A.ArrayAccessNode(
                            A.IdentifierNode(names["points"]), loop
                        ),
                    ),
                    self.invoke(A.IdentifierNode(names["loop"])),
                ]
            ),
        )
        return [
            A.VariableNode(names["state"], A.NamedType(names["state_struct"])),
            each_invocation,
            *copies,
        ]

    def constants_function(self, writes=None):
        names = self.names
        parameters = [A.ParameterNode(names["patch"], self.input_patch_type())]
        if writes is None:
            parameters.append(
                A.ParameterNode(
                    names["points"],
                    _patch_type("OutputPatch", names["output_struct"], self.count),
                    qualifiers=["const"],
                )
            )
            statements = self.replay_patch()
        else:
            statements = writes.statements
        if self.primitive is not None:
            parameters.append(_system_value(self.primitive, "gl_PrimitiveID"))
        return A.FunctionNode(
            names["constants_function"],
            A.NamedType(names["constants_struct"]),
            parameters,
            A.BlockNode(
                [
                    A.VariableNode(
                        names["result"], A.NamedType(names["constants_struct"])
                    ),
                    *statements,
                    A.ReturnNode(A.IdentifierNode(names["result"])),
                ]
            ),
        )

    def rebuild_entry(self, partitioning, topology, point):
        names, entry = self.names, self.entry
        entry.parameters = [
            A.ParameterNode(names["patch"], self.input_patch_type()),
            _system_value(names["invocation"], "gl_InvocationID"),
        ]
        if self.primitive is not None:
            entry.parameters.append(_system_value(self.primitive, "gl_PrimitiveID"))
        entry.return_type = A.NamedType(names["output_struct"])
        statements = (
            [
                A.VariableNode(names["state"], A.NamedType(names["state_struct"])),
                self.invoke(A.IdentifierNode(names["invocation"])),
            ]
            if point is None
            else point.statements
        )
        entry.body = A.BlockNode(
            [
                A.VariableNode(names["point"], A.NamedType(names["output_struct"])),
                *statements,
                A.ReturnNode(A.IdentifierNode(names["point"])),
            ]
        )
        self.entry_attributes(
            [
                _string_attribute("domain", self.domain),
                _string_attribute("partitioning", partitioning),
                _string_attribute("outputtopology", topology),
                A.AttributeNode("outputcontrolpoints", [int_literal(self.count)]),
                _string_attribute("patchconstantfunc", names["constants_function"]),
            ]
        )

    def input_patch_type(self):
        return _patch_type("InputPatch", self.names["input_struct"], self.input_count)

    def tessellator(self):
        """The hull's domain, partitioning and output topology, in HLSL's names."""
        evaluation = self.other_modes(_EVALUATION)

        def stated(key):
            return self.own.get(key) or evaluation.get(key)

        domain = stated("domain") or self.written_domain()
        if domain not in _LEVEL_COUNTS:
            self.refuse(f"tessellation domain '{domain}' has no HLSL form", "domain")
        partitioning = stated("partitioning") or "integer"
        topology = stated("outputtopology")
        if topology is None:
            if stated("point_mode"):
                topology = "point"
            elif domain == "isoline":
                topology = "line"
            else:
                topology = _WINDINGS[stated("winding") or "ccw"]
        return domain, partitioning, topology

    def written_domain(self):
        return written_domain(
            self.uses(),
            self.count,
            lambda detail: self.refuse(detail, "domain"),
        )

    def input_patch_size(self):
        sizes = {
            literal_int(getattr(variable.var_type, "size", None))
            for variable in self.inputs.values()
        }
        sizes.discard(None)
        if len(sizes) == 1:
            size = sizes.pop()
            if 0 < size < _MAX_PATCH_VERTICES:
                return size
        return self.count

    def check_barrier(self, patch_names):
        """Drop ``barrier()``, refusing a stage that reads a per-patch value when it calls one."""
        barriers = [
            (parent, field, key, node)
            for parent, field, key, node in self.uses()
            if isinstance(node, A.ExpressionStatementNode)
            and isinstance(node.expression, A.FunctionCallNode)
            and call_name(node.expression) == "barrier"
        ]
        if not barriers:
            return
        written = set()
        for _p, _f, _k, node in self.uses():
            if isinstance(node, A.AssignmentNode) and node.operator == "=":
                written.add(id(_root(node.target)))
        for _p, _f, _k, node in self.uses():
            if (
                isinstance(node, A.IdentifierNode)
                and node.name in patch_names
                and id(node) not in written
            ):
                self.refuse(
                    f"the control stage reads the per-patch value '{node.name}' and calls barrier(), so an "
                    "invocation may read what another wrote",
                    "patch-read",
                )
        for parent, field, key, _node in reversed(barriers):
            container = getattr(parent, field)
            if isinstance(container, list) and key is not None:
                del container[key]
            else:
                set_child(parent, field, key, A.BlockNode([]))

    def check_memory_writes(self, interface):
        """Refuse a control stage that writes memory or a module-scope variable.

        The patch-constant function runs the stage's body again for every invocation, so a store, an atomic or a
        write to a module-scope variable would happen twice per invocation, and a private variable one invocation
        writes would leak into the next one's run of the body.
        """
        for function in self.reachable([self.entry]):
            local = function_local_names(function) | {
                parameter.name for parameter in function.parameters or []
            }

            def foreign(node, local=local):
                root = _root(node)
                return (
                    isinstance(root, A.IdentifierNode)
                    and root.name not in local
                    and root.name not in interface
                )

            for _parent, _field, _key, node in slots(function.body):
                target = None
                if isinstance(node, A.AssignmentNode):
                    target = node.target
                elif isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--"):
                    target = node.operand
                if target is not None and foreign(target):
                    self.refuse(
                        f"the control stage writes the module-scope value '{_root(target).name}'",
                        "memory-write",
                    )
                if not isinstance(node, A.FunctionCallNode):
                    continue
                name = call_name(node) or ""
                if name.startswith(_MEMORY_WRITE_PREFIXES) or name in _MEMORY_WRITES:
                    self.refuse(
                        f"the control stage calls '{name}', which writes memory",
                        "memory-write",
                    )
                callee = self.functions.get(name)
                for parameter, argument in zip(
                    getattr(callee, "parameters", None) or [], node.arguments or []
                ):
                    qualifiers = set(getattr(parameter, "qualifiers", None) or [])
                    if qualifiers & {"out", "inout"} and foreign(argument):
                        self.refuse(
                            f"the control stage passes the module-scope value '{_root(argument).name}' to the "
                            f"{'/'.join(sorted(qualifiers & {'out', 'inout'}))} parameter of '{name}'",
                            "memory-write",
                        )

    def rewrite_body(self, helper, replacements):
        body, names = helper.body, self.names
        self.own_indices = invocation_id_copies(body, self.functions)
        # Per-vertex outputs first: their index names gl_InvocationID before that is replaced.
        for parent, field, key, node in list(slots(body)):
            if get_child(parent, field, key) is not node:
                continue
            if isinstance(node, A.MemberAccessNode) and _per_vertex_array(
                node.object_expr, ("gl_out",)
            ):
                self.own_element(node.object_expr)
                member = self.point_members["gl_out"]
            elif _per_vertex_array(node, tuple(self.outputs)):
                self.own_element(node)
                member = self.point_members[node.array_expr.name]
            else:
                continue
            set_child(
                parent,
                field,
                key,
                A.MemberAccessNode(A.IdentifierNode(names["point"]), member),
            )
        remaining = _identifier_names(body) & (set(self.outputs) | {"gl_out"})
        if remaining:
            name = sorted(remaining)[0]
            self.refuse(
                f"the control stage uses the per-vertex output '{name}' other than through "
                f"{name}[gl_InvocationID]",
                "output-element",
            )
        prologue = []
        if "gl_in" in _identifier_names(body):
            source = _patch_member(names["patch"], self.input_sources["gl_in"])
            if rewrite_array_reads(
                helper,
                "gl_in",
                None,
                self.input_count,
                {"gl_Position": source},
                self.refuse,
            ):
                self.refuse(
                    "the control stage uses gl_in other than through gl_in[i].gl_Position",
                    "per-vertex-builtin",
                )
        used = _identifier_names(body)
        for name, variable in self.inputs.items():
            if name in used:
                prologue += rewrite_array_reads(
                    helper,
                    name,
                    variable.var_type.element_type,
                    self.input_count,
                    {None: _patch_member(names["patch"], self.input_sources[name])},
                    self.refuse,
                )
        self.replace_identifiers(body, replacements)
        body.statements[0:0] = prologue

    def own_element(self, access):
        index = access.index_expr
        if not is_invocation_id(index, self.own_indices):
            name = access.array_expr.name
            self.refuse(
                f"the control stage uses an element of '{name}' other than its own, {name}[gl_InvocationID]: "
                "an HLSL control point function sees only the point it returns",
                "output-element",
            )


def _is_void(type_node):
    if type_node is None:
        return True
    return str(getattr(type_node, "name", type_node)) == "void"


def _direction(variable):
    for attribute in getattr(variable, "attributes", None) or []:
        name = str(getattr(attribute, "name", "")).lower()
        if name in ("input", "output"):
            return name
    qualifiers = {str(q).lower() for q in getattr(variable, "qualifiers", None) or []}
    if "in" in qualifiers:
        return "input"
    if "out" in qualifiers:
        return "output"
    return None


def _is_patch(variable):
    names = {
        str(getattr(attribute, "name", "")).lower()
        for attribute in getattr(variable, "attributes", None) or []
    }
    qualifiers = {str(q).lower() for q in getattr(variable, "qualifiers", None) or []}
    return "patch" in names or "patch" in qualifiers


def _is_builtin(variable):
    """GLSL reserves the ``gl_`` names (GLSL 4.60 section 3.7), so only a built-in carries one; a varying has a location."""
    if not str(getattr(variable, "name", "")).startswith("gl_"):
        return False
    return not any(
        str(getattr(attribute, "name", "")).lower() == "location"
        for attribute in getattr(variable, "attributes", None) or []
    )


def _attribute_names(node):
    return {
        str(getattr(attribute, "name", ""))
        for attribute in getattr(node, "attributes", None) or []
    }


def _interface_block_names(struct):
    """Names a GLSL interface block is reached through: its instance, else its members; ``None`` for other structs."""
    if "glsl_interface_block" not in _attribute_names(struct) or _is_per_vertex_block(
        struct
    ):
        return None
    for attribute in getattr(struct, "attributes", None) or []:
        if str(getattr(attribute, "name", "")) == "glsl_interface_instance":
            return {attribute_text(argument) for argument in attribute.arguments or []}
    return {member.name for member in getattr(struct, "members", None) or []}


def _is_per_vertex_block(struct):
    if getattr(struct, "name", None) != "gl_PerVertex":
        return False
    if "glsl_interface_block" not in _attribute_names(struct):
        return False
    names = {member.name for member in getattr(struct, "members", None) or []}
    return names <= _PER_VERTEX_BLOCK_MEMBERS


def _per_vertex_array(node, names):
    return (
        isinstance(node, A.ArrayAccessNode)
        and isinstance(node.array_expr, A.IdentifierNode)
        and node.array_expr.name in names
    )


def _is_length_call(node):
    if not isinstance(node, A.FunctionCallNode) or node.arguments:
        return False
    function = getattr(node, "function", None)
    return (
        isinstance(function, A.MemberAccessNode)
        and function.member == "length"
        and isinstance(function.object_expr, A.IdentifierNode)
    )


def _root(target):
    while isinstance(target, (A.ArrayAccessNode, A.MemberAccessNode)):
        target = (
            target.array_expr
            if isinstance(target, A.ArrayAccessNode)
            else target.object_expr
        )
    return target


def _unique(preferred, taken):
    name, index = preferred, 1
    while name in taken:
        index += 1
        name = f"{preferred}{index}"
    taken.add(name)
    return name


def _member(name, type_node, variable, interpolation):
    attributes = []
    for attribute in getattr(variable, "attributes", None) or []:
        attribute_name = str(getattr(attribute, "name", "")).lower()
        if attribute_name in _DROPPED_ATTRIBUTES:
            continue
        if attribute_name in _INTERPOLATION and not interpolation:
            continue
        attributes.append(
            A.AttributeNode(attribute.name, list(attribute.arguments or []))
        )
    if interpolation:
        present = {str(attribute.name).lower() for attribute in attributes}
        attributes += [
            A.AttributeNode(str(qualifier).lower())
            for qualifier in getattr(variable, "qualifiers", None) or []
            if str(qualifier).lower() in _INTERPOLATION
            and str(qualifier).lower() not in present
        ]
    member = A.StructMemberNode(name, type_node, attributes=attributes)
    member.source_location = getattr(variable, "source_location", None)
    return member


def _builtin_member(name, type_node, builtin):
    return A.StructMemberNode(name, type_node, attributes=[A.AttributeNode(builtin)])


def _patch_type(kind, struct, count):
    return A.NamedType(kind, [A.NamedType(struct), int_literal(count)])


def _patch_member(patch_name, member):
    def source(index):
        return A.MemberAccessNode(
            A.ArrayAccessNode(A.IdentifierNode(patch_name), index), member
        )

    return source


def _member_reader(name, member):
    return lambda: A.MemberAccessNode(A.IdentifierNode(name), member)


def _string_attribute(name, value):
    return A.AttributeNode(name, [A.LiteralNode(value, A.PrimitiveType("string"))])


def _convert(type_node, value):
    name = getattr(type_node, "name", None) or str(type_node)
    return A.FunctionCallNode(A.IdentifierNode(name), [value])


def _return_value(body, name):
    """Return ``name`` from every ``return;`` of ``body`` and at its end."""
    for _p, _f, _k, node in slots(body):
        if isinstance(node, A.ReturnNode) and node.value is None:
            node.value = A.IdentifierNode(name)
    statements = body.statements
    if not statements or not isinstance(statements[-1], A.ReturnNode):
        statements.append(A.ReturnNode(A.IdentifierNode(name)))


def _constant_index(parent, field):
    """The constant index of ``parent[node]`` when ``node`` is the array ``parent`` indexes, else ``None``."""
    if isinstance(parent, A.ArrayAccessNode) and field == "array_expr":
        return literal_int(parent.index_expr)
    return None


def _system_value(name, builtin):
    return A.ParameterNode(
        name, A.PrimitiveType("uint"), attributes=[A.AttributeNode(builtin)]
    )
