"""Metal output: CrossGL ``gl_`` built-ins named in function bodies that MSL spells as a query or cannot express.

GLSL reads its built-in variables by name anywhere in a stage (GLSL 4.60 section 7.1), and CrossGL keeps those reads.
MSL has no such variables: a built-in input is an entry-point parameter with an attribute (Metal Shading Language
Specification, section 5.2.3) or the result of a function. :mod:`..semantics.builtin_input_reads` passes the inputs
that have an attribute to the entry point and its helpers. The Metal generator copied every other name verbatim, so
``float2 p = gl_SamplePosition;`` or ``outp[i] = gl_SMIDNV;`` reached the Metal compiler as an undeclared identifier.

:func:`lower_metal_builtin_reads` runs before that pass, for the Metal target only, and rewrites each such name that a
function names and the program does not declare:

* ``gl_SamplePosition``, the current sample's position in the pixel, becomes ``get_sample_position(uint(gl_SampleID))``
  (MSL section 6.13, "Fragment Functions": ``get_sample_position`` returns the position of a sample index in
  ``[0, 1]``). The pass that follows then passes ``gl_SampleID`` as a ``[[sample_id]]`` parameter, which makes the
  fragment function run per sample, as a static read of ``gl_SamplePosition`` does in GLSL (section 7.1.5).
* ``gl_NumSamples`` becomes ``int(get_num_samples())`` in functions only fragment entry points call. MSL declares
  ``get_num_samples`` for fragment functions only (the Metal compiler rejects a kernel that calls it), so a read in a
  function another stage calls is refused.
* the aliases ``gl_IsFrontFace``, ``gl_BaseVertexARB``, ``gl_BaseInstanceARB`` and ``gl_DrawIDARB`` take the names
  the rest of the pipeline reads (``gl_FrontFacing``, ``gl_BaseVertex``, ``gl_BaseInstance``, ``gl_DrawID``).

The names below have no Metal equivalent and are refused with
:class:`~crosstl.translator.semantics.builtin_values.BuiltinValueUnsupportedError` wherever a function names them:

* the GL_NV_shader_sm_builtins identifiers of the GPU core and warp slot (``gl_SMIDNV``, ``gl_WarpIDNV``,
  ``gl_SMCountNV``, ``gl_WarpsPerSMNV``) and the device-group index ``gl_DeviceIndex``;
* the fragment inputs of conservative rasterization (``gl_FullyCoveredEXT``) and fragment density
  (``gl_FragInvocationCountEXT``), and GL_AMD_shader_explicit_vertex_parameter's two-weight and pull-model
  barycentrics (``gl_BaryCoordSmoothAMD`` and the others), which MSL's three-weight ``[[barycentric_coord]]`` does
  not give in AMD's parameterization;
* the NV viewport-mask and per-view outputs and the per-primitive shading rate ``gl_PrimitiveShadingRateEXT``.

In functions a fragment entry point calls, ``gl_ClipDistance`` and ``gl_CullDistance`` (MSL fragment functions take
no ``[[clip_distance]]`` input) and the quad-group indices ``gl_QuadGroupID`` (``[[quadgroup_index_in_threadgroup]]``
is a kernel attribute) and ``gl_QuadGroupInvocationID`` (passed only to kernels) are refused too. The program is
rewritten in place; a name the program declares as a variable or parameter is left alone.
"""

from __future__ import annotations

from .. import ast as A
from ..semantics.builtin_values import BuiltinValueUnsupportedError
from ..semantics.hub_types import call_name
from ..semantics.rewrite import child_slots, get_child, set_child
from ..stage_utils import STAGE_QUALIFIER_NAMES, normalize_stage_name

__all__ = ["lower_metal_builtin_reads"]

_ALIASES = {
    "gl_IsFrontFace": "gl_FrontFacing",
    "gl_BaseVertexARB": "gl_BaseVertex",
    "gl_BaseInstanceARB": "gl_BaseInstance",
    "gl_DrawIDARB": "gl_DrawID",
}
_FRAGMENT = frozenset({"fragment", "pixel"})
_SAMPLE_POSITION = "gl_SamplePosition"
_NUM_SAMPLES = "gl_NumSamples"

_SM_REASON = (
    "GL_NV_shader_sm_builtins numbers the GPU's cores and warp slots, and MSL exposes no core, warp-slot or "
    "core-count value"
)
_PER_VIEW_REASON = (
    "MSL has no viewport mask or per-view output; Metal renders several views with vertex amplification "
    "([[amplification_id]]) instead"
)
_AMD_BARY_REASON = (
    "GL_AMD_shader_explicit_vertex_parameter gives two of the three barycentric weights (or the pull-model 1/w "
    "terms) in AMD's vertex parameterization, which MSL's [[barycentric_coord]] does not give"
)
# Names no Metal function can read or write, with the reason.
_UNSUPPORTED = {
    "gl_SMIDNV": _SM_REASON,
    "gl_WarpIDNV": _SM_REASON,
    "gl_SMCountNV": _SM_REASON,
    "gl_WarpsPerSMNV": _SM_REASON,
    "gl_DeviceIndex": (
        "Metal has no device groups: each MTLDevice runs its own command buffers, and a shader has no device index"
    ),
    "gl_FullyCoveredEXT": (
        "MSL has no input telling a fragment function that the primitive covers its whole pixel"
    ),
    "gl_FragInvocationCountEXT": (
        "MSL has no fragment-density invocation count; Metal varies the shading rate with host rasterization rate maps"
    ),
    "gl_PrimitiveShadingRateEXT": (
        "MSL has no per-primitive shading rate; Metal varies the shading rate with host rasterization rate maps"
    ),
    "gl_LayerPerViewNV": _PER_VIEW_REASON,
    "gl_ViewportMaskNV": _PER_VIEW_REASON,
    "gl_SecondaryViewportMaskNV": _PER_VIEW_REASON,
    "gl_ViewportMaskPerViewNV": _PER_VIEW_REASON,
    **{
        f"gl_BaryCoord{suffix}AMD": _AMD_BARY_REASON
        for suffix in (
            "NoPersp",
            "NoPerspCentroid",
            "NoPerspSample",
            "Smooth",
            "SmoothCentroid",
            "SmoothSample",
            "PullModel",
        )
    },
}
# Names a function that a fragment entry point calls cannot read, with the reason.
_UNSUPPORTED_IN_FRAGMENT = {
    "gl_ClipDistance": "MSL fragment functions take no [[clip_distance]] input",
    "gl_CullDistance": "MSL fragment functions take no cull-distance input",
    "gl_QuadGroupID": (
        "[[quadgroup_index_in_threadgroup]] is a kernel attribute, which MSL refuses on fragment function inputs"
    ),
    "gl_QuadGroupInvocationID": (
        "CrossTL passes [[thread_index_in_quadgroup]] to kernels only, not to fragment functions"
    ),
}

_HANDLED = frozenset(
    {
        *_ALIASES,
        *_UNSUPPORTED,
        *_UNSUPPORTED_IN_FRAGMENT,
        _SAMPLE_POSITION,
        _NUM_SAMPLES,
    }
)


def _call(name, *arguments):
    return A.FunctionCallNode(A.IdentifierNode(name), list(arguments))


def _stage_kind(stage):
    value = getattr(stage, "stage", None)
    return str(getattr(value, "value", value) or "").lower()


def _function_stage(function):
    """The stage a function-form entry (``@compute fn``) names, or ``None`` for any other function."""
    names = list(getattr(function, "qualifiers", None) or [])[:1] + [
        getattr(attribute, "name", attribute)
        for attribute in getattr(function, "attributes", None) or []
    ]
    for name in names:
        stage = normalize_stage_name(name)
        if stage in STAGE_QUALIFIER_NAMES:
            return stage
    return None


def _walk(node):
    """Every AST node under ``node``, each once, in source order."""
    seen = set()
    stack = [node]
    while stack:
        current = stack.pop()
        if not isinstance(current, A.ASTNode) or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        stack.extend(
            reversed(
                [get_child(current, field, key) for field, key in child_slots(current)]
            )
        )


def _bodies(program):
    """Every function of ``program`` that has a body: module functions, then each stage's entry and helpers."""
    stages = getattr(program, "stages", None) or {}
    functions = list(getattr(program, "functions", None) or [])
    for stage in stages.values() if isinstance(stages, dict) else stages:
        functions.append(getattr(stage, "entry_point", None))
        functions.extend(getattr(stage, "local_functions", None) or [])
    return [
        function
        for function in functions
        if function is not None and getattr(function, "body", None) is not None
    ]


def _functions(program):
    """``(function, kinds)`` for every function with a body; ``kinds`` holds the stages whose entry points reach it."""
    stages = getattr(program, "stages", None) or {}
    stages = list(stages.values() if isinstance(stages, dict) else stages)
    module = [
        function
        for function in getattr(program, "functions", None) or []
        if getattr(function, "body", None) is not None
    ]
    groups = []
    for stage in stages:
        entry = getattr(stage, "entry_point", None)
        local = [
            function
            for function in getattr(stage, "local_functions", None) or []
            if getattr(function, "body", None) is not None
        ]
        groups.append((_stage_kind(stage), entry, local))
    for function in module:
        kind = _function_stage(function)
        if kind is not None:
            groups.append((kind, function, []))
    kinds = {}
    ordered = []

    def note(function, kind):
        if id(function) not in kinds:
            kinds[id(function)] = set()
            ordered.append(function)
        if kind:
            kinds[id(function)].add(kind)

    calls = {}

    def callees(function):
        # Each body is walked once, however many entry points reach the function.
        if id(function) not in calls:
            calls[id(function)] = {
                call_name(node)
                for node in _walk(function.body)
                if isinstance(node, A.FunctionCallNode)
            }
        return calls[id(function)]

    for kind, entry, local in groups:
        by_name = {}
        for function in [*local, *module]:
            by_name.setdefault(function.name, []).append(function)
        for function in local:
            note(function, kind)
        if entry is None or getattr(entry, "body", None) is None:
            continue
        pending = [entry]
        reached = {id(entry)}
        while pending:
            function = pending.pop()
            note(function, kind)
            for name in sorted(callees(function)):
                for callee in by_name.get(name, ()):
                    if id(callee) not in reached:
                        reached.add(id(callee))
                        pending.append(callee)
    for function in module:
        note(function, None)
    return [(function, kinds[id(function)]) for function in ordered]


def _declared(program, function):
    names = {
        getattr(variable, "name", None)
        for variable in getattr(program, "global_variables", None) or []
    }
    stages = getattr(program, "stages", None) or {}
    for stage in stages.values() if isinstance(stages, dict) else stages:
        names.update(
            getattr(variable, "name", None)
            for variable in getattr(stage, "local_variables", None) or []
        )
    names.update(
        getattr(parameter, "name", None)
        for parameter in getattr(function, "parameters", None) or []
    )
    names.update(
        node.name for node in _walk(function.body) if isinstance(node, A.VariableNode)
    )
    return names


def _identifier_slots(function):
    """``(parent, field, key, name)`` for every identifier of a handled built-in in ``function``'s body, in order."""
    for node in _walk(function.body):
        for field, key in child_slots(node):
            child = get_child(node, field, key)
            if (
                isinstance(child, A.IdentifierNode)
                and child.name in _HANDLED
                and not (isinstance(node, A.FunctionCallNode) and field == "function")
            ):
                yield node, field, key, child.name


def _refuse(name, function, reason):
    raise BuiltinValueUnsupportedError(
        f"Metal cannot express the built-in {name}, which function '{function.name}' names: {reason}",
        "metal",
    )


def _replacement(name, function, kinds, parent, field):
    """The node that stands for ``name`` in ``function``, or ``None`` to keep it; refuses a name Metal lacks."""
    if name in _ALIASES:
        return A.IdentifierNode(_ALIASES[name])
    if name in _UNSUPPORTED:
        _refuse(name, function, _UNSUPPORTED[name])
    if name in _UNSUPPORTED_IN_FRAGMENT and kinds & _FRAGMENT:
        _refuse(name, function, _UNSUPPORTED_IN_FRAGMENT[name])
    if name not in (_SAMPLE_POSITION, _NUM_SAMPLES):
        return None
    if isinstance(parent, A.AssignmentNode) and field == "target":
        _refuse(name, function, "the built-in is read-only")
    if not kinds or not kinds <= _FRAGMENT:
        stages = ", ".join(sorted(kinds)) or "no stage's entry point"
        _refuse(
            name,
            function,
            f"MSL reads it with a fragment-function query, and the function is called by {stages}",
        )
    if name == _NUM_SAMPLES:
        return _call("int", _call("get_num_samples"))
    return _call("get_sample_position", _call("uint", A.IdentifierNode("gl_SampleID")))


def lower_metal_builtin_reads(program, target) -> int:
    """Rewrite or refuse the ``gl_`` built-ins Metal has no parameter for (module docstring); returns the rewrites."""
    if str(target or "").lower() != "metal" or not isinstance(program, A.ShaderNode):
        return 0
    slots = {
        id(function): list(_identifier_slots(function)) for function in _bodies(program)
    }
    if not any(slots.values()):
        return 0
    rewrites = 0
    for function, kinds in _functions(program):
        if not slots.get(id(function)):
            continue
        declared = _declared(program, function)
        for parent, field, key, name in slots[id(function)]:
            if name in declared:
                continue
            replacement = _replacement(name, function, kinds, parent, field)
            if replacement is not None:
                set_child(parent, field, key, replacement)
                rewrites += 1
    return rewrites
