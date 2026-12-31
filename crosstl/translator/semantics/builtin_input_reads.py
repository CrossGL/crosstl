"""Stage built-in inputs read by name, passed to the entry point and on to the helpers that read them.

GLSL reads a fragment shader's built-in inputs as global variables: ``gl_FragCoord``, ``gl_FrontFacing``,
``gl_PointCoord``, ``gl_SampleID`` and ``gl_PrimitiveID`` (GLSL 4.60 section 7.1.5), the barycentric coordinates
(``gl_BaryCoordEXT``, ``gl_BaryCoordNoPerspEXT`` and their NV spellings) and ``gl_ShadingRateEXT``, anywhere in the
stage, helpers included, and the CrossGL import keeps those reads. HLSL and MSL have no such globals. A built-in input
is a parameter of the entry point carrying a system-value semantic (``SV_IsFrontFace``, ``SV_SampleIndex``) or an
attribute (``[[front_facing]]``, ``[[sample_id]]``), and a helper sees it only as an argument. The generators bound
only ``gl_FragCoord``, and the Metal one only in the entry point. Every other read was emitted verbatim, as an
undeclared identifier.

:func:`pass_builtin_inputs` rewrites each fragment stage for those targets, in place:

* the entry point takes each built-in input that it or a helper reads as a parameter carrying the built-in
  (``bool cgl_FrontFacing @ gl_FrontFacing``), or reuses a parameter or input-structure member that already
  carries it. ``gl_SampleID``, ``gl_PrimitiveID`` and ``gl_ShadingRateEXT``, which HLSL and MSL deliver as ``uint``,
  arrive in a ``uint``
  parameter and are converted to GLSL's ``int`` once at the start of the entry point;
* each helper that reads one, directly or through the helpers it calls, takes it as a trailing parameter, and every
  call passes it on.

The built-in attributes are then spelled for the target by :mod:`.builtin_values`, which also refuses the ones the
target lacks (WGSL has no point-sprite coordinate; for HLSL :mod:`.point_sprites` makes one). The HLSL generator already threads ``gl_FragCoord`` through
helpers itself, so for HLSL that one is left to it. The Metal generator binds ``gl_FragCoord`` in the entry point
only, so for Metal it is passed here as soon as a helper reads it. WGSL and MSL take the position once, so in a stage
whose input has a member with ``gl_Position`` the one passed is a copy of that member.

The compute and vertex built-in inputs behave the same way. GLSL reads ``gl_GlobalInvocationID``,
``gl_LocalInvocationID``, ``gl_WorkGroupID``, ``gl_LocalInvocationIndex`` and ``gl_NumWorkGroups`` (GLSL 4.60
section 7.1.3), and ``gl_VertexID``, ``gl_InstanceID`` and the draw parameters ``gl_BaseVertex``,
``gl_BaseInstance`` and ``gl_DrawID`` (section 7.1.1), anywhere in the stage. HLSL, MSL, Slang and WGSL (WGSL
section 13.3.1) deliver them only as entry-point parameters. The compute generators, and the Slang and WGSL ones for
every stage, bind the ones the entry point reads itself, so there a built-in is passed here only when a helper reads
it. The HLSL and Metal vertex generators bind only the Vulkan names (``gl_VertexIndex``, ``gl_InstanceIndex``,
``gl_ViewIndex``) and copied an entry point's read of the OpenGL ones verbatim, so for those every read is passed.
All but ``gl_BaseVertex`` (``SV_StartVertexLocation`` is ``int``) arrive as ``uint`` (``SV_VertexID``,
``[[vertex_id]]``, ``@builtin(vertex_index)``, ``SV_StartInstanceLocation``) and are converted to GLSL's ``int`` at
the start of the entry point; a ``uint`` input the entry point already declares for one is converted where it is
read. The generators spell the draw
parameters from the parameter's built-in and refuse the ones a target lacks: HLSL, MSL and WGSL have no draw index,
WGSL has no base vertex or base instance, and HLSL has them only from Shader Model 6.8.

HLSL also passes the subgroup's number, the number of subgroups and the workgroup size to helpers. Each compute entry
supplies the size from its own ``numthreads`` dimensions, including the macros used when the host picks the size.

A fragment shader's ``gl_Layer``, ``gl_ViewportIndex``, ``gl_ViewIndex`` and ``gl_SampleMaskIn`` (GLSL 4.60 section
7.1.5, ``GL_EXT_multiview``) are bound by no generator, so every read of them is passed. They arrive as ``uint``
(``SV_RenderTargetArrayIndex``, ``SV_ViewportArrayIndex``, ``SV_ViewID``, ``SV_Coverage`` and their MSL attributes).
``gl_SampleMaskIn`` is an array of 32-bit words, and these targets deliver one word, so a read of
``gl_SampleMaskIn[0]`` becomes the scalar input and any other read is refused.

A function-form stage entry (``@compute fn probe(...)``, which the CUDA, HIP, OpenCL C and Mojo imports write) has no
stage block: its helpers are the program's other functions, and it is threaded the same way.

SPIR-V and HIP input declare a compute built-in as a stage variable (``uint3 gl_GlobalInvocationID @input
@gl_GlobalInvocationID;``) that module-scope helpers read by name. The generators bind it in the entry point only,
so a helper that reads it takes it as a trailing parameter, and the entry point passes the variable by its own name.

MSL delivers the threadgroup size and the SIMD-group values only as kernel parameters, and WGSL the subgroup values and
(as a local the entry point writes) the workgroup size, so for those targets a helper's read of them is passed as well.

A GLSL vertex or fragment shader's inputs import as one structure parameter of the entry point, which helpers read by
its name, and its outputs as one local structure that helpers write. WGSL output wrote those names in the helper, where
nothing declares them, and Rust output the second one, so there the structures are passed to the helper as well.

For Metal, :mod:`..codegen.metal_builtin_reads` first writes the built-ins MSL reads with a query (``gl_SamplePosition``
becomes ``get_sample_position`` of ``gl_SampleID``, which is then passed here) and refuses the ones MSL lacks.
"""

from __future__ import annotations

import copy

from .. import ast as A
from ..codegen.metal_builtin_reads import lower_metal_builtin_reads
from ..stage_utils import STAGE_QUALIFIER_NAMES, normalize_stage_name
from .builtin_values import BuiltinValueUnsupportedError, glsl_builtin_name
from .declaration_scopes import FreeReads
from .hub_types import call_name
from .rewrite import child_slot_list, child_values, get_child, set_child
from .warp import inline_cuda_warp_helpers
from .wave_lane_inputs import name_wave_lane_inputs

__all__ = [
    "function_stage",
    "pass_builtin_inputs",
    "pass_copied_inputs",
    "stage_entries",
]

_SPIRV_TARGETS = frozenset({"vulkan", "spirv"})
_HLSL_TARGETS = frozenset({"directx", "hlsl", "dx11", "dx12", "d3d11", "d3d12"})
# Targets whose fragment generators bind only gl_FragCoord (HLSL, Metal) or no built-in read by name (the rust-gpu
# output), so every other fragment input is passed here.
_FRAGMENT_BINDING_TARGETS = _HLSL_TARGETS | {"metal", "rust"}
_NAMED_INPUT_TARGETS = _HLSL_TARGETS | {"slang"}
TARGETS = _FRAGMENT_BINDING_TARGETS | {"slang", "wgsl"} | _SPIRV_TARGETS
_FRAGMENT_INPUTS = {
    "gl_FragCoord": "vec4",
    "gl_FrontFacing": "bool",
    "gl_HelperInvocation": "bool",
    "gl_PointCoord": "vec2",
    "gl_SampleID": "int",
    "gl_PrimitiveID": "int",
    # GL_EXT_fragment_shader_barycentric, GL_NV_fragment_shader_barycentric and GL_EXT_fragment_shading_rate.
    "gl_BaryCoordEXT": "vec3",
    "gl_BaryCoordNoPerspEXT": "vec3",
    "gl_BaryCoordNV": "vec3",
    "gl_BaryCoordNoPerspNV": "vec3",
    "gl_ShadingRateEXT": "int",
    # GLSL 4.60 section 7.1.5 (gl_Layer, gl_ViewportIndex) and GL_EXT_multiview (gl_ViewIndex). gl_SampleMaskIn is an
    # array of 32-bit words; HLSL, MSL, Slang and WGSL deliver one word (at most 32 samples), so only word 0 is read.
    "gl_Layer": "int",
    "gl_ViewportIndex": "int",
    "gl_ViewIndex": "int",
    "gl_SampleMaskIn": "int",
}
# No generator binds an entry point's read of these by name, so every read is passed, on every target.
_UNBOUND_FRAGMENT_INPUTS = frozenset(
    {"gl_Layer", "gl_ViewportIndex", "gl_ViewIndex", "gl_SampleMaskIn"}
)
_COMPUTE_INPUTS = {
    "gl_GlobalInvocationID": "uvec3",
    "gl_LocalInvocationID": "uvec3",
    "gl_WorkGroupID": "uvec3",
    "gl_LocalInvocationIndex": "uint",
    "gl_NumWorkGroups": "uvec3",
}
_WORKGROUP_SIZE = "gl_WorkGroupSize"
# MSL delivers the threadgroup size and the SIMD-group values only as kernel parameters too
# (``[[threads_per_threadgroup]]``, ``[[threads_per_simdgroup]]``, ``[[thread_index_in_simdgroup]]``,
# ``[[simdgroup_index_in_threadgroup]]``, ``[[simdgroups_per_threadgroup]]``; MSL 4.0 section 5.2.3.6). The Metal
# generator binds the ones a kernel reads, so a helper's read is passed here. A CUDA ``blockDim`` and a
# cooperative-group ``block.size()`` import as ``gl_WorkGroupSize``.
_METAL_COMPUTE_INPUTS = {
    _WORKGROUP_SIZE: "uvec3",
    "gl_SubgroupSize": "uint",
    "gl_SubgroupInvocationID": "uint",
    "gl_SubgroupID": "uint",
    "gl_NumSubgroups": "uint",
}
_VERTEX_INPUTS = {
    "gl_VertexID": "int",
    "gl_InstanceID": "int",
    "gl_BaseVertex": "int",
    "gl_BaseInstance": "int",
    "gl_DrawID": "int",
}
# Vulkan's names. Every generator binds an entry point's read of these, and Metal and Slang output a helper's as well.
_VULKAN_VERTEX_INPUTS = {"gl_VertexIndex": "int", "gl_InstanceIndex": "int"}
_VULKAN_VERTEX_TARGETS = _HLSL_TARGETS | {"wgsl", "rust"}
_STAGE_INPUTS = {
    "fragment": _FRAGMENT_INPUTS,
    "pixel": _FRAGMENT_INPUTS,
    "compute": _COMPUTE_INPUTS,
    "vertex": _VERTEX_INPUTS,
}
_INPUT_TYPES = {
    **_FRAGMENT_INPUTS,
    **_COMPUTE_INPUTS,
    **_METAL_COMPUTE_INPUTS,
    **_VERTEX_INPUTS,
    **_VULKAN_VERTEX_INPUTS,
}


# WGSL delivers the subgroup values only as entry-point parameters as well (``@builtin(subgroup_size)``,
# ``subgroup_invocation_id``, ``subgroup_id``, ``num_subgroups``; WGSL section 13.3.1.1), and the WGSL generator binds
# the ones the entry point reads. It has no workgroup-size value: the entry point reads ``@gl_WorkGroupSize`` as its
# ``@workgroup_size`` (``codegen.wgsl_workgroup_size_inputs``), and passes that on. A helper's wave operations that read
# the lane number or count read them by name first (:mod:`.wave_lane_inputs`).
_WGSL_COMPUTE_INPUTS = dict(_METAL_COMPUTE_INPUTS)
# HLSL reads the lane count and number with functions in every function. The generator computes the subgroup's number
# and the number of subgroups at the start of the entry point.
_HLSL_COMPUTE_INPUTS = {
    _WORKGROUP_SIZE: "uvec3",
    "gl_SubgroupID": "uint",
    "gl_NumSubgroups": "uint",
}
# A WGSL fragment shader has these two as well, and no other subgroup value.
_WGSL_FRAGMENT_INPUTS = {
    **_FRAGMENT_INPUTS,
    "gl_SubgroupSize": "uint",
    "gl_SubgroupInvocationID": "uint",
}


def _stage_inputs(target, kind):
    if kind == "compute":
        if target in _SPIRV_TARGETS:
            return {_WORKGROUP_SIZE: "uvec3"}
        if target == "metal":
            return {**_COMPUTE_INPUTS, **_METAL_COMPUTE_INPUTS}
        if target == "wgsl":
            return {**_COMPUTE_INPUTS, **_WGSL_COMPUTE_INPUTS}
        if target in _HLSL_TARGETS:
            return {**_COMPUTE_INPUTS, **_HLSL_COMPUTE_INPUTS}
    if kind == "vertex" and target in _VULKAN_VERTEX_TARGETS:
        return {**_VERTEX_INPUTS, **_VULKAN_VERTEX_INPUTS}
    if target == "wgsl" and kind in {"fragment", "pixel"}:
        return _WGSL_FRAGMENT_INPUTS
    return _STAGE_INPUTS.get(kind)


# HLSL SV_SampleIndex, SV_PrimitiveID, SV_VertexID, SV_InstanceID, SV_StartInstanceLocation and SV_ShadingRate,
# Slang SV_DrawIndex, the MSL attributes and the WGSL built-ins for them are uint. SV_StartVertexLocation is int,
# since a base vertex may be negative, and the Metal generator converts an int [[base_vertex]] parameter itself.
_UNSIGNED = frozenset(
    {
        "gl_SampleID",
        "gl_PrimitiveID",
        "gl_VertexID",
        "gl_InstanceID",
        "gl_VertexIndex",
        "gl_InstanceIndex",
        "gl_BaseInstance",
        "gl_DrawID",
        "gl_ShadingRateEXT",
        # SV_RenderTargetArrayIndex, SV_ViewportArrayIndex, SV_ViewID, SV_Coverage and their MSL attributes.
        "gl_Layer",
        "gl_ViewportIndex",
        "gl_ViewIndex",
        "gl_SampleMaskIn",
    }
)


def _stages(program):
    stages = getattr(program, "stages", None) or {}
    return list(stages.values() if isinstance(stages, dict) else stages)


def function_stage(function):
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


def stage_entries(program):
    """``(kind, entry, helpers, stage)`` for each stage block and each function-form stage entry of ``program``."""
    function_entries = []
    module_helpers = []
    for function in getattr(program, "functions", None) or []:
        kind = function_stage(function)
        if kind is not None:
            function_entries.append((kind, function))
        elif getattr(function, "body", None) is not None:
            module_helpers.append(function)

    # Most stages see exactly the same module definitions. Filter declarations
    # once, retaining a separate ordered list for each entry.
    module_ids = {id(helper) for helper in module_helpers}
    entries = []
    for stage in _stages(program):
        entry = getattr(stage, "entry_point", None)
        helpers = (
            [helper for helper in module_helpers if helper is not entry]
            if id(entry) in module_ids
            else module_helpers.copy()
        )
        helpers.extend(
            helper
            for helper in getattr(stage, "local_functions", None) or []
            if helper is not entry and getattr(helper, "body", None) is not None
        )
        entries.append((_stage_kind(stage), entry, helpers, stage))
    for kind, entry in function_entries:
        entries.append((kind, entry, module_helpers.copy(), None))
    return entries


def _type_node(name):
    """The CrossGL type node the parser builds for ``name``: ``uvec3`` is a vector of three ``uint``."""
    for prefix, element in (("uvec", "uint"), ("vec", "float")):
        if name.startswith(prefix) and name[len(prefix) :].isdigit():
            return A.VectorType(A.PrimitiveType(element), int(name[len(prefix) :]))
    return A.PrimitiveType(name)


def _stage_kind(stage):
    value = getattr(stage, "stage", None)
    return str(getattr(value, "value", value) or "").lower()


def _walk(node, seen=None):
    """Collect names in pre-order, visiting a shared node on its first use only."""
    seen = set() if seen is None else seen
    if not isinstance(node, A.ASTNode):
        return
    pending = [node]
    while pending:
        current = pending.pop()
        key = id(current)
        if key in seen:
            continue
        seen.add(key)
        yield current
        children = child_values(current)
        if children:
            children.reverse()
            pending.extend(children)


class _NameIndex:
    """Per function, the names its body declares, the identifiers it reads and the functions it calls.

    Every stage of a module sees the module's helper functions, so asking each of them again for each entry point costs
    entries times module size: :meth:`readers` and :meth:`callers` find the few that matter by name. :meth:`forget`
    drops the functions a rewrite changed.
    """

    def __init__(self, program, entries):
        self.program = program
        self._names = {}
        self._taken = None
        self._functions = {
            id(function): function
            for _, entry, helpers, _ in entries
            for function in [entry, *helpers]
            if function is not None
        }
        # name -> the ids of the functions that read it, and of those that call it. Those of `_stale` are out of date.
        self._readers = {}
        self._callers = {}
        self._stale = dict.fromkeys(self._functions)

    def taken(self):
        """The names in use in the program; :func:`_fresh` adds the ones it makes."""
        if self._taken is None:
            self._taken = _all_names(self.program, self.declared)
        return self._taken

    def _entry(self, function):
        key = id(function)
        entry = self._names.get(key)
        if entry is None or entry[0] is not function:
            declared = {
                getattr(parameter, "name", None)
                for parameter in function.parameters or []
            }
            identifiers, calls = set(), set()
            for node in _walk(getattr(function, "body", None)):
                if isinstance(node, A.IdentifierNode):
                    identifiers.add(node.name)
                elif isinstance(node, A.VariableNode):
                    declared.add(node.name)
                elif isinstance(node, A.ForInNode):
                    declared.add(node.pattern)
                elif isinstance(node, A.FunctionCallNode):
                    calls.add(call_name(node))
            entry = (function, declared, identifiers, calls)
            self._names[key] = entry
        return entry

    def declared(self, function):
        return self._entry(function)[1]

    def reads(self, function, names):
        return self._entry(function)[2] & names

    def free_reads(self, function, names):
        """An input may be visible before or outside a declaration of the same name."""
        used = self.reads(function, names)
        if used and not used.isdisjoint(self.declared(function)):
            return set(FreeReads(function, used).reads)
        return used

    def readers(self, names):
        """The ids of the stages' functions that read one of ``names``."""
        self._refresh()
        return set().union(*(self._readers.get(name, ()) for name in names))

    def callers(self, name):
        """The ids of the stages' functions that call the function ``name``."""
        self._refresh()
        return self._callers.get(name, ())

    def _refresh(self):
        for key in self._stale:
            _, _, identifiers, calls = self._entry(self._functions[key])
            for table, names in (
                (self._readers, identifiers),
                (self._callers, calls),
            ):
                for name in names:
                    table.setdefault(name, set()).add(key)
        self._stale.clear()

    def forget(self, functions):
        for function in functions:
            key = id(function)
            entry = self._names.pop(key, None)
            if key not in self._functions or key in self._stale:
                continue
            for table, names in (
                (self._readers, entry[2]),
                (self._callers, entry[3]),
            ):
                for name in names:
                    table[name].discard(key)
            self._stale[key] = None


def _declared(function):
    names = {
        getattr(parameter, "name", None) for parameter in function.parameters or []
    }
    for node in _walk(getattr(function, "body", None)):
        if isinstance(node, A.VariableNode):
            names.add(node.name)
    return names


def _program_names(program):
    names = set()
    for field in ("global_variables", "constants"):
        for declaration in getattr(program, field, None) or []:
            names.add(declaration.name)
    for stage in _stages(program):
        for variable in getattr(stage, "local_variables", None) or []:
            names.add(variable.name)
    return names


def _all_names(program, declared):
    names = _program_names(program)
    for struct in getattr(program, "structs", None) or []:
        names.add(struct.name)
    for stage in _stages(program):
        functions = list(getattr(stage, "local_functions", None) or [])
        if getattr(stage, "entry_point", None) is not None:
            functions.append(stage.entry_point)
        for function in functions:
            names.add(function.name)
            names |= declared(function)
    for function in getattr(program, "functions", None) or []:
        names.add(function.name)
        names |= declared(function)
    return names


def _builtin_of(node):
    for attribute in getattr(node, "attributes", None) or []:
        name = glsl_builtin_name(attribute)
        if name is not None:
            return name
    return None


def _as_read(builtin, expression, declared_type):
    """``expression``, converted to GLSL's ``int`` when it holds an ``int`` built-in in a ``uint``."""
    if builtin in _UNSIGNED and getattr(declared_type, "name", None) == "uint":
        return A.FunctionCallNode(A.IdentifierNode("int"), [expression])
    return expression


def _existing_source(program, entry, builtin):
    """An expression for ``builtin`` the entry point already receives, or ``None``."""
    structs = {
        struct.name: struct for struct in getattr(program, "structs", None) or []
    }
    for parameter in entry.parameters or []:
        if _builtin_of(parameter) == builtin:
            return _as_read(
                builtin, A.IdentifierNode(parameter.name), parameter.param_type
            )
        struct = structs.get(getattr(parameter.param_type, "name", None))
        for member in getattr(struct, "members", None) or []:
            if _builtin_of(member) == builtin:
                return _as_read(
                    builtin,
                    A.MemberAccessNode(A.IdentifierNode(parameter.name), member.name),
                    member.member_type,
                )
    return None


def _fresh(preferred, taken):
    name, index = preferred, 0
    while name in taken:
        index += 1
        name = f"{preferred}_{index}"
    taken.add(name)
    return name


def _replace_reads(function, replacements):
    """Replace each read of a name in ``replacements`` with a fresh copy of its expression."""

    def visit(node):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if isinstance(child, A.IdentifierNode) and child.name in replacements:
                set_child(node, field, key, _copy(replacements[child.name]))
            elif isinstance(child, A.ASTNode):
                visit(child)

    if getattr(function, "body", None) is not None:
        visit(function.body)


def _copy(expression):
    if isinstance(expression, A.FunctionCallNode):
        return A.FunctionCallNode(
            _copy(expression.function), [_copy(a) for a in expression.arguments]
        )
    if isinstance(expression, A.MemberAccessNode):
        return A.MemberAccessNode(_copy(expression.object_expr), expression.member)
    return A.IdentifierNode(expression.name)


def _entry_structures(structs, entry, program_names, target):
    """The entry point's structures that a GLSL import's helpers use by name: its inputs and its ``output``.

    The other generators pass them to such a helper themselves, and Rust's passes the inputs. ``structs`` are the names
    of the program's structures.
    """
    found = {}
    if target == "wgsl":
        for parameter in entry.parameters or []:
            if getattr(parameter.param_type, "name", None) in structs:
                found[parameter.name] = A.VariableNode(
                    parameter.name, parameter.param_type
                )
    for node in entry.body.statements:
        if (
            isinstance(node, A.VariableNode)
            and getattr(node.var_type, "name", None) in structs
        ):
            found[node.name] = A.VariableNode(
                node.name, node.var_type, qualifiers=["inout"]
            )
    return {name: node for name, node in found.items() if name not in program_names}


def _hidden_inputs(stage, entry, index, excluded):
    """HLSL and Slang ordinarily pass each free input to a helper by name.

    A helper can hide the name it forwards to its callee. Overloads also
    need the same additional arguments even when only one of them reads
    the input. Give those inputs explicit parameters before generation.
    """
    helpers = getattr(stage, "local_functions", None)
    if not helpers:
        return {}
    parameters = {
        p.name: p.param_type
        for p in entry.parameters or []
        if p.name
        and p.name not in excluded
        and not {"out", "inout"} & set(p.qualifiers or [])
    }
    if not parameters:
        return {}
    hidden = set()
    seen = set()
    for helper in helpers:
        if helper is entry or helper.body is None:
            continue
        if helper.name in seen:
            hidden.update(parameters)
            break
        seen.add(helper.name)
        hidden.update(index.declared(helper).intersection(parameters))
    return {name: A.VariableNode(name, parameters[name]) for name in hidden}


def _declared_inputs(stage, inputs):
    """The stage's variables that declare one of its built-in inputs, by name."""
    declared = {}
    for variable in getattr(stage, "local_variables", None) or []:
        attributes = {
            str(getattr(attribute, "name", "") or "").lower()
            for attribute in getattr(variable, "attributes", None) or []
        }
        builtin = _builtin_of(variable)
        if builtin is not None and (builtin in inputs or "input" in attributes):
            declared[variable.name] = variable
    return declared


def _is_word_zero(index):
    value = getattr(index, "value", None)
    if isinstance(index, A.LiteralNode) and not isinstance(value, bool):
        return str(value).lower().rstrip("u") in {"0", "0x0"}
    return False


def _read_sample_mask_word(functions, index, target, program_names):
    """Read ``gl_SampleMaskIn[0]`` as the one coverage word the target delivers; refuse any other use.

    HLSL ``SV_Coverage``, MSL ``[[sample_mask]]``, Slang and WGSL ``@builtin(sample_mask)`` are one ``uint``: no
    target expresses more than 32 samples, so the array has one word.
    """

    def visit(node, function):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if (
                isinstance(child, A.ArrayAccessNode)
                and isinstance(child.array_expr, A.IdentifierNode)
                and child.array_expr.name == "gl_SampleMaskIn"
                and _is_word_zero(child.index_expr)
            ):
                set_child(node, field, key, A.IdentifierNode("gl_SampleMaskIn"))
            elif (
                isinstance(child, A.IdentifierNode) and child.name == "gl_SampleMaskIn"
            ):
                raise BuiltinValueUnsupportedError(
                    f"'{getattr(function, 'name', 'function')}' reads gl_SampleMaskIn other than as "
                    "gl_SampleMaskIn[0]: the target delivers one 32-bit coverage word, so only word 0 has a "
                    "value",
                    target,
                )
            elif isinstance(child, A.ASTNode):
                visit(child, function)

    for function in functions:
        if "gl_SampleMaskIn" in program_names or not index.reads(
            function, {"gl_SampleMaskIn"} - index.declared(function)
        ):
            continue
        visit(function.body, function)


def _position_input(program, entry):
    """The member of a fragment entry's input that carries ``gl_Position``: the value of ``gl_FragCoord``."""
    return _existing_source(program, entry, "gl_Position")


def _passes(target, kind, builtin, helper_reads):
    if builtin == "gl_HelperInvocation":
        # The other languages have a function or a global for it, which every function can read.
        return target == "rust"
    if builtin in _UNBOUND_FRAGMENT_INPUTS:
        return True
    if builtin in _VULKAN_VERTEX_INPUTS:
        return builtin in helper_reads
    if kind == "vertex" and target in _FRAGMENT_BINDING_TARGETS:
        # The HLSL and Metal vertex generators bind none of the OpenGL vertex inputs.
        return True
    if kind not in {"fragment", "pixel"} or target not in _FRAGMENT_BINDING_TARGETS:
        # The generator binds the built-ins the entry point reads; only a helper's read needs a parameter.
        return builtin in helper_reads
    if target in _HLSL_TARGETS and builtin == "gl_FragCoord":
        return False
    if target == "metal" and builtin == "gl_FragCoord":
        return builtin in helper_reads
    return True


_LANE_INPUTS = frozenset({"gl_SubgroupInvocationID", "gl_SubgroupSize"})


def _declares_lane_input(entry):
    """Whether a parameter of ``entry`` is the lane number or count, which WGSL allows once and under one name."""
    return any(
        attribute.name in _LANE_INPUTS
        for parameter in entry.parameters or []
        for attribute in getattr(parameter, "attributes", None) or []
    )


def _metal_kernel_inputs_are_local(entries, index):
    """Metal binds a kernel's own compute inputs. Check shared helpers once per library."""
    if len(entries) < 2:
        return False
    inputs = set(_stage_inputs("metal", "compute"))
    entry_names = set()
    for kind, entry, _helpers, stage in entries:
        if (
            kind != "compute"
            or not isinstance(getattr(entry, "body", None), A.BlockNode)
            or _declared_inputs(stage, inputs)
        ):
            return False
        entry_names.add(entry.name)

    # Overloads of an entry share its reads. Leave those, and any stage
    # with a helper that names a compute input, to the ordinary threading pass.
    helpers = {id(helper): helper for _, _, visible, _ in entries for helper in visible}
    return all(
        helper.name not in entry_names and not index.reads(helper, inputs)
        for helper in helpers.values()
    )


def pass_builtin_inputs(
    program, target, entry_point=None, *, may_use_warps=True
) -> int:
    """Pass the stage built-in inputs ``program`` reads by name as parameters; returns the stages changed.

    The device functions that use CUDA warp intrinsics are expanded into the compute entries that call them first,
    so their built-in reads become the entry's own. ``entry_point`` names the entry a translation selects.
    Only a program whose words exclude every warp intrinsic can skip the helper scan.
    """
    target = str(target or "").lower()
    lower_metal_builtin_reads(program, target)
    if may_use_warps:
        inline_cuda_warp_helpers(program, target, entry_point)
    if target not in TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    program_names = _program_names(program)
    entries = stage_entries(program)
    index = _NameIndex(program, entries)
    # id(helper) -> {built-in: parameter} for the helpers an earlier stage threaded. A module-scope helper is shared
    # by every stage, so a later stage that reads the same built-in passes it to the parameter already there.
    threaded = {}
    changed = 0
    lanes_named = set()
    structs = {struct.name for struct in getattr(program, "structs", None) or []}
    if target == "metal" and _metal_kernel_inputs_are_local(entries, index):
        return 0
    if target in _SPIRV_TARGETS:
        # One BuiltIn WorkgroupSize would override all of the module's LocalSize modes.
        # An entry of a mixed-size module can instead pass its own size to shared code.
        if len(entries) < 2 or _WORKGROUP_SIZE in program_names:
            return 0
        configs = []
        for kind, entry, _, stage in entries:
            if kind != "compute" or entry is None:
                return 0
            configs.append(getattr(stage or entry, "execution_config", None) or {})
        if all(config == configs[0] for config in configs[1:]):
            return 0
        if any(_WORKGROUP_SIZE in index.declared(entry) for _, entry, _, _ in entries):
            return 0
    for kind, entry, helpers, stage in entries:
        inputs = _stage_inputs(target, kind)
        if inputs is None or not isinstance(getattr(entry, "body", None), A.BlockNode):
            continue
        if target == "wgsl" and kind in {"compute", "fragment", "pixel"}:
            for function in helpers:
                if id(function) not in lanes_named:
                    lanes_named.add(id(function))
                    if name_wave_lane_inputs(function):
                        index.forget([function])
            # An entry point that hands an input to a helper reads it by the same name.
            if (
                _declares_lane_input(entry)
                or any(
                    index.reads(helper, _LANE_INPUTS)
                    or _LANE_INPUTS & set(threaded.get(id(helper), ()))
                    for helper in helpers
                )
            ) and name_wave_lane_inputs(entry):
                index.forget([entry])
        candidates = set(inputs) - program_names
        if "gl_SampleMaskIn" in candidates:
            _read_sample_mask_word([entry, *helpers], index, target, program_names)
        # gather_stage_interface_variables turns a vertex or fragment stage's declared inputs into parameters.
        declared_inputs = (
            _declared_inputs(stage, inputs)
            if kind == "compute" and target not in _SPIRV_TARGETS
            else {}
        )
        if target in {"wgsl", "rust"}:
            declared_inputs.update(
                _entry_structures(structs, entry, program_names, target)
            )
        elif (
            target in _NAMED_INPUT_TARGETS
            and helpers
            and kind in {"vertex", "fragment", "pixel"}
        ):
            declared_inputs.update(
                _hidden_inputs(stage, entry, index, program_names | candidates)
            )
        # Of a library's many functions few read an input, and the others have no part in what follows.
        readers = index.readers(candidates | set(declared_inputs)) | set(threaded)
        reading = [helper for helper in helpers if id(helper) in readers]
        # A call names its function only, so the overloads of one name take the inputs that any of them reads.
        direct = {}
        for function in [entry, *reading]:
            direct.setdefault(function.name, set()).update(
                index.reads(function, candidates - index.declared(function)),
                set(threaded.get(id(function), ())) & candidates,
            )
        helper_reads = set()
        if direct[entry.name] and any(helper.name == entry.name for helper in helpers):
            helper_reads |= direct[entry.name]
        for helper in reading:
            helper_reads |= direct[helper.name]
        builtins = sorted(
            builtin
            for builtin in set().union(*direct.values())
            if _passes(target, kind, builtin, helper_reads)
            or (
                # WGSL takes the position once. The Metal generator reads the member itself.
                builtin == "gl_FragCoord"
                and target == "wgsl"
                and _position_input(program, entry) is not None
            )
        )
        # With -fvk-support-nonzero-base-vertex, DXC shares the base input
        # with SV_VertexID. Declaring the signed base first makes DXC load
        # a uint through an int pointer in the generated SPIR-V.
        if (
            target in _HLSL_TARGETS
            and "gl_VertexID" in builtins
            and "gl_BaseVertex" in builtins
        ):
            builtins.remove("gl_BaseVertex")
            builtins.append("gl_BaseVertex")
        # A stage input the stage declares (``uint3 gl_GlobalInvocationID @input @gl_GlobalInvocationID;``) is bound
        # by the generator in the entry point only, so a helper that reads it takes it as a parameter.
        for helper in reading:
            direct[helper.name] |= index.free_reads(helper, set(declared_inputs)) | (
                set(threaded.get(id(helper), ())) & set(declared_inputs)
            )
        declared = sorted(
            set().union(*(direct[helper.name] for helper in reading))
            & set(declared_inputs)
        )
        if not builtins and not declared:
            continue
        rewritten = _thread(
            program,
            entry,
            helpers,
            direct,
            (builtins, {name: declared_inputs[name] for name in declared}),
            index,
            threaded,
            target,
        )
        # Threading adds parameters and replaces reads, so later stages see these functions afresh.
        index.forget(rewritten)
        changed += 1
    return changed


def bind_raw_entry_inputs(program, target):
    """Give a freshly parsed program the same hidden inputs as the semantic pass.

    HLSL and Slang generators also accept a tree directly. Only copy a caller's
    tree if a helper reads an entry input that cannot be forwarded by name.
    Copy the entry references with the tree so each value stays in its stage.
    """
    if not isinstance(program, A.ShaderNode) or "rule_carrying" in program.annotations:
        return program
    if not any(
        getattr(stage, "local_functions", None)
        and getattr(getattr(stage, "entry_point", None), "parameters", None)
        and _stage_kind(stage) in {"vertex", "fragment", "pixel"}
        for stage in _stages(program)
    ):
        return program
    entries = stage_entries(program)
    index = _NameIndex(program, entries)
    excluded = _program_names(program)
    captured = []
    for kind, entry, helpers, stage in entries:
        if entry is None or kind not in {"vertex", "fragment", "pixel"}:
            continue
        inputs = _hidden_inputs(
            stage, entry, index, excluded | set(_stage_inputs(target, kind))
        )
        if inputs and any(
            index.free_reads(helper, inputs.keys()) for helper in helpers
        ):
            captured.extend(
                (entry, name, variable.var_type) for name, variable in inputs.items()
            )
    if captured:
        program, captured = copy.deepcopy((program, captured))
        pass_copied_inputs(program, target, captured)
    return program


def pass_copied_inputs(program, target, copied) -> None:
    """Pass the stage inputs that entry points hold in locals to the helpers that read them by name.

    ``copied`` lists them as ``(entry point, name, type)``. A generator passes an entry point's parameters to such a
    helper itself, but not its locals. WGSL and Rust get theirs from :func:`pass_builtin_inputs`.
    """
    if not copied or target in {"wgsl", "rust"}:
        return
    program_names = _program_names(program)
    entries = stage_entries(program)
    index = _NameIndex(program, entries)
    threaded = {}
    for _kind, entry, helpers, _stage in entries:
        inputs = {
            name: A.VariableNode(name, declared)
            for function, name, declared in copied
            if function is entry and name not in program_names
        }
        direct = {}
        for helper in helpers if inputs else ():
            direct.setdefault(helper.name, set()).update(
                index.free_reads(helper, set(inputs)),
                set(threaded.get(id(helper), ())) & set(inputs),
            )
        read = sorted(set().union(*direct.values()))
        if read:
            declared = {name: inputs[name] for name in read}
            index.forget(
                _thread(
                    program,
                    entry,
                    helpers,
                    direct,
                    ([], declared),
                    index,
                    threaded,
                    target,
                )
            )


def _thread(program, entry, helpers, direct, inputs, index, threaded, target):
    """Pass ``inputs``, the built-ins and the declared stage inputs ``(builtins, {name: variable})``, as parameters.

    Returns the functions it changed.
    """
    builtins, declared = inputs
    taken = index.taken()
    hlsl_size_input = _WORKGROUP_SIZE if target in _HLSL_TARGETS else None
    earlier = set(threaded)
    sources, conversions = {}, []
    for builtin in builtins:
        if target in _SPIRV_TARGETS:
            # The generator already resolves a direct size read in this entry's scope.
            sources[builtin] = A.IdentifierNode(builtin)
            continue
        # An explicit workgroup-size parameter may hold only the x component.
        existing = (
            None
            if builtin == hlsl_size_input
            else _existing_source(program, entry, builtin)
        )
        if existing is not None:
            sources[builtin] = existing
            continue
        name = _fresh(f"cgl_{builtin[3:]}", taken)
        type_node = _type_node(_INPUT_TYPES[builtin])
        attribute = [A.AttributeNode(builtin)]
        position = (
            _position_input(program, entry) if builtin == "gl_FragCoord" else None
        )
        if position is not None:
            # A copy, because the entry point may write to its input.
            conversions.append(
                A.VariableNode(name=name, var_type=type_node, initial_value=position)
            )
        elif builtin in _UNSIGNED:
            raw = _fresh(f"{name}_bits", taken)
            entry.parameters = list(entry.parameters or []) + [
                A.ParameterNode(raw, A.PrimitiveType("uint"), attributes=attribute)
            ]
            conversions.append(
                A.VariableNode(
                    name=name,
                    var_type=type_node,
                    initial_value=A.FunctionCallNode(
                        A.IdentifierNode("int"), [A.IdentifierNode(raw)]
                    ),
                )
            )
        else:
            entry.parameters = list(entry.parameters or []) + [
                A.ParameterNode(name, type_node, attributes=attribute)
            ]
        sources[builtin] = A.IdentifierNode(name)
    entry.body.statements[0:0] = conversions
    types = {builtin: _type_node(_INPUT_TYPES[builtin]) for builtin in builtins}
    prefixes = {builtin: f"cgl_{builtin[3:]}" for builtin in builtins}
    for name, variable in declared.items():
        # The generator binds the declared input in the entry point, which passes it on by name.
        sources[name] = A.IdentifierNode(name)
        types[name] = variable.var_type
        prefixes[name] = f"cgl_{name[3:] if name.startswith('gl_') else name}"
    keys = [*builtins, *declared]
    # Keep entry-point size reads as compile-time expressions in HLSL.
    local_sources = {
        builtin: sources[builtin] for builtin in builtins if builtin != hlsl_size_input
    }

    # The built-ins each helper needs: the ones it reads, and the ones the helpers it calls need.
    visible = {id(helper): helper.name for helper in helpers}
    needs = {
        name: direct[name] & set(keys) for name in set(visible.values()) & set(direct)
    }
    pending = [name for name in sorted(needs) if needs[name]]
    while pending:
        callee = pending.pop()
        for key in index.callers(callee):
            caller = visible.get(key)
            if caller is not None and not needs[callee] <= needs.get(caller, set()):
                needs[caller] = needs.get(caller, set()) | needs[callee]
                pending.append(caller)
    helpers = [helper for helper in helpers if needs.get(helper.name)]

    parameter_names = {}
    for helper in helpers:
        if id(helper) in earlier:
            parameter_names[id(helper)] = threaded[id(helper)]
            continue
        names = {}
        for key in keys:
            if key in needs[helper.name]:
                names[key] = _fresh(prefixes[key], taken)
                helper.parameters = list(helper.parameters or []) + [
                    A.ParameterNode(
                        names[key],
                        copy.deepcopy(types[key]),
                        qualifiers=list(getattr(declared.get(key), "qualifiers", ())),
                    )
                ]
        parameter_names[id(helper)] = names
        if names:
            threaded[id(helper)] = names

    rewritten = [entry]
    for function in [entry, *helpers]:
        if id(function) in earlier:
            # An earlier stage already passes the built-ins through this helper's body and calls.
            continue
        if function is entry:
            # The entry point reads a declared stage input by its own name, which the generator binds.
            local, replaced = sources, local_sources
        else:
            local = {
                key: A.IdentifierNode(name)
                for key, name in parameter_names[id(function)].items()
            }
            if not local:
                # It reads none of the inputs, and calls no function that takes one.
                continue
            replaced = local
            rewritten.append(function)
        for call in [
            node
            for node in _walk(function.body)
            if isinstance(node, A.FunctionCallNode)
        ]:
            needed = needs.get(call_name(call))
            if needed:
                arguments = list(call.arguments or []) + [
                    _copy(local[key]) for key in keys if key in needed
                ]
                # ``args`` aliases ``arguments`` on call nodes.
                call.arguments = call.args = arguments
        # A helper can forward an input without reading it. An argument or a local
        # of the same name still refers to that declaration, even in an overload.
        if function is not entry and not index.declared(function).isdisjoint(replaced):
            for name, reads in FreeReads(function, replaced).reads.items():
                for read in reads:
                    read.name = replaced[name].name
        else:
            _replace_reads(function, replaced)
    return rewritten
