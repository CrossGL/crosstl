"""Default varying semantics for the structures an HLSL-form hull or domain entry passes between stages.

A hull entry reads its input control points from an ``InputPatch<T, N>`` and returns one output control point; its
patch-constant function returns the patch data. A domain entry reads the control points from an
``OutputPatch<T, N>`` and the patch data from a structure parameter, and returns its vertex. Each of those
structures is a stage interface, and the hull and domain signatures link by semantic, just as vertex outputs link
with pixel inputs. A member that carries only a CrossGL ``@location(N)``, as the Metal importer writes
``[[attribute(N)]]`` and ``[[user(locnN)]]``, used to keep the bare semantic ``location`` in every structure, so two
members at different locations linked as one. They now take ``TEXCOORD<N>``, the semantic the vertex outputs and
pixel inputs already use for a location.
"""

from __future__ import annotations

from .stage_utils import stage_matches

TESSELLATION_STAGES = ("tessellation_control", "tessellation_evaluation")

PATCH_TYPES = frozenset({"InputPatch", "OutputPatch"})


def _base_type_name(type_name):
    return str(type_name or "").split("<", 1)[0].split("[", 1)[0].strip()


def _parameters(func):
    return getattr(func, "parameters", None) or getattr(func, "params", None) or []


def _return_type_name(codegen, func):
    return codegen.type_name_string(
        getattr(func, "return_type", getattr(func, "vtype", None))
    )


def _program_functions_by_name(ast):
    functions = {}
    for func in getattr(ast, "functions", []) or []:
        if getattr(func, "name", None):
            functions.setdefault(func.name, func)
    for _stage_type, stage in sorted(
        (getattr(ast, "stages", {}) or {}).items(), key=lambda item: str(item[0])
    ):
        for helper in getattr(stage, "local_functions", []) or []:
            if getattr(helper, "name", None):
                functions.setdefault(helper.name, helper)
    return functions


def _entry_struct_type_names(codegen, func):
    names = []
    for parameter in _parameters(func):
        if codegen.hlsl_parameter_type_base(parameter) in PATCH_TYPES:
            names.append(codegen.hlsl_parameter_type_generic_argument(parameter, 0))
        else:
            names.append(
                codegen.type_name_string(
                    getattr(parameter, "param_type", getattr(parameter, "vtype", None))
                )
            )
    names.append(_return_type_name(codegen, func))
    return names


def collect_hlsl_tessellation_struct_names(codegen, ast, target_stage=None):
    """Return the user structures that hull and domain entries and patch-constant functions pass between stages."""
    if not any(stage_matches(target_stage, stage) for stage in TESSELLATION_STAGES):
        return set()

    functions_by_name = None
    type_names = []
    for stage in TESSELLATION_STAGES:
        for func in codegen.hlsl_stage_entry_functions(ast, stage):
            type_names.extend(_entry_struct_type_names(codegen, func))
            if stage != "tessellation_control":
                continue
            patch_function_name = codegen.hlsl_stage_attribute_argument(
                func, "patchconstantfunc"
            )
            if not patch_function_name:
                continue
            if functions_by_name is None:
                functions_by_name = _program_functions_by_name(ast)
            patch_function = functions_by_name.get(patch_function_name)
            if patch_function is not None:
                type_names.append(_return_type_name(codegen, patch_function))

    struct_names = set()
    for type_name in type_names:
        base_type = _base_type_name(type_name)
        if base_type in codegen.structs_by_name:
            struct_names.add(base_type)
    return struct_names


def hlsl_default_tessellation_member_semantics(codegen, struct_node):
    """Map the location-only members of a hull or domain interface structure to ``TEXCOORD<location>``."""
    if (
        getattr(struct_node, "name", None)
        not in codegen.tessellation_entry_struct_names
    ):
        return {}
    return codegen.hlsl_default_location_member_semantics(struct_node)


__all__ = [
    "collect_hlsl_tessellation_struct_names",
    "hlsl_default_tessellation_member_semantics",
]
