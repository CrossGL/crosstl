"""Types of the module- and stage-scope declarations a CrossGL program writes without one.

CrossGL lets a program declare a shader-scope value with ``let`` and no type, ``let v = vec3(1.0, 2.0, 3.0);``. GLSL
declares every global with its type (GLSL 4.60 section 4.3). GLSL output gave such a declaration ``float`` whatever
its initializer, so a vector value was refused as a vector-to-scalar conversion and an initializer that names no
declared value was written out as ``uniform float scale = missing_symbol;``.

:func:`infer_untyped_global_types` gives each such declaration its initializer's type, in declaration order so that an
initializer may read an earlier global, and refuses one whose initializer has no type it can determine, as HLSL and
Metal output do.
"""

from __future__ import annotations

from ..ast import VariableNode
from .builtin_result_types import GLSL_FAMILY, inferred_value_type

__all__ = ["infer_untyped_global_types"]


def _declarations(ast):
    nodes = list(getattr(ast, "global_variables", None) or [])
    for stage in (getattr(ast, "stages", None) or {}).values():
        nodes.extend(getattr(stage, "local_variables", None) or [])
    return [node for node in nodes if isinstance(node, VariableNode)]


def _is_untyped(node):
    return (
        getattr(node, "var_type", None) is None
        and getattr(node, "vtype", None) is None
        and not getattr(node, "is_type_alias", False)
    )


def infer_untyped_global_types(codegen, ast):
    """Give each untyped global of ``ast`` its initializer's type, or refuse it; returns how many were typed."""
    declarations = _declarations(ast)
    if not any(_is_untyped(node) for node in declarations):
        return 0
    saved = codegen.global_variable_types
    known = {}
    typed = 0
    try:
        for node in declarations:
            if not _is_untyped(node):
                type_name = codegen.type_name_string(node.var_type or node.vtype)
                if node.name and type_name:
                    known.setdefault(node.name, type_name)
                continue
            codegen.global_variable_types = dict(known)
            inferred = inferred_value_type(
                codegen, getattr(node, "initial_value", None), GLSL_FAMILY
            )
            if not inferred or inferred in {"void", "auto"}:
                codegen.refuse_lowering(
                    f"global declaration: the type of '{node.name}' is not written and cannot be inferred "
                    "from its initializer"
                )
                continue
            node.var_type = inferred
            node.vtype = inferred
            known.setdefault(node.name, inferred)
            typed += 1
    finally:
        codegen.global_variable_types = saved
    return typed
