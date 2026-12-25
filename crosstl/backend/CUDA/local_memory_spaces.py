"""``__constant__``, ``__device__`` and ``__managed__`` on CUDA and HIP local variables.

CUDA and HIP allow these memory spaces only on variables with static storage: at namespace scope, or in a function
body with ``static`` or as a block-scope ``extern`` declaration. A function-body variable with automatic storage and
one of them is not valid CUDA or HIP; clang rejects it with ``__constant__, __device__, and __managed__ are not
allowed on non-static local variables``. The importers used to read it as a resource declaration inside the function,
which Metal output turned into an uninitialized local array.

A ``static __constant__`` local without an initializer is zero-initialized, and device code cannot write it, so the
importers declare it as a function-scope constant of :func:`crossgl_zero_value`.

A block-scope ``extern`` declaration defines nothing: it names the namespace-scope variable ([basic.link]/6). CrossGL
has no such redeclaration, so :func:`drop_block_scope_externs` removes it and the body reads the module variable.
"""

from __future__ import annotations

import re

from ...translator.diagnostics import CODE_PREFIX, TranslationDiagnostic
from ..common_ast import (
    ASTNode,
    FunctionNode,
    IfNode,
    RangeForNode,
    SwitchNode,
    VariableNode,
)

__all__ = [
    "LocalMemorySpaceError",
    "crossgl_zero_value",
    "drop_block_scope_externs",
    "refuse_local_memory_space",
]

STATIC_STORAGE_MEMORY_SPACES = ("__constant__", "__device__", "__managed__")


class LocalMemorySpaceError(TranslationDiagnostic):
    """A CUDA or HIP local variable with automatic storage in the ``__constant__``, ``__device__`` or ``__managed__`` space."""

    code = f"{CODE_PREFIX}local-memory-space-invalid"


def refuse_local_memory_space(qualifiers, name):
    """Refuse the function-body declaration of ``name`` when ``qualifiers`` give it automatic storage in a memory
    space that needs static storage."""
    spaces = [space for space in STATIC_STORAGE_MEMORY_SPACES if space in qualifiers]
    if spaces and "static" not in qualifiers and "extern" not in qualifiers:
        raise LocalMemorySpaceError(
            f"local variable '{name}' is declared {' '.join(spaces)}: __constant__, __device__ and __managed__ "
            "are not allowed on non-static local variables; declare it at namespace scope"
        )


def _is_static_storage_variable(node):
    return isinstance(node, VariableNode) and any(
        space in node.qualifiers for space in STATIC_STORAGE_MEMORY_SPACES
    )


def drop_block_scope_externs(program, language, refuse):
    """Remove, in place, the ``extern`` declarations of namespace-scope ``__constant__``, ``__device__`` and
    ``__managed__`` variables from the function bodies of ``program``.

    ``refuse(reason)`` records a declaration that names no such variable of the program, and one inside the scope of
    a local variable or parameter of the same name, which would capture the uses that name the module variable.
    """
    # The CUDA program node lists its globals, functions and kernels apart; the HIP one keeps them as statements.
    items = [
        item
        for attribute in ("global_variables", "functions", "kernels", "statements")
        for item in getattr(program, attribute, None) or []
    ]
    module_names = {item.name for item in items if _is_static_storage_variable(item)}
    # A switch reaches each case, and a case its statements, through more than one attribute.
    visited = set()

    def refused(node, local_names):
        """Whether CrossGL cannot express the declaration ``node``, after recording why."""
        if node.name not in module_names:
            refuse(
                f"{language} extern declaration of '{node.name}' in a function body names no namespace-scope "
                "variable of the program"
            )
            return True
        if node.name in local_names:
            refuse(
                f"{language} extern declaration of '{node.name}' in a function body names a namespace-scope "
                "variable that a local variable or parameter hides"
            )
            return True
        return False

    def drop(node, local_names):
        """Drop the declarations under ``node``, adding the names it declares to ``local_names``."""
        if not isinstance(node, (list, ASTNode)) or id(node) in visited:
            return
        visited.add(id(node))
        if isinstance(node, list):
            # A list in a list is one statement that declares several names, in the scope of the outer list.
            kept = []
            for item in node:
                if _is_static_storage_variable(item) and "extern" in item.qualifiers:
                    # A refused declaration stays, so that converting the same tree again refuses it again.
                    if refused(item, local_names):
                        kept.append(item)
                else:
                    drop(item, local_names)
                    kept.append(item)
            node[:] = kept
            return
        scope = set(local_names)
        if isinstance(node, RangeForNode):
            scope.add(node.name)
        elif isinstance(node, IfNode):
            # A name the condition declares is in scope in both branches.
            drop(node.condition, scope)
        elif isinstance(node, SwitchNode):
            # The labels of a switch share the scope of its body, in source order.
            for case in getattr(node, "ordered_cases", node.cases):
                drop(case.body, scope)
        for attribute, value in vars(node).items():
            # A loop's init declares names for the whole loop; any other list is a scope of its own.
            drop(value, scope if attribute == "init" else set(scope))
        if isinstance(node, VariableNode):
            local_names.add(node.name)

    for function in items:
        if isinstance(function, FunctionNode):
            drop(
                function.body,
                {
                    param["name"] if isinstance(param, dict) else param.name
                    for param in function.params or []
                },
            )


def crossgl_zero_value(var_type):
    """Zero value for a CrossGL type, for zero-initialized constants.

    Scalars map to their literal zero, vectors and matrices to a constructor of scalar zeros, and fixed-size arrays
    with a literal extent to a brace list of element zeros. Anything else (a non-literal extent, a struct) falls back
    to ``{}``, which still value-initializes instead of leaving the storage uninitialized.
    """
    var_type = var_type.strip()
    if var_type in {"f16", "f32", "f64"}:
        return "0.0"
    if var_type.startswith(("i", "u")) and var_type[1:].isdigit():
        return "0"
    if var_type == "bool":
        return "false"
    match = re.fullmatch(r"vec(\d+)<(.+)>", var_type)
    if match is not None:
        count = int(match.group(1))
        element_zero = crossgl_zero_value(match.group(2))
        return f"{var_type}({', '.join([element_zero] * count)})"
    match = re.fullmatch(r"mat(\d+)x(\d+)<(.+)>", var_type)
    if match is not None:
        columns = int(match.group(1))
        rows = int(match.group(2))
        element_zero = crossgl_zero_value(match.group(3))
        column = f"vec{rows}<{match.group(3)}>({', '.join([element_zero] * rows)})"
        return f"{var_type}({', '.join([column] * columns)})"
    if var_type.startswith("array<") and var_type.endswith(">"):
        inner = var_type[len("array<") : -1]
        element_type, extent = _split_crossgl_array_inner(inner)
        if element_type is not None and extent.isdigit():
            element_zero = crossgl_zero_value(element_type)
            return "{" + ", ".join([element_zero] * int(extent)) + "}"
    return "{}"


def _split_crossgl_array_inner(inner):
    """Split ``array<...>`` inner text into (element type, extent)."""
    depth = 0
    for index, char in enumerate(inner):
        if char == "<":
            depth += 1
        elif char == ">":
            depth -= 1
        elif char == "," and depth == 0:
            return inner[:index].strip(), inner[index + 1 :].strip()
    return None, None
