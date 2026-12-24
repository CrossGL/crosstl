"""HLSL thread-group dimensions that a specialization constant sets.

``layout(local_size_x_id = N) in;`` makes the x dimension the specialization constant ``N``
(:mod:`.specialized_workgroup_size`). Direct3D has no specialization constants: HLSL output declares each one as a
``static const`` with its default, whose value a host replaces when it compiles a variant, or from a host macro when
it has no default. DXC accepts such a constant in ``numthreads`` and in array sizes, so a dimension names it:

.. code-block:: hlsl

    /* CrossGL DirectX specialization constant id 0 fixed to its default. */
    static const uint crossgl_workgroup_size_0 = 64;
    [numthreads(crossgl_workgroup_size_0, 1, 1)]

A variant that changes the constant changes the thread-group size, the arrays sized by it and the reads of
``gl_WorkGroupSize`` together.

When the program declares the constant ``N`` itself, ``const uint width @constant_id(N) = 8;``, the dimension names
that one, as in SPIR-V output, whose ``WorkgroupSize`` composite reads it. Otherwise a constant is declared, with
``local_size_x`` or 1 as its default.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from ..ast import AttributeNode, ConstantNode, LiteralNode, PrimitiveType
from .array_utils import evaluate_literal_int_expression
from .ast_walk import walk_ast_values
from .specialized_workgroup_size import (
    SpecializedWorkgroupSizeError,
    WorkgroupSizeConstantName,
    has_specialized_workgroup_size,
    workgroup_size_specialization_ids,
)
from .stage_utils import compute_local_size

__all__ = ["name_specialized_workgroup_sizes"]

_SIZE_KEYS = ("local_size", "workgroup_size", "numthreads")
_DIMENSION_TYPES = frozenset({"int", "uint"})


def _configurations(ast: Any) -> list:
    owners = [
        *(getattr(ast, "functions", None) or []),
        *(getattr(ast, "stages", None) or {}).values(),
    ]
    return [
        config
        for config in (getattr(owner, "execution_config", None) for owner in owners)
        if has_specialized_workgroup_size(config)
    ]


def _refusal(message: str, spec_id: int, reason: str) -> SpecializedWorkgroupSizeError:
    return SpecializedWorkgroupSizeError(
        message, target="HLSL", specialization_ids=(spec_id,), reason=reason
    )


def name_specialized_workgroup_sizes(ast: Any, constants: dict) -> Any:
    """``ast`` with the name of a constant as each specialized dimension; a copy when it has such dimensions.

    ``constants`` maps the id of each specialization constant that the program declares to ``(name, HLSL type)``.
    """
    if not _configurations(ast):
        return ast
    ast = deepcopy(ast)
    taken = {getattr(node, "name", None) for node in walk_ast_values(ast)}
    declared = {}

    def constant(axis: str, spec_id: int, size: str) -> str:
        if spec_id in constants:
            name, type_name = constants[spec_id]
            if type_name not in _DIMENSION_TYPES:
                raise _refusal(
                    f"local_size_{axis}_id = {spec_id} names specialization constant '{name}' of type "
                    f"{type_name}; an HLSL thread-group dimension is an int or uint",
                    spec_id,
                    "non-integer-specialization-constant",
                )
            return name
        default = evaluate_literal_int_expression(size)
        if default is None or default <= 0:
            raise _refusal(
                f"local_size_{axis} = {size} is no positive integer, so specialization constant {spec_id} has no "
                "default",
                spec_id,
                "non-literal-default",
            )
        if spec_id not in declared:
            name = f"crossgl_workgroup_size_{spec_id}"
            while name in taken:
                name += "_"
            taken.add(name)
            declared[spec_id] = (name, default)
        name, previous = declared[spec_id]
        if previous != default:
            raise _refusal(
                f"Two entry points give specialization constant {spec_id} the defaults {previous} and {default}",
                spec_id,
                "conflicting-defaults",
            )
        return name

    for config in _configurations(ast):
        ids = workgroup_size_specialization_ids(config, "HLSL")
        sizes = compute_local_size(config)
        for key in _SIZE_KEYS:
            config.pop(key, None)
        for axis, size, spec_id in zip("xyz", sizes, ids):
            config.pop(f"local_size_{axis}_id", None)
            if spec_id is not None:
                size = WorkgroupSizeConstantName(constant(axis, spec_id, size))
            config[f"local_size_{axis}"] = size
    ast.constants = [
        *(
            ConstantNode(
                name,
                PrimitiveType("uint"),
                LiteralNode(default, PrimitiveType("uint")),
                attributes=[
                    AttributeNode(
                        "constant_id", [LiteralNode(spec_id, PrimitiveType("int"))]
                    )
                ],
            )
            for spec_id, (name, default) in declared.items()
        ),
        *(ast.constants or []),
    ]
    return ast
