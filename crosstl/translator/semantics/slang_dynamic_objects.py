"""Keep the signatures needed to link Slang dynamic objects after lowering methods."""

from __future__ import annotations

from .. import ast as A

TRAITS = "slang_dynamic_traits"
METHOD = "slang_instance_method"
SCALARS = frozenset({"bool", "int", "uint", "float", "double"})


def signature(method, owner):
    """A nonmutating method returning a scalar, excluding the receiver from its argument list."""
    if not isinstance(method, A.FunctionNode) or not method.parameters:
        return None
    receiver, *arguments = method.parameters
    result = method.return_type
    if (
        method.generic_params
        or method.qualifiers
        or not isinstance(receiver.param_type, A.NamedType)
        or receiver.param_type.name != owner
        or receiver.param_type.generic_args
        or not isinstance(result, A.PrimitiveType)
        or result.name not in SCALARS
        or any(
            p.qualifiers or p.is_mutable or p.default_value is not None
            for p in method.parameters
        )
        or any(
            not isinstance(p.param_type, A.PrimitiveType)
            or p.param_type.name not in SCALARS
            for p in arguments
        )
    ):
        return None
    return result.name, tuple(p.param_type.name for p in arguments)


def remember_slang_traits(program):
    """Save plain type names only. The numeric traits pass removes the declarations themselves."""
    traits = {}
    for item in program.structs or ():
        if (
            not getattr(item, "is_trait", False)
            or item.generic_params
            or not item.members
        ):
            continue
        methods = {}
        for method in item.members:
            found = signature(method, "Self")
            if found is None or method.body is not None or method.name in methods:
                break
            methods[method.name] = found
        else:
            traits[item.name] = methods
    if traits:
        program.add_annotation(TRAITS, traits)
