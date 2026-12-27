"""Register spaces of their own for implicitly bound unbounded HLSL resource arrays.

An unbounded resource array (``Texture2D layers[]``, Shader Model 5.1) takes every register of its class from its
first one up, in its register space, so no other resource of that class may follow it in that space: DXC refuses
``resource scale at register 1 overlaps with resource layers at register 0, space 0``. The generator gives
resources without a binding the next free register in declaration order, so a resource of the same class declared
after an unbounded array that has no binding, a resource of that class bound explicitly in the same space, or a
constant buffer after an unbounded ``ConstantBuffer<T>`` array, overlapped it.

:func:`hlsl_unbounded_array_spaces` gives each such array a register space of its own, numbered above every space the
program names: ``Texture2D layers[] : register(t0, space1)``, the arrangement the Direct3D 12 resource binding model
expects for unbounded descriptor tables. An unbounded array that nothing of its class follows keeps its place.
DXC's SPIR-V back end maps the space to the descriptor set. A combined image sampler array (``sampler2D maps[]``) is
written as a texture and a sampler array, which both move.

A Vulkan source gives such an array one binding, and other textures later ones in the same set. HLSL reads the numbers
as registers, so there too the array moves to a space of its own, at the register of its binding.
"""

from __future__ import annotations

from .array_utils import split_array_type_suffix

__all__ = ["hlsl_unbounded_array_spaces", "is_hlsl_unbounded_resource_array"]

_COMBINED_SAMPLER_PREFIXES = ("sampler", "texture")


def is_hlsl_unbounded_resource_array(codegen, node):
    """Whether global ``node`` is a resource array declared without a size (``Texture2D maps[]``)."""
    var_type = getattr(node, "var_type", None)
    if var_type is None:
        return False
    if "ArrayType" in type(var_type).__name__ and hasattr(var_type, "element_type"):
        if getattr(var_type, "size", None) or codegen.resource_array_size_hints.get(
            getattr(node, "name", None), ""
        ):
            return False
        vtype = split_array_type_suffix(
            codegen.convert_type_node_to_string(var_type.element_type)
        )[0]
    elif isinstance(var_type, str):
        vtype, suffix = split_array_type_suffix(var_type)
        if not suffix.startswith("[]"):
            return False
    else:
        return False
    return codegen.hlsl_resource_array_size_expression(node, vtype) is None


def _has_register(node):
    """Whether the source gives ``node`` an HLSL register, which names one class: an HLSL texture has no sampler."""
    return any(
        getattr(attribute, "name", None) == "register"
        for attribute in getattr(node, "attributes", None) or []
    )


def _combined_sampler(node):
    """Whether ``node`` is a combined image sampler, written as a texture and a ``SamplerState``."""
    var_type = getattr(node, "var_type", None)
    while getattr(var_type, "element_type", None) is not None:
        var_type = var_type.element_type
    name = str(getattr(var_type, "name", var_type) or "").strip().lower()
    return name.startswith(_COMBINED_SAMPLER_PREFIXES) and not name.startswith(
        ("samplerstate", "samplercomparisonstate")
    )


def _space_index(space):
    return int(space[5:]) if space else 0


def _resources(codegen, global_vars, cbuffers):
    """``(node, classes, space, binding, unbounded)`` for each resource, in the order registers are given.

    ``binding`` is ``None`` where the program gives none.
    """
    resources = []
    for node in global_vars:
        register_class = codegen.global_resource_register_class(node)
        if register_class is None:
            continue
        prefix, attribute_names, _count, _name = register_class
        classes = {prefix}
        explicit = codegen.explicit_resource_binding_index(
            node, attribute_names, (prefix,)
        )
        if prefix == "t" and _combined_sampler(node) and not _has_register(node):
            classes.add("s")
        resources.append(
            (
                node,
                classes,
                codegen.explicit_resource_register_space(node),
                explicit,
                is_hlsl_unbounded_resource_array(codegen, node),
            )
        )
    for node in cbuffers:
        prefix = "t" if codegen.is_hlsl_tbuffer_node(node) else "b"
        explicit = codegen.explicit_resource_binding_index(
            node, {"binding", "buffer"}, (prefix,)
        )
        space = codegen.explicit_resource_register_space(node)
        resources.append((node, {prefix}, space, explicit, False))
    return resources


def hlsl_unbounded_array_spaces(codegen, global_vars, cbuffers=()):
    """The register space, by node id, of each unbounded array that a resource of its class follows."""
    resources = _resources(codegen, global_vars, cbuffers)
    spaces = {}
    next_space = 1 + max((_space_index(r[2]) for r in resources), default=0)
    for index, (node, classes, space, binding, unbounded) in enumerate(resources):
        if not unbounded:
            continue
        overlapped = any(
            other_space == space
            and other_classes & classes
            and (
                binding is not None or other_index > index
                if other_binding is None
                else binding is None or other_binding >= binding
            )
            for other_index, (
                other,
                other_classes,
                other_space,
                other_binding,
                _,
            ) in enumerate(resources)
            if other is not node and id(other) not in spaces
        )
        if overlapped:
            spaces[id(node)] = f"space{next_space}"
            next_space += 1
    return spaces
