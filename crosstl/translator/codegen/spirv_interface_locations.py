"""The locations of the user varyings in a SPIR-V entry point's stage interface.

SPIR-V links a stage's outputs to the next stage's inputs by ``Location``, and the host binds vertex inputs by it, so
the emitter places them as every CrossTL generator does (:mod:`.stage_io_semantic_locations`): an explicit
``location`` wins, a classic semantic (``POSITION``, ``TEXCOORDn``, ``COLORn``, ...) takes its fixed location, and
every other user value takes the next free location, skipping the fixed ones. Built-in values take none.

Each structure the entry point reads or returns is placed as one interface, avoiding the locations earlier structures
of the same entry point took, and the entry point's other parameters then avoid every structure member's location.
The emitter used to give an unplaced member its index in the structure, counting built-ins, so a structure such as
``{POSITION, BLENDWEIGHT, NORMAL}`` put ``BLENDWEIGHT`` and ``NORMAL`` both at location 1 and was refused, and the
CrossGL spellings the HLSL importer writes (``TexCoord0``, ``Color0``) took other locations than in GLSL, Metal and
WGSL output.
"""

from __future__ import annotations

from .spirv_stage_distances import entry_point_distance_layout
from .stage_io_semantic_locations import allocate_locations, semantic_location

__all__ = [
    "is_builtin_interface_value",
    "mesh_output_component",
    "nested_struct_location_span",
    "plan_entry_input_locations",
    "plan_mesh_output_locations",
    "plan_struct_member_locations",
]

# Varyings that are one value per invocation and whose structure-typed members are flattened by
# spirv_struct_varyings.py; arrayed stage interfaces (geometry, tessellation, mesh) keep their form.
FLATTENED_INTERFACES = frozenset({("Vertex", "Output"), ("Fragment", "Input")})


def plan_struct_member_locations(
    codegen, members, metadata, distances, execution_model, storage_class
):
    """``member name -> location`` of the user varyings among a stage structure's ``members``."""
    names, entries = _struct_entries(
        codegen, members, metadata, distances, execution_model, storage_class
    )
    occupied = _occupied_locations(codegen, storage_class)
    return dict(zip(names, allocate_locations(entries, occupied)))


def plan_entry_input_locations(codegen, parameters, execution_model):
    """``(id(parameter), member name or None) -> location`` of the user inputs an entry point's ``parameters`` read.

    ``parameters`` are ``(parameter, value type)`` pairs of the stage inputs, in declaration order.
    """
    # Inputs read through a patch parameter are already placed; the other inputs avoid their locations, as the
    # tessellation control stage places its per-patch outputs after its control-point outputs.
    planned, taken, loose = {}, _occupied_locations(codegen, "Input"), []
    for param, value_type in parameters:
        struct_name = value_type.type.base_type
        members = codegen.current_struct_members.get(struct_name)
        if not members:
            loose.append((param, value_type))
            continue
        metadata = codegen.struct_member_metadata.get(struct_name, {})
        distances = entry_point_distance_layout(codegen, members, metadata)
        names, entries = _struct_entries(
            codegen, members, metadata, distances, execution_model, "Input"
        )
        locations = allocate_locations(entries, taken)
        for name, location, (_fixed, span) in zip(names, locations, entries):
            planned[(id(param), name)] = location
            taken.update(range(location, location + max(span, 1)))

    keys, entries = [], []
    for param, value_type in loose:
        fixed = _fixed_location(
            codegen, execution_model, "Input", param, value_type, None
        )
        if fixed is False:
            continue
        keys.append((id(param), None))
        entries.append((fixed, codegen.interface_location_span(param)))
    planned.update(zip(keys, allocate_locations(entries, taken)))
    return planned


def plan_mesh_output_locations(codegen, outputs):
    """``(role, member name) -> location`` of the user varyings a mesh entry point writes.

    ``outputs`` describe its output parameters. The members of the vertices come first and those of the primitives
    after them, as in GLSL and HLSL output, whatever the order in which the entry point writes them.
    """
    keys, entries = [], []
    for role in ("vertices", "primitives"):
        for output in outputs:
            if output["role"] != role:
                continue
            for name, member in output["members"].items():
                semantic = member["semantic"]
                node = _mesh_member_node(codegen, output, name)
                if node is None or codegen.mesh_output_member_builtin(role, semantic):
                    continue
                fixed = codegen.explicit_location_attribute(node)
                if fixed is None:
                    fixed = semantic_location(semantic)
                keys.append((role, name))
                entries.append(
                    (fixed, codegen.struct_member_interface_location_span(node))
                )
    occupied = _occupied_locations(codegen, "Output")
    return dict(zip(keys, allocate_locations(entries, occupied)))


def mesh_output_component(codegen, output, member_name):
    """The first component of its location that a mesh output member takes, or ``None`` when it states none."""
    node = _mesh_member_node(codegen, output, member_name)
    if node is None:
        return None
    return codegen.explicit_interface_integer_attribute(node, "component")


def _mesh_member_node(codegen, output, member_name):
    metadata = codegen.struct_member_metadata.get(output.get("element_type_name"), {})
    return metadata.get(member_name, {}).get("node")


def _struct_entries(
    codegen, members, metadata, distances, execution_model, storage_class
):
    names, entries = [], []
    for member_type, member_name in members:
        node = metadata.get(member_name, {}).get("node")
        if distances.slot(member_name) is not None:
            continue
        fixed = _fixed_location(
            codegen, execution_model, storage_class, node, member_type, member_name
        )
        if fixed is False:
            continue
        names.append(member_name)
        span = None
        if (execution_model, storage_class) in FLATTENED_INTERFACES:
            span = nested_struct_location_span(
                codegen, execution_model, storage_class, member_type
            )
        if span is None:
            span = codegen.struct_member_interface_location_span(node)
        entries.append((fixed, span))
    return names, entries


def is_builtin_interface_value(
    codegen, execution_model, storage_class, node, value_type, member_name
):
    """Whether a stage-interface value is a built-in, which takes no location."""
    semantic = codegen.entry_point_interface_semantic(
        execution_model, storage_class, node, value_type, member_name
    )
    return _is_builtin(codegen, semantic, storage_class)


def nested_struct_location_span(codegen, execution_model, storage_class, type_id):
    """Locations a structure-typed varying takes once flattened, or ``None`` when ``type_id`` is no structure.

    Each leaf field takes its own span and a built-in leaf none, as :func:`flatten_struct_varying` places them; the
    structure as one value would count one location.
    """
    if codegen.array_type_info_from_type(type_id) is not None:
        return None
    type_name = type_id.type.base_type
    members = codegen.current_struct_members.get(type_name)
    if not members:
        return None
    metadata = codegen.struct_member_metadata.get(type_name, {})
    span = 0
    for field_type, field_name in members:
        node = metadata.get(field_name, {}).get("node")
        nested = nested_struct_location_span(
            codegen, execution_model, storage_class, field_type
        )
        if nested is not None:
            span += nested
        elif not is_builtin_interface_value(
            codegen, execution_model, storage_class, node, field_type, field_name
        ):
            span += codegen.struct_member_interface_location_span(node)
    return max(span, 1)


def _fixed_location(
    codegen, execution_model, storage_class, node, value_type, member_name
):
    """The explicit or semantic location of a value, ``None`` when it is allocated, ``False`` for a built-in."""
    semantic = codegen.entry_point_interface_semantic(
        execution_model, storage_class, node, value_type, member_name
    )
    if _is_builtin(codegen, semantic, storage_class):
        return False
    if node is not None:
        explicit = codegen.explicit_location_attribute(node)
        if explicit is not None:
            return explicit
    return codegen.entry_point_interface_location(
        semantic, storage_class, node, None, execution_model
    )


def _is_builtin(codegen, semantic, storage_class):
    if semantic is None:
        return False
    if storage_class == "Input" and codegen.compute_builtin_info(semantic) is not None:
        return True
    return codegen.stage_builtin_info(semantic) is not None


def _occupied_locations(codegen, storage_class):
    """Per-vertex locations the current entry point's interface already uses in ``storage_class``."""
    used = (
        codegen.used_input_locations
        if storage_class == "Input"
        else codegen.used_output_locations
    )
    scope = codegen.interface_location_scope()
    return {key[2] for key in used if key[0] == scope and key[1] == "per_vertex"}
