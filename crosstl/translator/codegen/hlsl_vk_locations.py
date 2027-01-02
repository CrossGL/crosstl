"""HLSL output for a stage variable that has both an HLSL semantic and ``@location(N)``.

The HLSL importer writes ``[[vk::location(N)]] float2 uv : TEXCOORD0`` as ``vec2 uv @ TexCoord0 @location(N)``:
the semantic is the Direct3D linkage and the location the Vulkan one (``crosstl/backend/DirectX/vk_locations.py``).
HLSL output used to replace such a semantic with ``TEXCOORD<N>``, which renamed a vertex input from ``POSITION`` to
``TEXCOORD0`` (the host's input layout binds by name) and dropped the Vulkan location. It now keeps the semantic and
writes ``[[vk::location(N)]]`` in front of the declaration, which DXC's SPIR-V output places at ``Location N``. DXC's
DXIL output ignores the attribute with a ``-Wignored-attributes`` warning, so the attribute sits inside
``#ifdef __spirv__``, the macro DXC defines when it compiles for SPIR-V, as ``vk::image_format`` does.

A semantic counts as declared when it is an HLSL semantic name: one of the base names Direct3D defines
(``POSITION``, ``TEXCOORD``, ``COLOR``, ...) with an optional index, in any case, or an upper-case user semantic
such as ``VECTOR0``. The direction and placement markers other importers write before ``@location`` (``@input``,
``@output``, ``@patch``, ``@component``, ...) are lower case and keep the old ``TEXCOORD<N>`` placement.
"""

import re

from ..semantics.blend_sources import BLEND_SOURCE, SHARED_BLEND_SOURCE
from ..semantics.builtin_input_reads import stage_entries
from ..semantics.builtin_values import BuiltinValueUnsupportedError
from ..semantics.hub_types import iter_functions, iter_structs
from ..semantics.vulkan_hlsl import VULKAN_HLSL
from ..validation import HLSL_SEMANTIC_METADATA_BASE_NAMES
from .hlsl_builtin_input_members import _type_key

_UPPER_CASE_USER_SEMANTIC = re.compile(r"[A-Z_][A-Z0-9_]*")


def is_hlsl_semantic_name(semantic):
    """Whether ``semantic`` (CrossGL attribute text) names an HLSL semantic rather than a placement marker."""
    text = str(semantic or "").strip()
    if not text or text.lower().startswith(("sv_", "gl_")):
        return False
    if _UPPER_CASE_USER_SEMANTIC.fullmatch(text):
        return True
    base = re.sub(r"\d+$", "", text).lower()
    return base in HLSL_SEMANTIC_METADATA_BASE_NAMES


def declared_hlsl_semantic(node):
    """The HLSL semantic ``node`` declares itself, else ``None``.

    ``semantic_from_node`` derives ``TEXCOORD<N>`` from ``@location(N)`` for an entry parameter, so it cannot tell a
    declared semantic from a location; this reads only the ``semantic`` field and the attributes other than
    ``@location``.
    """
    semantic = getattr(node, "semantic", None)
    if is_hlsl_semantic_name(semantic):
        return str(semantic).strip()
    for attr in getattr(node, "attributes", None) or []:
        name = getattr(attr, "name", None)
        if str(name).lower() == "location":
            continue
        if getattr(attr, "arguments", None) or getattr(attr, "args", None):
            continue
        if is_hlsl_semantic_name(name):
            return str(name)
    return None


def hlsl_location_with_declared_semantic(codegen, node):
    """``N`` when ``node`` has ``@location(N)`` and a declared HLSL semantic, else ``None``."""
    index = codegen.hlsl_location_attribute_index(node)
    if index is None:
        return None
    if declared_hlsl_semantic(node) is None:
        return None
    return index


def hlsl_location_replaces_semantic(codegen, node):
    """Whether ``node``'s ``@location(N)`` decides its HLSL semantic (``TEXCOORD<N>``)."""
    return (
        codegen.hlsl_location_attribute_index(node) is not None
        and hlsl_location_with_declared_semantic(codegen, node) is None
    )


def hlsl_vk_location_prefix(codegen, node, indent=""):
    """The guarded ``[[vk::location(N)]]`` lines for a member or parameter that keeps its declared semantic.

    The lines end with a newline, so the declaration follows on its own line; ``indent`` indents the attribute.
    A blend source keeps its Vulkan location and index, which its render target number does not show. Returns ``""``
    when ``node`` needs no location.
    """
    if getattr(codegen, "target_profile", None) == VULKAN_HLSL:
        for attribute in getattr(node, "attributes", None) or []:
            if attribute.name == "gl_PointSize":
                return f'{indent}[[vk::builtin("PointSize")]]\n'
    blend_source = (
        node.get_annotation(BLEND_SOURCE) if hasattr(node, "get_annotation") else None
    )
    if blend_source is not None:
        location, source = blend_source
        return f"#ifdef __spirv__\n{indent}[[vk::location({location}), vk::index({source})]]\n#endif\n"
    if hasattr(node, "get_annotation") and node.get_annotation(SHARED_BLEND_SOURCE):
        return (
            f"#ifdef __spirv__\n#error \"'{node.name}' is a second blend source or colour attachment 1, which have "
            'one place in Direct3D only"\n#endif\n'
        )
    # DXC allocates SPIR-V locations in declaration order, even for
    # TEXCOORDn. A SPIR-V input may declare location 3 before location 0.
    index = (
        codegen.hlsl_location_attribute_index(node)
        if getattr(codegen, "target_profile", None) == VULKAN_HLSL
        else hlsl_location_with_declared_semantic(codegen, node)
    )
    if index is None:
        return ""
    return f"#ifdef __spirv__\n{indent}[[vk::location({index})]]\n#endif\n"


def _has_builtin(node, name):
    return any(a.name == name for a in getattr(node, "attributes", None) or [])


def vulkan_point_input(codegen, parameter, names):
    """The module declaration and entry-point initializer for a lifted point coordinate.

    DXC counts an ext_builtin_input parameter as an unlocated user input
    if other parameters have explicit locations. A static const input reads
    the same SPIR-V BuiltIn (16) without consuming a location.
    """
    if codegen.target_profile != VULKAN_HLSL or not _has_builtin(
        parameter, "gl_PointCoord"
    ):
        return None
    taken = set(codegen.global_variable_types) | set(codegen.function_return_types)
    point = codegen.hlsl_unique_local_identifier("crossglPointCoord", names | taken)
    name = codegen.hlsl_declaration_identifier_name(parameter.name)
    return (
        f"[[vk::ext_builtin_input(16)]] static const float2 {point};\n",
        f"float2 {name} = {point};",
    )


def validate_vulkan_points(program):
    """Check Vulkan point built-ins after lifting structure inputs to entry parameters."""
    allowed = set()
    outputs = set()
    for kind, entry, _, _ in stage_entries(program):
        if entry is None:
            continue
        if kind == "vertex":
            outputs.add(getattr(entry.return_type, "name", None))
        if kind != "fragment":
            continue
        points = [p for p in entry.parameters or [] if _has_builtin(p, "gl_PointCoord")]
        if len(points) > 1:
            raise BuiltinValueUnsupportedError(
                f"Multiple PointCoord inputs on fragment entry '{entry.name}'",
                VULKAN_HLSL,
            )
        if points and _type_key(points[0].param_type) == ("float", 2):
            allowed.add(id(points[0]))
    for function in iter_functions(program):
        for parameter in function.parameters or []:
            if (
                _has_builtin(parameter, "gl_PointCoord")
                and id(parameter) not in allowed
            ):
                raise BuiltinValueUnsupportedError(
                    "Vulkan PointCoord requires a float2 fragment input", VULKAN_HLSL
                )
    for struct in iter_structs(program):
        members = getattr(struct, "members", None) or []
        sizes = [m for m in members if _has_builtin(m, "gl_PointSize")]
        if sizes and (
            len(sizes) != 1
            or struct.name not in outputs
            or _type_key(sizes[0].member_type) != ("float", None)
        ):
            raise BuiltinValueUnsupportedError(
                "Vulkan PointSize requires one float member of the vertex output",
                VULKAN_HLSL,
            )
        if any(_has_builtin(member, "gl_PointCoord") for member in members):
            raise BuiltinValueUnsupportedError(
                "Vulkan PointCoord requires a float2 fragment input structure member",
                VULKAN_HLSL,
            )
