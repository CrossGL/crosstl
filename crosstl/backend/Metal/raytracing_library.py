"""Metal's ray tracing library in terms of CrossGL's inline ray queries.

``<metal_raytracing>`` traces a ray in a kernel with an ``intersector``, whose ``intersect`` returns one
``intersection_result``, or steps through the candidate hits with an ``intersection_query`` (Metal Shading Language
Specification, "Ray Tracing Functions"). CrossGL traces inline with ``RayQuery``
(:mod:`crosstl.translator.ray_query_vocabulary`). :func:`lower_raytracing_library` rewrites the preprocessed source:

* ``intersection_query<...>`` becomes ``RayQuery<0>`` and each getter the operation that reports the same value.
* ``ray``, ``intersection_params``, ``intersector<...>`` and its ``result_type`` become ordinary structures, declared
  before their first use. The settings are kept as DXR ray flags, and ``intersect`` steps a query to its end.

An intersector without a table of intersection functions accepts every triangle and never hits a bounding box, so
``intersect`` commits the non-opaque triangles its query stops at and passes over the boxes. With a table, the function
in it decides (:mod:`.intersection_tables`).

The result has the members that the tags used in the unit give it, which are zero when nothing was hit; Metal leaves them
undefined. The names of the enumerators carry a prefix: ``triangle`` and ``opaque`` are keywords elsewhere.

What an inline query cannot do is refused: motion, curves, primitive data and acceleration structures of several levels.
"""

from __future__ import annotations

import re

from crosstl.translator.codegen.metal_ray_queries import METAL_RAY_QUERY_RETURN_TYPES
from crosstl.translator.refusals import MetalSourceRefusal

from .intersection_tables import TableTraces, lower_intersection_tables
from .text_scanners import mask_comments_and_literals, split_top_level_commas

__all__ = ["MetalRayTracingError", "lower_raytracing_library"]


class MetalRayTracingError(MetalSourceRefusal):
    """A use of Metal's ray tracing library that an inline ray query cannot express."""


_PREFIX = "metal_"
_SCENE = "accelerationStructureEXT"
_QUERY = "RayQuery<0>"

_ENUMERATIONS = {
    "intersection_type": ("none", "triangle", "bounding_box", "curve"),
    "forced_opacity": ("none", "opaque", "non_opaque"),
    "triangle_cull_mode": ("none", "front", "back"),
    "opacity_cull_mode": ("none", "opaque", "non_opaque"),
    "geometry_cull_mode": ("none", "triangle", "bounding_box"),
    # A set of kinds; the hint has no effect on the hits.
    "geometry_type": ("none", "triangle", "bounding_box", None, "curve"),
}
_ALL_GEOMETRY_TYPES = 7

_TAGS = frozenset({"instancing", "triangle_data", "world_space_data"})

_QUERY_GETTERS = {
    "next": "Proceed",
    "abort": "Abort",
    "commit_triangle_intersection": "CommitNonOpaqueTriangleHit",
    "commit_bounding_box_intersection": "CommitProceduralPrimitiveHit",
    "is_candidate_non_opaque_bounding_box": "CandidateProceduralPrimitiveNonOpaque",
    "is_candidate_triangle_front_facing": "CandidateTriangleFrontFace",
    "is_committed_triangle_front_facing": "CommittedTriangleFrontFace",
    "get_candidate_triangle_distance": "CandidateTriangleRayT",
    "get_committed_distance": "CommittedRayT",
    "get_ray_min_distance": "RayTMin",
    "get_world_space_ray_origin": "WorldRayOrigin",
    "get_world_space_ray_direction": "WorldRayDirection",
    **{
        f"get_{hit.lower()}_{getter}": f"{hit}{operation}"
        for hit in ("Candidate", "Committed")
        for getter, operation in (
            ("primitive_id", "PrimitiveIndex"),
            ("geometry_id", "GeometryIndex"),
            ("instance_id", "InstanceIndex"),
            ("user_instance_id", "InstanceID"),
            ("ray_origin", "ObjectRayOrigin"),
            ("ray_direction", "ObjectRayDirection"),
            ("triangle_barycentric_coord", "TriangleBarycentrics"),
            ("object_to_world_transform", "ObjectToWorld3x4"),
            ("world_to_object_transform", "WorldToObject3x4"),
        )
    },
}

# CrossGL result type of an operation: its Metal spelling.
_RESULT_TYPES = {
    "uint": "uint",
    "float": "float",
    "vec2": "float2",
    "vec3": "float3",
    "mat4x3": "float4x3",
}

_NAMES = (
    "intersection_result",
    "intersection_params",
    "intersection_query",
    "intersector",
    "ray",
    "instance_acceleration_structure",
    "acceleration_structure",
    *_ENUMERATIONS,
)
_QUALIFIED = re.compile(
    r"(?<![\w:])(?:::\s*)?(?:metal\s*::\s*)?raytracing\s*::\s*(?=[A-Za-z_])"
)
_NAMESPACE_USE = re.compile(r"\busing\s+namespace\s+(?:metal\s*::\s*)?raytracing\s*;")
_NAME = re.compile(
    r"(?<![\w.:])(?<!->)(?P<head>(?:struct|class|enum)\s+)?(?P<name>"
    + "|".join(_NAMES)
    + r")\b"
)
_RESULT_TYPE = re.compile(
    rf"(?:\btypename\s+)?\b{_PREFIX}intersector\s*::\s*result_type\b"
)
_QUERY_VARIABLE = re.compile(rf"{re.escape(_QUERY)}\s*&?\s*([A-Za-z_]\w*)")
_PARAMS_VARIABLE = re.compile(rf"\b{_PREFIX}intersection_params\s*&?\s*([A-Za-z_]\w*)")
_INTERSECTOR_VARIABLE = re.compile(rf"\b{_PREFIX}intersector\s*&?\s*([A-Za-z_]\w*)")


def lower_raytracing_library(code):
    """Rewrite the uses of Metal's ray tracing library in ``code`` as inline ray queries."""
    if "raytracing" not in code:
        return code
    masked = mask_comments_and_literals(code)
    if not re.search(rf"\b(?:{'|'.join(_NAMES)})\b", masked):
        return code
    used = _used_tags(masked)
    code, first = _rewrite_names(code, masked)
    if first is None:
        return code
    code = _RESULT_TYPE.sub(f"{_PREFIX}intersection_result", code)
    code = _rewrite_query_operations(code)
    library = TableTraces(
        lambda text: _calls(text, set(_INTERSECTOR_VARIABLE.findall(text))),
        MetalRayTracingError,
        _ray_desc("traced"),
        _outcome(_result_members(used)),
    )
    code, structures, traces, first_table = lower_intersection_tables(code, library)
    source = _library_source(code, used)
    if first_table is not None:
        first = min(first, first_table)
        source += structures
        call = code.index(f"{_PREFIX}trace_with_table")
        start = _declaration_start(mask_comments_and_literals(code), call)
        code = code[:start] + " ".join(traces.split()) + " " + code[start:]
    start = _declaration_start(mask_comments_and_literals(code), first)
    return code[:start] + source + code[start:]


# Names --------------------------------------------------------------------------------------------------------------


def _angle_end(code, position):
    """The end of the template argument list that opens at or after ``position``, or None."""
    match = re.compile(r"\s*<").match(code, position)
    if match is None:
        return None
    depth = 0
    for index in range(match.end() - 1, len(code)):
        if code[index] == "<":
            depth += 1
        elif code[index] == ">":
            depth -= 1
            if not depth:
                return index + 1
        elif code[index] in ";{}":
            break
    return None


def _tags_of(masked, name, end):
    """The tags of the library template ``name`` whose name ends at ``end``, and the end of its argument list."""
    close = _angle_end(masked, end)
    if close is None:
        return (), end
    arguments = masked[masked.index("<", end) + 1 : close - 1]
    return (
        tuple(
            _QUALIFIED.sub("", tag).strip()
            for tag in arguments.split(",")
            if tag.strip()
        ),
        close,
    )


def _used_tags(masked):
    used = set()
    for match in _NAME.finditer(_QUALIFIED.sub("", masked)):
        if match.group("name") in ("intersector", "intersection_query"):
            text = _QUALIFIED.sub("", masked)
            used.update(_tags_of(text, match.group("name"), match.end())[0])
    return used


def _names_a_ray(masked, match, qualified):
    """Whether ``ray`` at ``match`` is the type: ``ray`` is also what most shaders call the variable."""
    after = masked[match.end() :]
    before = masked[: match.start()].rstrip()
    if qualified or match.group("head") or re.match(r"\s+[A-Za-z_]", after):
        return True
    word = re.search(r"[A-Za-z_]\w*$", before)
    word = word.group() if word else None
    if re.match(r"\s*[({]", after):
        return word in (None, "return")
    if re.match(r"\s*[*&]", after):
        return word in ("thread", "device", "constant", "threadgroup", "const")
    return before.endswith("<") and re.match(r"\s*[,>]", after) is not None


def _rewrite_names(code, masked):
    """Rename the library's types, and return the code with the position of the first one."""
    visible = _NAMESPACE_USE.search(masked) is not None
    own = {
        match.group(1)
        for match in re.finditer(
            r"\b(?:struct|class|enum(?:\s+class)?|using)\s+([A-Za-z_]\w*)\s*[:={]",
            masked,
        )
    }
    pieces = []
    position = 0
    first = None
    qualifiers = {match.end(): match.start() for match in _QUALIFIED.finditer(masked)}
    pattern = re.compile(_NAME.pattern.replace(r"(?<![\w.:])", r"(?<![\w.])", 1))
    for match in pattern.finditer(masked):
        name = match.group("name")
        qualified = match.start() in qualifiers
        if match.start() < position or (
            not qualified
            and (
                not visible
                or name in own
                or masked[: match.start()].rstrip().endswith("::")
            )
        ):
            continue
        if name == "ray" and not _names_a_ray(masked, match, qualified):
            continue
        replacement, end = _replacement(masked, name, match.end())
        if replacement is None:
            continue
        start = qualifiers[match.start()] if qualified else match.start()
        pieces.append(code[position:start])
        first = sum(map(len, pieces)) if first is None else first
        pieces.append(_with_lines(replacement, code[start:end]))
        position = end
    pieces.append(code[position:])
    return "".join(pieces), first


def _replacement(masked, name, end):
    """The text that replaces the library type ``name``, and the end of the text it replaces."""
    if name in _ENUMERATIONS:
        match = re.compile(r"\s*::\s*([A-Za-z_]\w*)").match(masked, end)
        if match is None:
            return f"{_PREFIX}{name}", end
        enumerator = match.group(1)
        if enumerator not in _ENUMERATIONS[name] and enumerator != "all":
            raise MetalRayTracingError(
                f"Metal ray tracing enumerator '{name}::{enumerator}' has no CrossGL equivalent"
            )
        return f"{_PREFIX}{name}::k_{enumerator}", match.end()
    if name == "instance_acceleration_structure":
        return _SCENE, end
    tags, close = _tags_of(masked, name, end)
    if name == "acceleration_structure":
        # Other structures keep their type, which a trace then refuses.
        return (_SCENE, close) if tags == ("instancing",) else (None, end)
    if name in ("intersector", "intersection_query", "intersection_result"):
        if close == end:
            return None, end
        refused = [tag for tag in tags if tag not in _TAGS]
        if refused:
            raise MetalRayTracingError(
                f"Metal '{name}' with the tag '{refused[0]}' has no inline ray query in CrossGL, which traces "
                "instances of triangles and bounding boxes"
            )
        if "instancing" not in tags:
            raise MetalRayTracingError(
                f"Metal '{name}' without the tag 'instancing' traces a primitive acceleration structure; CrossGL's "
                "ray queries trace instance acceleration structures"
            )
    if name == "intersection_query":
        return _QUERY, close
    return f"{_PREFIX}{name}", close


# Queries ------------------------------------------------------------------------------------------------------------


def _call_end(masked, open_paren):
    depth = 0
    for index in range(open_paren, len(masked)):
        if masked[index] in "([{":
            depth += 1
        elif masked[index] in ")]}":
            depth -= 1
            if not depth:
                return index + 1
    raise MetalRayTracingError("unbalanced call of a Metal ray tracing function")


def _calls(code, receivers):
    """The member calls on ``receivers`` as (start, receiver, method, arguments, end), last one first."""
    if not receivers:
        return []
    masked = mask_comments_and_literals(code)
    names = "|".join(sorted(receivers))
    found = []
    for match in re.finditer(
        rf"(?<![\w.])(?<!->)(?P<receiver>(?:{names})(?:\s*\[[^\[\]]*\])*)\s*\.\s*(?P<method>[A-Za-z_]\w*)\s*\(",
        masked,
    ):
        end = _call_end(masked, match.end() - 1)
        arguments = split_top_level_commas(
            code[match.end() : end - 1], lambda text, at: (text[at], 1)
        )
        found.append(
            (
                match.start(),
                code[match.start() : match.end("receiver")],
                match.group("method"),
                arguments,
                end,
            )
        )
    return found[::-1]


def _rewrite_query_operations(code):
    queries = set(_QUERY_VARIABLE.findall(code))
    params = set(_PARAMS_VARIABLE.findall(code))
    for start, receiver, method, arguments, end in _calls(code, queries):
        if method == "reset":
            statement = re.compile(r"\s*;").match(code, end)
            if statement is None:
                raise MetalRayTracingError(
                    "'intersection_query::reset' is used in an expression; CrossGL starts a ray query in a statement"
                )
            text = _reset_statement(receiver, arguments, params)
            end = statement.end()
        elif method == "get_committed_intersection_type":
            text = f"{_PREFIX}intersection_type({receiver}.CommittedStatus())"
        elif method == "get_candidate_intersection_type":
            text = f"{_PREFIX}intersection_type({receiver}.CandidateType() + 1u)"
        elif method in _QUERY_GETTERS:
            operation = _QUERY_GETTERS[method]
            result = _RESULT_TYPES.get(METAL_RAY_QUERY_RETURN_TYPES[operation])
            if result is None:
                # Only the name changes, so calls inside the arguments keep their rewritten text.
                text = f"{receiver}.{operation}"
                end = code.index("(", start + len(receiver))
            else:
                # The conversion states the type of the value for overload resolution and ``auto``.
                text = f"{result}({receiver}.{operation}())"
        else:
            raise MetalRayTracingError(
                f"Metal 'intersection_query::{method}' has no CrossGL ray query operation"
            )
        code = code[:start] + _with_lines(text, code[start:end]) + code[end:]
    return code


def _with_lines(text, replaced):
    """``text`` with the line breaks of the text it replaces, so that later lines keep their numbers."""
    return text + "\n" * (replaced.count("\n") - text.count("\n"))


def _reset_statement(receiver, arguments, params):
    flags, mask = "0u", "0xFFFFFFFFu"
    rest = arguments[2:]
    if rest and re.sub(r"\W", "", rest[-1]) in params:
        flags = f"{rest.pop()}.flags"
    if rest:
        mask = rest.pop(0)
    if len(arguments) < 2 or rest:
        raise MetalRayTracingError(
            "'intersection_query::reset' takes a ray, an acceleration structure, a mask and intersection_params; "
            f"it has the arguments ({', '.join(arguments)})"
        )
    return (
        f"{{ {_PREFIX}ray {_PREFIX}traced = {arguments[0]}; {_ray_desc(f'{_PREFIX}traced')} "
        f"uint {_PREFIX}mask = {mask}; "
        f"{receiver}.TraceRayInline({arguments[1]}, {flags}, {_PREFIX}mask, {_PREFIX}desc); }}"
    )


def _ray_desc(ray):
    return (
        f"RayDesc {_PREFIX}desc; {_PREFIX}desc.Origin = {ray}.origin; {_PREFIX}desc.TMin = {ray}.min_distance; "
        f"{_PREFIX}desc.Direction = {ray}.direction; {_PREFIX}desc.TMax = {ray}.max_distance;"
    )


# Declarations -------------------------------------------------------------------------------------------------------


def _declaration_start(masked, position):
    """The start of the file scope declaration that contains ``position``."""
    depth = 0
    start = 0
    index = 0
    while index < position:
        character = masked[index]
        if (
            character == "#"
            and not masked[masked.rfind("\n", 0, index) + 1 : index].strip()
        ):
            index = masked.find("\n", index)
            if index < 0 or index >= position:
                break
            if not depth:
                start = index + 1
        elif character in "({[":
            depth += 1
        elif character in ")}]":
            depth -= 1
            if not depth and character == "}":
                start = index + 1
        elif character == ";" and not depth:
            start = index + 1
        index += 1
    # ``struct A { ... } a;`` ends after its declarator.
    return start


def _enumeration(name):
    members = [
        f"k_{member} = {value}"
        for value, member in enumerate(_ENUMERATIONS[name])
        if member is not None
    ]
    if name == "geometry_type":
        members.append(f"k_all = {_ALL_GEOMETRY_TYPES}")
    return f"enum class {_PREFIX}{name} : uint {{ {', '.join(members)} }};"


_RAY = f"""struct {_PREFIX}ray {{
float3 origin; float3 direction; float min_distance; float max_distance;
{_PREFIX}ray(float3 origin = float3(0.0f), float3 direction = float3(0.0f), float min_distance = 0.0f,
float max_distance = as_type<float>(0x7F800000u)) : origin(origin), direction(direction), min_distance(min_distance),
max_distance(max_distance) {{}} }};"""

# DXR ray flags: opaque 0x1, not opaque 0x2, first hit 0x4, cull back 0x10, cull front 0x20, cull opaque 0x40, cull not
# opaque 0x80, skip triangles 0x100, skip procedural primitives 0x200. Metal's front face is clockwise like DXR's.
# Setting: (parameter type, statement).
_SETTINGS = {
    "accept_any_intersection": (
        "bool",
        "flags = value ? (flags | 0x4u) : (flags & ~0x4u);",
    ),
    "force_opacity": ("forced_opacity", "flags = (flags & ~0x3u) | uint(value);"),
    "set_triangle_cull_mode": (
        "triangle_cull_mode",
        f"flags = (flags & ~0x30u) | (value == {_PREFIX}triangle_cull_mode::k_back ? 0x10u : uint(value) << 5u);",
    ),
    "set_opacity_cull_mode": (
        "opacity_cull_mode",
        "flags = (flags & ~0xC0u) | (uint(value) << 6u);",
    ),
    "set_geometry_cull_mode": (
        "geometry_cull_mode",
        "flags = (flags & ~0x300u) | (uint(value) << 8u);",
    ),
    "assume_geometry_type": ("geometry_type", ""),
    "assume_identity_transforms": ("bool", ""),
}

_ZERO3 = "float3(0.0f)"
_NO_HIT = {
    "float": "0.0f",
    "bool": "false",
    "float2": "float2(0.0f)",
    "float4x3": f"float4x3({_ZERO3}, {_ZERO3}, {_ZERO3}, {_ZERO3})",
}

# Tag: (type, member, query operation that reports it).
_RESULT_MEMBERS = {
    None: (
        ("float", "distance", "CommittedRayT"),
        ("uint", "primitive_id", "CommittedPrimitiveIndex"),
        ("uint", "geometry_id", "CommittedGeometryIndex"),
        ("uint", "instance_id", "CommittedInstanceIndex"),
        ("uint", "user_instance_id", "CommittedInstanceID"),
    ),
    "triangle_data": (
        ("float2", "triangle_barycentric_coord", "CommittedTriangleBarycentrics"),
        ("bool", "triangle_front_facing", "CommittedTriangleFrontFace"),
    ),
    "world_space_data": (
        ("float4x3", "object_to_world_transform", "CommittedObjectToWorld3x4"),
        ("float4x3", "world_to_object_transform", "CommittedWorldToObject3x4"),
    ),
}


def _result_members(tags):
    """The members that ``tags`` give an intersection's result."""
    return [
        member
        for tag, group in _RESULT_MEMBERS.items()
        if tag is None or tag in tags
        for member in group
    ]


def _outcome(members):
    """The text that returns the result of ``query``, with ``members``."""
    reads = " ".join(f"result.{name} = query.{read}();" for _m, name, read in members)
    defaults = " ".join(
        f"result.{name} = {_NO_HIT.get(member, '0u')};" for member, name, _r in members
    )
    kind = f"{_PREFIX}intersection_type"
    return (
        f"{_PREFIX}intersection_result result; result.type = {kind}::k_none; {defaults}\n"
        f"if (query.CommittedStatus() != 0u) {{ result.type = {kind}(query.CommittedStatus()); {reads} }}\n"
        "return result;"
    )


def _library_source(code, tags):
    """The declarations of the library structures that ``code`` uses."""
    needed = {name for name in _NAMES if re.search(rf"\b{_PREFIX}{name}\b", code)}
    if "intersector" in needed:
        needed.update(("intersection_result", "ray"))
    settings = "uint flags;"
    for method, (parameter, statement) in _SETTINGS.items():
        if re.search(rf"\b{method}\s*\(", code):
            if parameter in _ENUMERATIONS:
                needed.add(parameter)
                parameter = f"{_PREFIX}{parameter}"
            settings += f" void {method}({parameter} value) {{ {statement} }}"
    if "intersection_result" in needed:
        needed.add("intersection_type")
    parts = [_enumeration(name) for name in _ENUMERATIONS if name in needed]
    if "ray" in needed:
        parts.append(_RAY)
    members = _result_members(tags)
    if "intersection_result" in needed:
        fields = " ".join(f"{member} {name};" for member, name, _read in members)
        parts.append(
            f"struct {_PREFIX}intersection_result {{ {_PREFIX}intersection_type type; {fields} }};"
        )
    if "intersection_params" in needed:
        parts.append(
            f"struct {_PREFIX}intersection_params {{ {settings}\n"
            f"{_PREFIX}intersection_params() : flags(0u) {{}} }};"
        )
    if "intersector" in needed:
        parts.append(
            f"""struct {_PREFIX}intersector {{ using result_type = {_PREFIX}intersection_result; {settings}
{_PREFIX}intersector() : flags(0u) {{}}
{_PREFIX}intersection_result intersect({_PREFIX}ray traced, {_SCENE} scene, uint mask = 0xFFFFFFFFu) {{
{_QUERY} query; {_ray_desc("traced")} query.TraceRayInline(scene, flags, mask, {_PREFIX}desc);
while (query.Proceed()) {{ if (query.CandidateType() == 0u) {{ query.CommitNonOpaqueTriangleHit(); }} }}
{_outcome(members)} }} }};"""
        )
    return " ".join(" ".join(parts).split()) + " "
