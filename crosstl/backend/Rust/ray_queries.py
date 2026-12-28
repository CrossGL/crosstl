"""spirv-std's inline ray queries (``spirv_std::ray_tracing::RayQuery``) in CrossGL's DXR form.

``ray_query!(let mut q)`` declares a local of the opaque query type, CrossGL's ``RayQuery<0> q;``, whose ray flags are
those ``initialize`` passes. ``initialize`` becomes ``TraceRayInline`` with a ``RayDesc`` of the same four values, and
every other method is one DXR method (:mod:`crosstl.translator.codegen.rust_gpu_ray_queries` has the same pairs for
the other direction):

* ``CandidateIntersection`` and ``CommittedIntersection`` have DXR's values and are read as ``uint``;
* ``get_intersection_candidate_aabb_opaque`` is the negation of ``CandidateProceduralPrimitiveNonOpaque``;
* the object-to-world ``Matrix4x3`` has four columns of three rows, CrossGL's ``mat4x3``, and its ``x_axis`` to
  ``w_axis`` are the columns;
* ``get_intersection_triangle_vertex_positions`` fills an array local, because CrossGL's method writes its argument.

A ``RayQuery`` parameter of CrossGL is the caller's query, as in DXR and GLSL, so a query a function receives by either
kind of reference is a plain parameter.
"""

from __future__ import annotations

from .RustAst import FunctionCallNode, MemberAccessNode

__all__ = ["RAY_QUERY_TYPE", "RustRayQueryMixin", "is_ray_query_method"]

RAY_QUERY_TYPE = "RayQuery<0>"
_VERTEX_POSITIONS = "get_intersection_triangle_vertex_positions"


def _hit_getters(suffix, candidate, committed, result):
    """The rows of a value both the candidate and the committed intersection have."""
    return {
        f"get_candidate_intersection_{suffix}": (f"Candidate{candidate}", result),
        f"get_committed_intersection_{suffix}": (f"Committed{committed}", result),
    }


# RayQuery method without arguments -> (DXR method, CrossGL result type).
_METHODS = {
    "proceed": ("Proceed", "bool"),
    "terminate": ("Abort", None),
    "confirm_intersection": ("CommitNonOpaqueTriangleHit", None),
    "get_ray_t_min": ("RayTMin", "float"),
    "get_ray_flags": ("RayFlags", "uint"),
    "get_world_ray_origin": ("WorldRayOrigin", "vec3"),
    "get_world_ray_direction": ("WorldRayDirection", "vec3"),
    "get_intersection_candidate_aabb_opaque": (
        "CandidateProceduralPrimitiveNonOpaque",
        "bool",
    ),
    **_hit_getters("type", "Type", "Status", "uint"),
    **_hit_getters("t", "TriangleRayT", "RayT", "float"),
    # DXR's InstanceID is the application's custom index, its InstanceIndex the instance's position.
    **_hit_getters("instance_custom_index", "InstanceID", "InstanceID", "uint"),
    **_hit_getters("instance_id", "InstanceIndex", "InstanceIndex", "uint"),
    **_hit_getters(
        "shader_binding_table_record_offset",
        "InstanceContributionToHitGroupIndex",
        "InstanceContributionToHitGroupIndex",
        "uint",
    ),
    **_hit_getters("geometry_index", "GeometryIndex", "GeometryIndex", "uint"),
    **_hit_getters("primitive_index", "PrimitiveIndex", "PrimitiveIndex", "uint"),
    **_hit_getters(
        "barycentrics", "TriangleBarycentrics", "TriangleBarycentrics", "vec2"
    ),
    **_hit_getters("front_face", "TriangleFrontFace", "TriangleFrontFace", "bool"),
    **_hit_getters(
        "object_ray_direction", "ObjectRayDirection", "ObjectRayDirection", "vec3"
    ),
    **_hit_getters("object_ray_origin", "ObjectRayOrigin", "ObjectRayOrigin", "vec3"),
    **_hit_getters("object_to_world", "ObjectToWorld", "ObjectToWorld", "mat4x3"),
}
# Variant of spirv-std's intersection enums -> its value (crates/spirv-std/src/ray_tracing.rs).
_INTERSECTION_KINDS = {
    "CandidateIntersection": {"Triangle": 0, "AABB": 1},
    "CommittedIntersection": {"None": 0, "Triangle": 1, "Generated": 2},
}
_INITIALIZE_ARGUMENTS = 7


def is_ray_query_method(name):
    return name in _METHODS


class RustRayQueryMixin:
    """Writes the declaration and the methods of a ray query."""

    def acceleration_address_type(self, path):
        """Required address type for a spirv-std acceleration structure constructor."""
        if not path.endswith(("::from_vec", "::from_u64")):
            return None
        owner, method = self.resolve_imported_module_path(path).rsplit("::", 1)
        if owner in self.imported_type_aliases:
            owner = self.resolve_imported_module_path(self.imported_type_aliases[owner])
        if owner == "AccelerationStructure" and (
            owner in self.struct_member_types or owner in self.type_aliases
        ):
            return None
        if owner not in (
            "AccelerationStructure",
            "ray_tracing::AccelerationStructure",
            "spirv_std::ray_tracing::AccelerationStructure",
        ):
            return None
        return "uvec2" if method == "from_vec" else "uint64_t"

    def is_ray_query(self, node):
        return self.is_ray_query_type(self.infer_value_type(node))

    def is_ray_query_type(self, param_type):
        if param_type is None:
            return False
        return RAY_QUERY_TYPE in (str(param_type), str(self.map_type(param_type)))

    def ray_query_method(self, node):
        """``(method name, receiver node)`` of a call on a ray query, else ``(None, None)``."""
        if not isinstance(node, FunctionCallNode):
            return None, None
        callee = node.name
        if not isinstance(callee, MemberAccessNode):
            return None, None
        if callee.member not in _METHODS and callee.member not in (
            "initialize",
            _VERTEX_POSITIONS,
        ):
            return None, None
        if not self.is_ray_query(callee.object):
            return None, None
        return callee.member, callee.object

    def intersection_kind_constant(self, type_path, name):
        """The value of ``CandidateIntersection::<name>`` or ``CommittedIntersection::<name>``, else ``None``."""
        type_name = type_path.rsplit("::", 1)[-1]
        value = _INTERSECTION_KINDS.get(type_name, {}).get(name)
        if value is None or type_name in self.struct_member_types:
            return None
        return f"{value}u"

    def format_ray_query_call(self, method_name, obj, args, receiver_type):
        """CrossGL for a method of a ray query that has no arguments, else ``None``."""
        if method_name not in _METHODS or args:
            return None
        if not self.is_ray_query_type(receiver_type):
            return None
        call = f"{obj}.{_METHODS[method_name][0]}()"
        if method_name == "get_intersection_candidate_aabb_opaque":
            return f"(!{call})"
        return call

    def infer_ray_query_value_type(self, expression):
        """The CrossGL type of a ray query method's result, else ``None``."""
        method, _receiver = self.ray_query_method(expression)
        if method == "get_ray_flags":
            return "RayFlags"
        if method == _VERTEX_POSITIONS:
            return "vec3[3]"
        return _METHODS.get(method, (None, None))[1]

    def ray_query_initialize_statement(self, node, indent_str):
        """The statements of ``q.initialize(...)``, else ``None``."""
        method, receiver = self.ray_query_method(node)
        if method != "initialize":
            return None
        if len(node.args) != _INITIALIZE_ARGUMENTS:
            self.refuse_import(
                f"RayQuery::initialize takes {_INITIALIZE_ARGUMENTS} arguments"
            )
            return ""
        query = self.generate_expression(receiver)
        scene, flags, mask, *ray_values = (
            self.generate_expression(argument) for argument in node.args
        )
        ray, lines = self.ray_description(ray_values)
        lines.append(f"{query}.TraceRayInline({scene}, {flags}, {mask}, {ray});")
        return "".join(f"{indent_str}{line}\n" for line in lines)

    def is_ray_query_array_call(self, expression):
        return self.ray_query_method(expression)[0] == _VERTEX_POSITIONS

    def materialize_ray_query_array(self, expression, indent):
        """The candidate triangle's corners, written to a local, and the local's name."""
        _method, receiver = self.ray_query_method(expression)
        indent_str = "    " * indent
        name = self.next_inline_expression_value_name()
        query = self.generate_expression(receiver)
        return (
            f"{indent_str}vec3 {name}[3];\n"
            f"{indent_str}{query}.CandidateTriangleVertexPositions({name});\n",
            name,
        )
