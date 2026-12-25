"""Ray tracing entry points of rust-gpu, in CrossGL's DXR form.

rust-gpu declares every value a ray tracing stage shares as an entry parameter in its SPIR-V storage class
(``rustc_codegen_spirv/src/symbols.rs``, ``STORAGE_CLASSES``). CrossGL's DXR form, which every ray tracing target
reads, has a place for each:

* ``incoming_ray_payload`` and ``incoming_callable_data`` are the ``@payload`` and ``@callable_data`` parameters;
* ``hit_attribute`` is the ``@hit_attribute`` parameter of a hit shader. A ``Vec2`` there is the pair of barycentrics
  of a triangle hit, DXR's ``BuiltInTriangleIntersectionAttributes``. In an intersection shader it is the value that
  ``report_intersection`` hands on, a local passed to ``ReportHit``;
* ``ray_payload`` and ``callable_data`` are locals handed to ``TraceRay`` and ``CallShader``;
* a built-in is the DXR intrinsic of the same value, ``launch_id`` for example ``DispatchRaysIndex()``;
* acceleration structures, buffers, images and the ``shader_record_buffer`` are declared by the program.

``AccelerationStructure::trace_ray`` becomes a ``RayDesc`` local and a ``TraceRay`` call. ``RayFlags`` values are the
``uint`` flags of SPIR-V, which DXR's have too.
"""

from __future__ import annotations

import re

__all__ = ["RAY_STAGES", "RustRayStageMixin", "is_ray_flags_method"]

RAY_STAGES = frozenset(
    {
        "ray_generation",
        "intersection",
        "ray_any_hit",
        "ray_closest_hit",
        "ray_miss",
        "callable",
    }
)
_ACCELERATION_STRUCTURE = "accelerationStructureEXT"
_TRIANGLE_ATTRIBUTES = "BuiltInTriangleIntersectionAttributes"
# rust-gpu built-in -> (DXR intrinsic, the type of its value).
_INTRINSICS = {
    "launch_id": ("DispatchRaysIndex", "uvec3"),
    "launch_size": ("DispatchRaysDimensions", "uvec3"),
    "world_ray_origin": ("WorldRayOrigin", "vec3"),
    "world_ray_direction": ("WorldRayDirection", "vec3"),
    "object_ray_origin": ("ObjectRayOrigin", "vec3"),
    "object_ray_direction": ("ObjectRayDirection", "vec3"),
    "ray_tmin": ("RayTMin", "float"),
    "ray_tmax": ("RayTCurrent", "float"),
    "incoming_ray_flags": ("RayFlags", "uint"),
    "hit_kind": ("HitKind", "uint"),
    "primitive_id": ("PrimitiveIndex", "uint"),
    "instance_id": ("InstanceIndex", "uint"),
    "instance_custom_index": ("InstanceID", "uint"),
    "ray_geometry_index": ("GeometryIndex", "uint"),
}
# spirv_std::ray_tracing::RayFlags constant -> its value (SPIR-V 1.6, section 3.36, "Ray Flags").
_RAY_FLAGS = {
    "NONE": 0,
    "OPAQUE": 1,
    "NO_OPAQUE": 2,
    "TERMINATE_ON_FIRST_HIT": 4,
    "SKIP_CLOSEST_HIT_SHADER": 8,
    "CULL_BACK_FACING_TRIANGLES": 16,
    "CULL_FRONT_FACING_TRIANGLES": 32,
    "CULL_OPAQUE": 64,
    "CULL_NO_OPAQUE": 128,
    "SKIP_TRIANGLES": 256,
    "SKIP_AABBS": 512,
}
# (bitflags method, number of arguments) -> its CrossGL on the bits.
_RAY_FLAGS_METHODS = {
    ("bits", 0): "{0}",
    ("is_empty", 0): "({0} == 0u)",
    ("contains", 1): "(({0} & {1}) == {1})",
    ("intersects", 1): "(({0} & {1}) != 0u)",
    ("union", 1): "({0} | {1})",
}
# trace_ray's arguments between the flags and the ray, and the RayDesc members the ray's four fill.
_TRACE_ARGUMENTS = 10
_RAY_MEMBERS = ("Origin", "TMin", "Direction", "TMax")


def is_ray_flags_method(name):
    return any(name == method for method, _count in _RAY_FLAGS_METHODS)


class RustRayStageMixin:
    """Writes the interface and the calls of ray tracing entry points."""

    def start_ray_program(self):
        """Forget the ray tracing declarations of the last program."""
        self.program_resources = {}
        self.ray_descriptions = 0
        self.in_ray_stage = False
        self.program_reports_attributes = any(
            "intersection" in self.spirv_attribute_args(func)
            and any(
                "hit_attribute" in self.spirv_attribute_args(param)
                for param in getattr(func, "params", None) or []
            )
            for func in self.function_definitions.values()
        )

    def ray_flag_constant(self, type_path, name):
        """The value of ``RayFlags::<name>``, else ``None``."""
        if name not in _RAY_FLAGS or not self.is_ray_flags(type_path):
            return None
        return f"{_RAY_FLAGS[name]}u"

    def is_ray_flags(self, param_type):
        name = str(param_type).rsplit("::", 1)[-1]
        return name == "RayFlags" and name not in self.struct_member_types

    def format_ray_flags_call(self, method_name, obj, args, receiver_type):
        """CrossGL for a method the ``bitflags`` crate gives ``RayFlags``, else ``None``."""
        form = _RAY_FLAGS_METHODS.get((method_name, len(args)))
        if form is None or not self.is_ray_flags(receiver_type):
            return None
        return form.format(obj, *args)

    def ray_flags_from_bits(self, function_name, args):
        """``RayFlags::from_bits_retain(x)`` and ``RayFlags::empty()`` as a ``uint``, or ``None``."""
        type_path, _separator, name = self.resolve_imported_module_path(
            function_name
        ).rpartition("::")
        if not self.is_ray_flags(type_path):
            return None
        if name == "from_bits_retain" and len(args) == 1:
            return args[0]
        return "0u" if name == "empty" and not args else None

    def is_acceleration_structure(self, param_type):
        return str(self.map_type(param_type)) == _ACCELERATION_STRUCTURE

    def bind_ray_stage_parameter(
        self, param, param_type, name, semantic, shader_type, used_names
    ):
        """``(name the body uses, parameter declaration or None)`` of a ray stage's entry parameter ``param``.

        ``None`` when the parameter is not one of a ray tracing stage, or is one this module gives no meaning.
        """
        args = self.spirv_attribute_args(param)
        if shader_type in (None, "compute", "vertex", "fragment") or (
            shader_type not in RAY_STAGES
        ):
            return None
        declarator = self.format_typed_declarator(param_type, name)
        if "incoming_ray_payload" in args:
            return name, f"inout {declarator} @ payload"
        if "incoming_callable_data" in args:
            return name, f"inout {declarator} @ callable_data"
        if "ray_payload" in args or "callable_data" in args:
            self.entry_prologue.append(f"{declarator};")
            return name, None
        if "hit_attribute" in args:
            return self._hit_attribute(param, param_type, name, declarator, shader_type)
        for arg in args:
            if arg in _INTRINSICS:
                return self._ray_builtin(param, param_type, name, arg)
        if "shader_record_buffer" in args:
            semantic = " @ glsl_buffer_block(shaderRecordEXT)"
        elif self.is_acceleration_structure(param_type) or (
            "storage_buffer" in args
            or "uniform" in args
            or "binding" in args
            or "descriptor_set" in args
        ):
            if "uniform" in args:
                declarator = f"uniform {declarator}"
            image_format = self.entry_image_format(param)
            if image_format:
                semantic = f" @ {image_format}{semantic}"
        else:
            return None
        return self._program_variable(
            param_type, name, declarator, semantic, used_names
        )

    def _hit_attribute(self, param, param_type, name, declarator, shader_type):
        mapped = str(self.map_type(param_type))
        if shader_type == "intersection":
            if mapped not in self.struct_member_types:
                self.refuse_import(
                    f"hit attribute '{param.name}' is a {mapped}; ReportHit takes a structure"
                )
            self.entry_hit_attribute = name
            self.entry_prologue.append(f"{declarator};")
            return name, None
        if mapped == "vec2":
            return (
                f"{name}.barycentrics",
                f"in {_TRIANGLE_ATTRIBUTES} {name} @ hit_attribute",
            )
        return name, f"in {declarator} @ hit_attribute"

    def _ray_builtin(self, param, param_type, name, builtin):
        intrinsic, type_name = _INTRINSICS[builtin]
        mapped = str(self.map_type(param_type))
        if mapped == type_name and not getattr(param, "is_mutable", False):
            return f"{intrinsic}()", None
        if mapped != type_name and not {mapped, type_name} <= {"int", "uint"}:
            self.refuse_import(
                f"stage interface: '{param.name}' is {builtin}, a {type_name}, and has the type {mapped}"
            )
            return name, None
        self.entry_prologue.append(f"{mapped} {name} = {mapped}({intrinsic}());")
        return name, None

    def _program_variable(self, param_type, name, declarator, semantic, used_names):
        """Declare a resource at program scope. Two entry points that declare it alike share the declaration."""
        declared = self.program_resources
        declaration = f"{declarator}{semantic};"
        previous = declared.get(name)
        if previous is not None and previous != declaration:
            unique = self.crossgl_identifier(name, used_names | set(declared))
            declaration = re.sub(
                rf"\b{re.escape(name)}\b", unique, declaration, count=1
            )
            name = unique
        if declared.get(name) != declaration:
            declared[name] = declaration
            self.entry_program_declarations.append(declaration)
        used_names.add(name)
        return name, None

    def ray_trace_statement(self, node, indent_str):
        """The statements of ``scene.trace_ray(...)``, else ``None``."""
        callee = getattr(node, "name", None)
        if getattr(callee, "member", None) != "trace_ray":
            return None
        receiver = self.infer_value_type(callee.object)
        if receiver is None or not self.is_acceleration_structure(receiver):
            return None
        if len(node.args) != _TRACE_ARGUMENTS:
            self.refuse_import(f"trace_ray takes {_TRACE_ARGUMENTS} arguments")
            return ""
        scene = self.generate_expression(callee.object)
        arguments = [self.generate_expression(argument) for argument in node.args]
        ray, lines = self.ray_description(arguments[5:9])
        flags, mask, offset, stride, miss = arguments[:5]
        lines.append(
            f"TraceRay({scene}, {flags}, {mask}, {offset}, {stride}, {miss}, {ray}, {arguments[9]});"
        )
        return "".join(f"{indent_str}{line}\n" for line in lines)

    def ray_description(self, values):
        """``(name, statements)`` of a ``RayDesc`` of the origin, tmin, direction and tmax ``values``."""
        self.ray_descriptions += 1
        ray = f"_rust_ray_{self.ray_descriptions}"
        lines = [f"RayDesc {ray};"]
        lines += [
            f"{ray}.{member} = {value};" for member, value in zip(_RAY_MEMBERS, values)
        ]
        return ray, lines

    def report_intersection_arguments(self, args):
        """``ReportHit``'s arguments: the distance, the hit kind and the stage's hit attribute, when it has one."""
        if self.entry_hit_attribute:
            return [*args, self.entry_hit_attribute]
        if self.program_reports_attributes and not self.in_ray_stage:
            self.refuse_import(
                "report_intersection in a function other than the entry point: CrossGL's ReportHit takes the hit "
                "attribute, which only the entry point can name"
            )
        return list(args)
