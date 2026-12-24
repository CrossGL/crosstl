"""Stage, enum and generic-function checks of the HIP generator: unsupported stages, ray, geometry, tessellation and mesh stage detection, and the emulation helpers those stages need."""

from ..ast import StructNode
from .enum_utils import (
    collect_enum_struct_variant_fields,
    collect_enum_type_names,
    collect_enum_variant_constants,
    collect_enum_variant_constructor_fields,
    collect_enum_variant_constructors,
    collect_generic_enum_specialization_member_types,
    collect_generic_enum_specializations,
    collect_generic_enum_struct_definitions,
    collect_generic_enum_variant_constants,
    collect_plain_enums,
    collect_struct_payload_enums,
    enum_struct_fields,
)
from .generic_function_utils import (
    collect_unresolved_generic_function_call_names,
    iter_function_nodes,
    raise_unresolved_generic_function_call,
)
from .generic_struct_utils import (
    collect_generic_struct_definitions,
    collect_generic_struct_specialization_member_types,
    collect_generic_struct_specializations,
    generic_struct_member_type_name,
)
from .kernel_only_stages import (
    NON_KERNEL_STAGES,
    refuse_non_kernel_stages,
)
from .stage_utils import (
    normalize_stage_name,
    stage_matches,
)


class HipStageCheckMixin:
    """Stage check members of ``HipCodeGen``."""

    def fused_multiply_add_result_type(self, raw_args):
        if len(raw_args) != 3:
            return None

        scalar_result_type = None
        for raw_arg in raw_args:
            arg_type = self.expression_result_type(raw_arg)
            if self.vector_type_info(arg_type) is not None:
                return arg_type
            component_type = self.scalar_component_type(arg_type)
            if component_type == "double":
                scalar_result_type = "double"
            elif component_type == "float" and scalar_result_type is None:
                scalar_result_type = "float"
        return scalar_result_type

    def reject_unsupported_generic_functions(self, ast_node):
        """Reject generic functions before emitting non-compilable HIP code."""
        functions = list(iter_function_nodes(ast_node)) + list(
            (self.generic_function_specializations or {}).values()
        )
        unresolved = collect_unresolved_generic_function_call_names(self, functions)
        if unresolved:
            raise_unresolved_generic_function_call(self, unresolved[0], "HIP")

    def setup_enum_and_generic_metadata(self, ast_node):
        """Collect enum and concrete generic type metadata used by HIP lowering."""
        structs = list(getattr(ast_node, "structs", []) or [])
        for stage in (getattr(ast_node, "stages", {}) or {}).values():
            structs.extend(getattr(stage, "local_structs", []) or [])
        self.structs_by_name = {
            node.name: node
            for node in structs
            if isinstance(node, StructNode) and getattr(node, "name", None)
        }
        self.generic_enum_struct_definitions = collect_generic_enum_struct_definitions(
            structs
        )
        self.generic_struct_definitions = collect_generic_struct_definitions(
            structs,
            excluded_names=set(self.generic_enum_struct_definitions),
        )
        self.generic_enum_specializations = collect_generic_enum_specializations(
            ast_node,
            self.generic_enum_struct_definitions,
            self.type_name_string,
        )
        self.generic_struct_specializations = collect_generic_struct_specializations(
            ast_node,
            self.generic_struct_definitions,
            self.type_name_string,
        )
        self.plain_enums = collect_plain_enums(structs)
        self.struct_payload_enums = collect_struct_payload_enums(structs)
        self.enum_type_names = collect_enum_type_names(self.plain_enums)
        self.enum_struct_type_names = (
            collect_enum_type_names(self.struct_payload_enums)
            | set(self.generic_enum_struct_definitions)
            | {
                specialization["struct_name"]
                for specialization in self.generic_enum_specializations.values()
            }
        )
        self.enum_struct_variant_fields = collect_enum_struct_variant_fields(
            self.struct_payload_enums
        )
        self.enum_variant_constructors = collect_enum_variant_constructors(
            self.struct_payload_enums
        )
        self.enum_variant_constructor_fields = collect_enum_variant_constructor_fields(
            self.struct_payload_enums
        )
        self.enum_variant_constants = {
            **collect_enum_variant_constants(
                self.plain_enums + self.struct_payload_enums
            ),
            **collect_generic_enum_variant_constants(
                self.generic_enum_struct_definitions
            ),
        }
        self.struct_member_types.update(
            self.generic_struct_definition_member_types(self.generic_struct_definitions)
        )
        self.struct_member_types.update(
            self.enum_payload_struct_member_types(self.struct_payload_enums)
        )
        self.struct_member_types.update(
            collect_generic_enum_specialization_member_types(
                self,
                self.generic_enum_specializations,
            )
        )
        self.struct_member_types.update(
            collect_generic_struct_specialization_member_types(
                self,
                self.generic_struct_specializations,
            )
        )

    def enum_payload_struct_member_types(self, enums):
        member_types = {}
        for enum in enums or []:
            fields = {"variant": "int"}
            for field_name, field_type in enum_struct_fields(enum) or []:
                fields[field_name] = self.type_name_string(field_type)
            member_types[enum.name] = fields
        return member_types

    def generic_struct_definition_member_types(self, definitions):
        member_types = {}
        for name, definition in (definitions or {}).items():
            member_types[name] = {
                member.name: generic_struct_member_type_name(
                    member,
                    self.type_name_string,
                )
                for member in definition["members"]
            }
        return member_types

    def unsupported_stage_types(self):
        return NON_KERNEL_STAGES

    def hip_ray_stage_names(self):
        return {
            "ray_any_hit",
            "ray_callable",
            "ray_closest_hit",
            "ray_generation",
            "ray_intersection",
            "ray_miss",
        }

    def hip_ray_stage_metadata_name(self, stage_name):
        return {
            "ray_any_hit": "any_hit",
            "ray_callable": "callable",
            "ray_closest_hit": "closest_hit",
            "ray_generation": "ray_generation",
            "ray_intersection": "intersection",
            "ray_miss": "miss",
        }[
            stage_name
        ]  # only called for hip_ray_stage_names(), which this table covers

    def has_geometry_stage(self, ast_node, target_stage=None):
        if not stage_matches(target_stage, "geometry"):
            return False

        return self.has_stage(ast_node, "geometry")

    def has_tessellation_stage(self, ast_node, target_stage=None):
        if not (
            stage_matches(target_stage, "tessellation_control")
            or stage_matches(target_stage, "tessellation_evaluation")
        ):
            return False

        return self.has_stage(ast_node, "tessellation_control") or self.has_stage(
            ast_node, "tessellation_evaluation"
        )

    def hip_mesh_task_stage_names(self):
        return {"mesh", "task", "object", "amplification"}

    def has_mesh_task_stage(self, ast_node, target_stage=None):
        stage_names = self.hip_mesh_task_stage_names()
        if target_stage is not None and not any(
            stage_matches(target_stage, stage_name) for stage_name in stage_names
        ):
            return False

        return any(self.has_stage(ast_node, stage_name) for stage_name in stage_names)

    def has_stage(self, ast_node, stage_name):
        for stage_type in getattr(ast_node, "stages", {}) or {}:
            if normalize_stage_name(stage_type) == stage_name:
                return True

        for func in getattr(ast_node, "functions", []) or []:
            qualifiers = list(getattr(func, "qualifiers", []) or [])
            qualifier = getattr(func, "qualifier", None)
            if qualifier:
                qualifiers.append(qualifier)
            if any(
                normalize_stage_name(qualifier) == stage_name
                for qualifier in qualifiers
            ):
                return True

        return False

    def generate_hip_geometry_stream_helpers(self):
        return (
            "template <typename T>\n"
            "struct CglHipPointStream {\n"
            "    __device__ void Append(const T& value) { (void)value; }\n"
            "    __device__ void RestartStrip() { }\n"
            "};\n\n"
            "template <typename T>\n"
            "struct CglHipLineStream {\n"
            "    __device__ void Append(const T& value) { (void)value; }\n"
            "    __device__ void RestartStrip() { }\n"
            "};\n\n"
            "template <typename T>\n"
            "struct CglHipTriangleStream {\n"
            "    __device__ void Append(const T& value) { (void)value; }\n"
            "    __device__ void RestartStrip() { }\n"
            "};\n"
        )

    def generate_hip_tessellation_patch_helpers(self):
        return (
            "template <typename T, int N>\n"
            "struct CglHipInputPatch {\n"
            "    T data[N];\n"
            "    __device__ const T& operator[](int index) const { return data[index]; }\n"
            "    __device__ T& operator[](int index) { return data[index]; }\n"
            "};\n\n"
            "template <typename T, int N>\n"
            "struct CglHipOutputPatch {\n"
            "    T data[N];\n"
            "    __device__ const T& operator[](int index) const { return data[index]; }\n"
            "    __device__ T& operator[](int index) { return data[index]; }\n"
            "};\n"
        )

    def generate_hip_mesh_task_helpers(self):
        return (
            "__device__ inline void cgl_hip_set_mesh_output_counts(\n"
            "    unsigned int vertex_count, unsigned int primitive_count)\n"
            "{\n"
            "    (void)vertex_count;\n"
            "    (void)primitive_count;\n"
            "}\n\n"
            "__device__ inline void cgl_hip_dispatch_mesh(\n"
            "    unsigned int group_count_x,\n"
            "    unsigned int group_count_y,\n"
            "    unsigned int group_count_z)\n"
            "{\n"
            "    (void)group_count_x;\n"
            "    (void)group_count_y;\n"
            "    (void)group_count_z;\n"
            "}\n\n"
            "template <typename Payload>\n"
            "__device__ inline void cgl_hip_dispatch_mesh(\n"
            "    unsigned int group_count_x,\n"
            "    unsigned int group_count_y,\n"
            "    unsigned int group_count_z,\n"
            "    const Payload& payload)\n"
            "{\n"
            "    (void)group_count_x;\n"
            "    (void)group_count_y;\n"
            "    (void)group_count_z;\n"
            "    (void)payload;\n"
            "}\n"
        )

    def validate_supported_stage_types(self, ast_node, target_stage=None):
        unsupported_stages = set()
        for stage_type in getattr(ast_node, "stages", {}) or {}:
            stage_name = normalize_stage_name(stage_type)
            if stage_name in self.unsupported_stage_types() and stage_matches(
                target_stage, stage_name
            ):
                unsupported_stages.add(stage_name)

        for func in getattr(ast_node, "functions", []) or []:
            for qualifier in getattr(func, "qualifiers", []) or []:
                stage_name = normalize_stage_name(qualifier)
                if stage_name in self.unsupported_stage_types() and stage_matches(
                    target_stage, stage_name
                ):
                    unsupported_stages.add(stage_name)

        refuse_non_kernel_stages("hip", "HIP", unsupported_stages)
