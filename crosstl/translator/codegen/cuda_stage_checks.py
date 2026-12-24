"""Stage and generic-function checks of the CUDA generator: unsupported stages, ray, geometry, tessellation and mesh stage detection, and the emulation helpers those stages need."""

import re

from ..refusals import CudaRefusal
from .generic_function_utils import (
    collect_unresolved_generic_function_call_names,
    generic_function_parameters,
    iter_function_nodes,
    raise_unresolved_generic_function_call,
)
from .kernel_only_stages import (
    NON_KERNEL_STAGES,
    refuse_non_kernel_stages,
)
from .stage_utils import (
    normalize_stage_name,
    stage_matches,
)


class CudaStageCheckMixin:
    """Stage check members of ``CudaCodeGen``."""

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
        """Reject generic functions before emitting non-compilable CUDA code."""
        functions = list(iter_function_nodes(ast_node)) + list(
            (self.generic_function_specializations or {}).values()
        )
        unresolved = collect_unresolved_generic_function_call_names(self, functions)
        if unresolved:
            raise_unresolved_generic_function_call(self, unresolved[0], "CUDA")

    def reject_unresolved_generic_output(self, result):
        specialized_source_names = {
            key[0]
            for key in self.generic_function_specializations or {}
            if isinstance(key, tuple) and key
        }
        generic_names = {
            param
            for funcs in (self.generic_function_definitions or {}).values()
            for func in funcs
            if getattr(func, "name", None) not in specialized_source_names
            for param in generic_function_parameters(func)
        }
        for name in sorted(generic_names):
            if re.search(rf"\b{re.escape(name)}\b", result):
                raise CudaRefusal(
                    "CUDA codegen cannot emit unresolved generic parameter "
                    f"'{name}'; specialize generic declarations before CUDA "
                    "generation"
                )

    def unsupported_stage_types(self):
        return NON_KERNEL_STAGES

    def cuda_ray_stage_names(self):
        return {
            "ray_any_hit",
            "ray_callable",
            "ray_closest_hit",
            "ray_generation",
            "ray_intersection",
            "ray_miss",
        }

    def cuda_ray_stage_metadata_name(self, stage_name):
        return {
            "ray_any_hit": "any_hit",
            "ray_callable": "callable",
            "ray_closest_hit": "closest_hit",
            "ray_generation": "ray_generation",
            "ray_intersection": "intersection",
            "ray_miss": "miss",
        }[
            stage_name
        ]  # only called for cuda_ray_stage_names(), which this table covers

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

    def cuda_mesh_task_stage_names(self):
        return {"mesh", "task", "object", "amplification"}

    def has_mesh_task_stage(self, ast_node, target_stage=None):
        stage_names = self.cuda_mesh_task_stage_names()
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

    def cuda_enum_variant_has_payload(self, variant):
        return bool(getattr(variant, "data", None) or getattr(variant, "fields", None))

    def generate_cuda_geometry_stream_helpers(self):
        return (
            "template <typename T>\n"
            "struct CglCudaPointStream {\n"
            "    __device__ void Append(const T& value) { (void)value; }\n"
            "    __device__ void RestartStrip() { }\n"
            "};\n\n"
            "template <typename T>\n"
            "struct CglCudaLineStream {\n"
            "    __device__ void Append(const T& value) { (void)value; }\n"
            "    __device__ void RestartStrip() { }\n"
            "};\n\n"
            "template <typename T>\n"
            "struct CglCudaTriangleStream {\n"
            "    __device__ void Append(const T& value) { (void)value; }\n"
            "    __device__ void RestartStrip() { }\n"
            "};\n\n"
        )

    def generate_cuda_tessellation_patch_helpers(self):
        return (
            "template <typename T, int N>\n"
            "struct CglCudaInputPatch {\n"
            "    T data[N];\n"
            "    __device__ const T& operator[](int index) const { return data[index]; }\n"
            "    __device__ T& operator[](int index) { return data[index]; }\n"
            "};\n\n"
            "template <typename T, int N>\n"
            "struct CglCudaOutputPatch {\n"
            "    T data[N];\n"
            "    __device__ const T& operator[](int index) const { return data[index]; }\n"
            "    __device__ T& operator[](int index) { return data[index]; }\n"
            "};\n\n"
        )

    def generate_cuda_mesh_task_helpers(self):
        return (
            "__device__ inline void cgl_cuda_set_mesh_output_counts(\n"
            "    unsigned int vertex_count, unsigned int primitive_count)\n"
            "{\n"
            "    (void)vertex_count;\n"
            "    (void)primitive_count;\n"
            "}\n\n"
            "__device__ inline void cgl_cuda_dispatch_mesh(\n"
            "    unsigned int group_count_x,\n"
            "    unsigned int group_count_y,\n"
            "    unsigned int group_count_z)\n"
            "{\n"
            "    (void)group_count_x;\n"
            "    (void)group_count_y;\n"
            "    (void)group_count_z;\n"
            "}\n\n"
            "template <typename Payload>\n"
            "__device__ inline void cgl_cuda_dispatch_mesh(\n"
            "    unsigned int group_count_x,\n"
            "    unsigned int group_count_y,\n"
            "    unsigned int group_count_z,\n"
            "    const Payload& payload)\n"
            "{\n"
            "    (void)group_count_x;\n"
            "    (void)group_count_y;\n"
            "    (void)group_count_z;\n"
            "    (void)payload;\n"
            "}\n\n"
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

        refuse_non_kernel_stages("cuda", "CUDA", unsupported_stages)
