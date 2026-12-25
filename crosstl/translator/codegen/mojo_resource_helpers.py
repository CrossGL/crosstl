"""Helper functions the Mojo generator emits for resources, ray tracing, stage streams and buffers."""

import re

from .mojo_tables import (
    MOJO_DTYPE_INFO,
    MOJO_TYPED_BUFFER_RESOURCE_TYPES,
)


class MojoResourceHelperMixin:
    """Resource-helper members of ``MojoCodeGen``."""

    def require_math_helper(self, name, arguments):
        """Emit the helper ``name``, and its ``Float64`` or ``Float16`` form when an argument has those elements."""
        self.required_math_helpers.add(name)
        for argument in arguments:
            info = self.vector_type_info(self.expression_result_type(argument))
            bits = info[0][-2:] if info is not None and "float" in info[0] else "32"
            if bits != "32":
                self.required_math_helper_bits.setdefault(bits, set()).add(name)

    def generate_math_helpers(self):
        """The required helpers for ``Float32``, then for the other element types they are called with."""
        code = "".join(
            map(self.generate_math_helper, sorted(self.required_math_helpers))
        )
        for bits, names in sorted(self.required_math_helper_bits.items()):
            names = sorted(self.expanded_math_helpers(names) - {"round_even"})
            text = "".join(map(self.generate_math_helper, names))
            code += text.replace("Float32", f"Float{bits}").replace(
                "float32", f"float{bits}"
            )
        return code

    def expanded_math_helpers(self, helpers):
        expanded = set(helpers)
        if {"magnitude", "normalize", "reflect", "refract"} & expanded:
            expanded.add("dot_product")
        if "normalize" in expanded:
            expanded.add("magnitude")
        return expanded

    def generate_builtin_placeholder(self, name, type_name):
        return self.generate_zero_initialized_variable(name, type_name)

    def generate_gpu_builtin_placeholder(self, name, type_name, emitted_types):
        # Every function that reads a GPU index declares it as a local (mojo_kernel_arguments); one still missing
        # would be a zero-valued module-scope variable, which Mojo rejects.
        self.refuse_mojo_module_variable(name, "a GPU index built-in")

    def generate_ray_helpers(self):
        code = "# CrossGL ray tracing placeholders\n"
        if "RayDesc" not in self.struct_types:
            code += (
                "@value\n"
                "struct RayDesc:\n"
                "    var origin: SIMD[DType.float32, 4]\n"
                "    var t_min: Float32\n"
                "    var direction: SIMD[DType.float32, 4]\n"
                "    var t_max: Float32\n\n"
            )
        if "RayQuery" not in self.struct_types:
            code += "@value\nstruct RayQuery:\n    pass\n\n"
        if "BuiltInTriangleIntersectionAttributes" not in self.struct_types:
            code += (
                "@value\n"
                "struct BuiltInTriangleIntersectionAttributes:\n"
                "    var barycentrics: SIMD[DType.float32, 2]\n\n"
            )

        if "ray_launch_id" in self.required_ray_helpers:
            code += (
                "def ray_launch_id() -> SIMD[DType.uint32, 4]:\n"
                "    return SIMD[DType.uint32, 4](0, 0, 0, 0)\n\n"
            )
        if "ray_launch_size" in self.required_ray_helpers:
            code += (
                "def ray_launch_size() -> SIMD[DType.uint32, 4]:\n"
                "    return SIMD[DType.uint32, 4](0, 0, 0, 0)\n\n"
            )
        for helper_name, return_type, return_value in [
            ("ray_hit_t", "Float32", "0.0"),
            ("ray_hit_kind", "UInt32", "0"),
            ("ray_t_min", "Float32", "0.0"),
            ("ray_incoming_flags", "UInt32", "0"),
            ("ray_instance_custom_index", "UInt32", "0"),
            ("ray_geometry_index", "UInt32", "0"),
        ]:
            if helper_name in self.required_ray_helpers:
                code += f"def {helper_name}() -> {return_type}:\n"
                code += f"    return {return_value}\n\n"
        for helper_name in [
            "ray_world_origin",
            "ray_world_direction",
            "ray_object_origin",
            "ray_object_direction",
        ]:
            if helper_name in self.required_ray_helpers:
                code += f"def {helper_name}() -> SIMD[DType.float32, 4]:\n"
                code += "    return SIMD[DType.float32, 4](0.0, 0.0, 0.0, 0.0)\n\n"

        if "trace_ray" in self.required_ray_helpers:
            code += (
                "def trace_ray[AS: AnyType, Flags: AnyType, Mask: AnyType, "
                "HitGroup: AnyType, Multiplier: AnyType, Miss: AnyType, "
                "Ray: AnyType, Payload: AnyType](scene: AS, flags: Flags, "
                "mask: Mask, hit_group: HitGroup, multiplier: Multiplier, "
                "miss: Miss, ray: Ray, payload: Payload):\n"
                "    pass\n\n"
            )
        if "call_shader" in self.required_ray_helpers:
            code += (
                "def call_shader[Index: AnyType, Data: AnyType](index: Index, "
                "data: Data):\n"
                "    pass\n\n"
            )
        if "report_hit" in self.required_ray_helpers:
            code += (
                "def report_hit[Distance: AnyType, Kind: AnyType, Attributes: AnyType]"
                "(distance: Distance, kind: Kind, attributes: Attributes) -> Bool:\n"
                "    return False\n\n"
            )
        if "ignore_hit" in self.required_ray_helpers:
            code += "def ignore_hit():\n    pass\n\n"
        if "accept_hit_and_end_search" in self.required_ray_helpers:
            code += "def accept_hit_and_end_search():\n    pass\n\n"

        for helper_name in sorted(self.required_ray_helpers):
            if not helper_name.startswith("ray_query_"):
                continue
            return_type = "Bool" if helper_name == "ray_query_proceed" else "UInt32"
            return_value = "False" if return_type == "Bool" else "0"
            code += (
                f"def {helper_name}[Query: AnyType](query: Query) -> {return_type}:\n"
                f"    return {return_value}\n\n"
            )
        return code + "\n"

    def generate_buffer_resource_type(self, buffer_type):
        if buffer_type in MOJO_TYPED_BUFFER_RESOURCE_TYPES:
            return f"@value\nstruct {buffer_type}[T: AnyType]:\n    pass\n\n"
        return f"@value\nstruct {buffer_type}:\n    pass\n\n"

    def generate_geometry_stream_helper(self, stream_name):
        return (
            f"@value\n"
            f"struct CrossGLMojo{stream_name}[T: AnyType]:\n"
            f"    def Append(self, value: T):\n"
            f"        pass\n"
            f"    def RestartStrip(self):\n"
            f"        pass\n\n"
        )

    def generate_tessellation_patch_helper(self, patch_name):
        return (
            f"@value\n"
            f"struct CrossGLMojo{patch_name}[T: CollectionElement, N: Int]:\n"
            f"    var data: Array[T, N]\n"
            f"    def __getitem__(self, index: Int) -> T:\n"
            f"        return self.data[index]\n"
            f"    def __getitem__(self, index: Int32) -> T:\n"
            f"        return self.data[Int(index)]\n"
            f"    def __getitem__(self, index: UInt32) -> T:\n"
            f"        return self.data[Int(index)]\n"
            f"    def __setitem__(mut self, index: Int, value: T):\n"
            f"        self.data[index] = value\n\n"
            f"    def __setitem__(mut self, index: Int32, value: T):\n"
            f"        self.data[Int(index)] = value\n"
            f"    def __setitem__(mut self, index: UInt32, value: T):\n"
            f"        self.data[Int(index)] = value\n\n"
        )

    def generate_set_mesh_output_counts_helper(self):
        return (
            "def _crossgl_set_mesh_output_counts[Vertices: AnyType, "
            "Primitives: AnyType](vertices: Vertices, primitives: Primitives):\n"
            "    pass\n\n"
        )

    def generate_buffer_load_helper(self, buffer_type, element_type):
        element_type = self.buffer_helper_element_type(buffer_type, element_type)
        element_mojo_type = self.map_type(element_type)
        buffer_mojo_type = self.mapped_buffer_type(buffer_type, element_type)
        zero_value = self.zero_value_for_type(element_type)
        code = ""
        for index_type in ("Int32", "UInt32"):
            code += (
                f"def buffer_load(buffer: {buffer_mojo_type}, "
                f"index: {index_type}) -> {element_mojo_type}:\n"
            )
            code += f"    return {zero_value}\n\n"
        return code

    def generate_buffer_store_helper(self, buffer_type, element_type):
        element_type = self.buffer_helper_element_type(buffer_type, element_type)
        element_mojo_type = self.map_type(element_type)
        buffer_mojo_type = self.mapped_buffer_type(buffer_type, element_type)
        code = ""
        for index_type in ("Int32", "UInt32"):
            code += (
                f"def buffer_store(buffer: {buffer_mojo_type}, "
                f"index: {index_type}, value: {element_mojo_type}):\n"
            )
            code += "    pass\n\n"
        return code

    def generate_buffer_append_helper(self, buffer_type, element_type):
        element_mojo_type = self.map_type(element_type)
        buffer_mojo_type = self.mapped_buffer_type(buffer_type, element_type)
        code = f"def buffer_append(buffer: {buffer_mojo_type}, value: {element_mojo_type}):\n"
        code += "    pass\n\n"
        return code

    def generate_buffer_consume_helper(self, buffer_type, element_type):
        element_mojo_type = self.map_type(element_type)
        buffer_mojo_type = self.mapped_buffer_type(buffer_type, element_type)
        code = (
            f"def buffer_consume(buffer: {buffer_mojo_type}) -> {element_mojo_type}:\n"
        )
        code += f"    return {self.zero_value_for_type(element_type)}\n\n"
        return code

    def generate_buffer_dimensions_helper(self, buffer_type, element_type):
        buffer_mojo_type = self.mapped_buffer_type(buffer_type, element_type)
        code = f"def buffer_dimensions(buffer: {buffer_mojo_type}) -> SIMD[DType.int32, 2]:\n"
        code += "    return SIMD[DType.int32, 2](0, 0)\n\n"
        for dimensions_type in ("Int32", "UInt32"):
            code += (
                f"def buffer_dimensions(buffer: {buffer_mojo_type}, "
                f"dimensions: {dimensions_type}):\n"
            )
            code += "    pass\n\n"
            code += (
                f"def buffer_dimensions(buffer: {buffer_mojo_type}, "
                f"dimensions: {dimensions_type}, stride: {dimensions_type}):\n"
            )
            code += "    pass\n\n"
        return code

    def generate_byte_address_vector_load_helper(self, buffer_type, width):
        vector_type = self.byte_address_vector_mojo_type(width)
        zero_value = self.byte_address_vector_zero_value(width)
        code = ""
        for index_type in ("Int32", "UInt32"):
            code += (
                f"def buffer_load{width}(buffer: {buffer_type}, "
                f"index: {index_type}) -> {vector_type}:\n"
            )
            code += f"    return {zero_value}\n\n"
        return code

    def generate_byte_address_vector_store_helper(self, buffer_type, width):
        vector_type = self.byte_address_vector_mojo_type(width)
        code = ""
        for index_type in ("Int32", "UInt32"):
            code += (
                f"def buffer_store{width}(buffer: {buffer_type}, "
                f"index: {index_type}, value: {vector_type}):\n"
            )
            code += "    pass\n\n"
        return code

    def generate_reinterpret_helper(self, func_name, arg_type, return_type):
        code = f"def {func_name}(value: {arg_type}) -> {return_type}:\n"
        return_match = re.fullmatch(r"SIMD\[(DType\.\w+), (\d+)\]", return_type)
        if arg_type.startswith("SIMD[") and return_match is not None:
            code += (
                f"    return bitcast[{return_match.group(1)}, "
                f"{return_match.group(2)}](value)\n\n"
            )
            return code
        scalar_dtype = {
            "Float32": "DType.float32",
            "Int32": "DType.int32",
            "UInt32": "DType.uint32",
            "Int16": "DType.int16",
            "UInt16": "DType.uint16",
            "Float16": "DType.float16",
            "Int64": "DType.int64",
            "Float64": "DType.float64",
        }.get(return_type)
        if scalar_dtype is not None:
            code += f"    return bitcast[{scalar_dtype}](value)\n\n"
            return code
        code += f"    return {return_type}(value)\n\n"
        return code

    def generate_resource_size_helper(self, helper_name, resource_type):
        return_type = self.resource_size_return_type(resource_type)
        size_value = self.resource_size_expression(resource_type)
        if helper_name == "texture_size":
            lod_size_value = self.resource_size_expression(resource_type, lod="lod")
            code = f"def texture_size(tex: {resource_type}) -> {return_type}:\n"
            code += f"    return {size_value}\n\n"
            code += f"def texture_size(tex: {resource_type}, lod: Int32) -> {return_type}:\n"
            code += f"    return {lod_size_value}\n\n"
            return code

        code = f"def image_size(image: {resource_type}) -> {return_type}:\n"
        code += (
            f"    return {self.resource_size_expression(resource_type, 'image')}\n\n"
        )
        return code

    def generate_mip_dimension_helper(self):
        return (
            "def _crossgl_mip_dimension(value: Int32, lod: Int32) -> Int32:\n"
            "    if value <= 0:\n"
            "        return 0\n"
            "    var scaled = value\n"
            "    var level = lod\n"
            "    while level > 0:\n"
            "        if scaled > 1:\n"
            "            scaled = scaled >> 1\n"
            "        level -= 1\n"
            "    return scaled\n\n"
        )

    def resource_size_expression(self, resource_type, parameter_name="tex", lod=None):
        return_type = self.resource_size_return_type(resource_type)
        base_type = self.image_resource_base_type(resource_type)

        def component(field_name, mip_scaled=False):
            value = f"{parameter_name}.{field_name}"
            if lod is not None and mip_scaled:
                return f"_crossgl_mip_dimension({value}, {lod})"
            return value

        if return_type == "Int32":
            return component("width", mip_scaled=True)

        vector_match = re.fullmatch(r"SIMD\[DType\.int32, (\d+)\]", return_type)
        if not vector_match:
            return self.zero_mojo_value(return_type)

        width = int(vector_match.group(1))
        if width == 2:
            if "1DArray" in base_type:
                components = [
                    component("width", mip_scaled=True),
                    component("depth_or_layers"),
                ]
            else:
                components = [
                    component("width", mip_scaled=True),
                    component("height", mip_scaled=True),
                ]
        else:
            depth_is_mip_dimension = base_type == "Texture3D"
            components = [
                component("width", mip_scaled=True),
                component("height", mip_scaled=True),
                component("depth_or_layers", mip_scaled=depth_is_mip_dimension),
                "0",
            ]
        return f"{return_type}({', '.join(components)})"

    def generate_resource_query_levels_helper(self, resource_type):
        code = f"def texture_query_levels(tex: {resource_type}) -> Int32:\n"
        code += "    return tex.levels\n\n"
        return code

    def generate_resource_sample_count_helper(self, helper_name, resource_type):
        parameter_name = "image" if helper_name == "image_samples" else "tex"
        code = f"def {helper_name}({parameter_name}: {resource_type}) -> Int32:\n"
        code += f"    return {parameter_name}.samples\n\n"
        return code

    def is_multisample_resource_type(self, resource_type):
        return "MS" in resource_type

    def is_shadow_resource_type(self, resource_type):
        return isinstance(resource_type, str) and resource_type.endswith("Shadow")

    def is_texture_resource_type(self, resource_type):
        return isinstance(resource_type, str) and resource_type.startswith("Texture")

    def is_image_resource_type(self, resource_type):
        return isinstance(resource_type, str) and resource_type.startswith(
            ("Image", "IImage", "UImage")
        )

    def resource_sample_return_type(self, resource_type):
        return self.map_type(self.texture_result_type_name(resource_type))

    def texture_result_type_name(self, resource_type):
        typed_info = self.typed_texture_resource_info(resource_type)
        if typed_info is not None:
            _, dtype, source_width = typed_info
            if source_width == 1:
                return MOJO_DTYPE_INFO[dtype][0]
            return self.vector_type_name_for_dtype_width(dtype, source_width)
        return "vec4"

    def texture_call_result_type(self, args):
        """The CrossGL type of a sampling call: a comparison written with GLSL's coordinate returns a scalar."""
        if self.is_combined_comparison(args):
            return "float"
        resource_type = self.map_type(self.expression_result_type(args[0]))
        return self.texture_result_type_name(resource_type)

    def is_combined_comparison(self, args):
        """Whether a sample's coordinate also carries the reference of a depth comparison, as in GLSL.

        A coordinate without one reads the depth itself, as Metal, HLSL and WGSL do with a depth texture and an
        ordinary sampler.
        """
        if len(args) < 2:
            return False
        resource_type = self.map_type(self.expression_result_type(args[0]))
        if not self.is_shadow_resource_type(resource_type):
            return False
        dimensions, layered, cube = self.mojo_texture_shape(resource_type)
        info = self.vector_type_info(self.expression_result_type(args[1]))
        width = info[1] if info is not None else 1
        return width > dimensions + layered + cube

    def image_value_type(self, resource_type):
        typed_info = self.typed_image_resource_info(resource_type)
        if typed_info is not None:
            _, dtype, source_width = typed_info
            if source_width == 1:
                return self.map_type(MOJO_DTYPE_INFO[dtype][0])
            return self.map_type(
                self.vector_type_name_for_dtype_width(dtype, source_width)
            )
        if resource_type.startswith("IImage"):
            return "SIMD[DType.int32, 4]"
        if resource_type.startswith("UImage"):
            return "SIMD[DType.uint32, 4]"
        return "SIMD[DType.float32, 4]"

    def image_atomic_value_type(self, resource_type):
        typed_info = self.typed_image_resource_info(resource_type)
        if typed_info is not None:
            _, dtype, source_width = typed_info
            if source_width == 1 and dtype in {"DType.int32", "DType.uint32"}:
                return self.map_type(MOJO_DTYPE_INFO[dtype][0])
            return self.image_value_type(resource_type)
        return {"DType.int32": "Int32", "DType.uint32": "UInt32"}.get(
            self.mojo_texture_dtype(resource_type), "Float32"
        )

    def zero_mojo_value(self, mojo_type):
        if mojo_type in {
            "Int",
            "Int16",
            "Int32",
            "Int64",
            "UInt16",
            "UInt32",
            "UInt64",
        }:
            return "0"
        if mojo_type in {"Float16", "Float32", "Float64"}:
            return "0.0"
        if mojo_type == "Bool":
            return "False"

        vector_match = re.fullmatch(r"SIMD\[(DType\.\w+), (\d+)\]", mojo_type)
        if vector_match:
            dtype = vector_match.group(1)
            width = int(vector_match.group(2))
            zero = MOJO_DTYPE_INFO.get(dtype, MOJO_DTYPE_INFO["DType.float32"])[2]
            return f"{mojo_type}({', '.join([zero] * width)})"

        return f"{mojo_type}()"
