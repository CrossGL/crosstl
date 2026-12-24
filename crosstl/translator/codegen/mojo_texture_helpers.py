"""Texture and image helpers of the Mojo generator, written with the texture runtime (:mod:`.mojo_texture_runtime`).

Every texture and image type of a program is an alias of ``CrossGLTexture`` with its texel type and shape, and each
sampling, gathering, fetching, loading, storing and atomic operation on it is a short function that spreads the
CrossGL coordinate into x, y, z and the array layer and calls the runtime.
"""

import re

from ..refusals import MojoRefusal
from ..semantics.sampler_states import SamplerState, decode_sampler_state
from ..semantics.texture_operands import (
    COMPARE_BIAS,
    GATHER_COMPARE_COMPONENT,
    register_texture_operand_target,
)
from ..validation import IMAGE_FORMAT_METADATA_NAMES
from .mojo_tables import MOJO_IMAGE_ATOMIC_BUILTINS
from .mojo_texture_runtime import image_format_code, mojo_runtime_source

_INT4 = "SIMD[DType.int32, 4]"
_FLOAT4 = "SIMD[DType.float32, 4]"
# Where the x and y offset of each gathered texel lie: GLSL returns (0, 1), (1, 1), (1, 0) and (0, 0).
_GATHER_CORNERS = ((0, 1), (1, 1), (1, 0), (0, 0))
_ATOMIC_OPERATIONS = {
    "image_atomic_add": 0,
    "image_atomic_min": 1,
    "image_atomic_max": 2,
    "image_atomic_and": 3,
    "image_atomic_or": 4,
    "image_atomic_xor": 5,
    "image_atomic_exchange": 6,
    "image_atomic_comp_swap": 7,
}
_SCALAR_DTYPES = {
    "Float16": "DType.float16",
    "Float32": "DType.float32",
    "Float64": "DType.float64",
    "Int16": "DType.int16",
    "Int32": "DType.int32",
    "UInt16": "DType.uint16",
    "UInt32": "DType.uint32",
}
_ADDRESS_MODES = {
    "repeat": 0,
    "mirrored_repeat": 1,
    "clamp_to_edge": 2,
    "clamp_to_zero": 3,
    "clamp_to_border": 3,
}
_COMPARE_FUNCTIONS = {
    "never": 0,
    "less": 1,
    "equal": 2,
    "less_equal": 3,
    "greater": 4,
    "not_equal": 5,
    "greater_equal": 6,
    "always": 7,
}
_BORDER_COLORS = {"opaque_black": "0, 0, 0, 1", "opaque_white": "1, 1, 1, 1"}
# A sampler without mip filtering reads level 0 and still tells minification from magnification.
_BASE_LEVEL_LOD = 0.25
for _feature in (COMPARE_BIAS, GATHER_COMPARE_COMPONENT):
    register_texture_operand_target(_feature, "mojo")
_VECTOR_TYPE = re.compile(r"SIMD\[(DType\.\w+), (\d+)\]")


def mojo_type_lanes(mojo_type):
    """``(dtype, width)`` of a Mojo scalar or ``SIMD`` type; the width of a scalar is 1."""
    match = _VECTOR_TYPE.fullmatch(str(mojo_type))
    if match is not None:
        return match.group(1), int(match.group(2))
    dtype = _SCALAR_DTYPES.get(mojo_type)
    return (dtype, 1) if dtype is not None else (None, None)


class MojoTextureHelperMixin:
    """Texture and image helper members of ``MojoCodeGen``."""

    def mojo_texture_shape(self, resource_type):
        """``(dimensions, layered, cube)`` of a texture or image type."""
        base = self.image_resource_base_type(resource_type)
        cube = "Cube" in base
        dimensions = 2 if cube else int(re.search(r"([123])D", base).group(1))
        return dimensions, "Array" in base, cube

    def mojo_texture_dtype(self, resource_type):
        """The ``DType`` of the texels of a texture or image type."""
        info = self.typed_image_resource_info(
            resource_type
        ) or self.typed_texture_resource_info(resource_type)
        if info is not None:
            return info[1]
        if resource_type.startswith("IImage"):
            return "DType.int32"
        if resource_type.startswith("UImage"):
            return "DType.uint32"
        return "DType.float32"

    def generate_resource_type(self, resource_type):
        """The Mojo declaration of a texture, image, sampler or acceleration structure type."""
        if resource_type == "Sampler":
            return ""
        if self.resource_size_return_type(resource_type) is None:
            return f"@fieldwise_init\nstruct {resource_type}(TrivialRegisterPassable):\n    pass\n\n"
        dimensions, layered, cube = self.mojo_texture_shape(resource_type)
        return (
            f'comptime {resource_type} = CrossGLTexture["{resource_type}", '
            f"{self.mojo_texture_dtype(resource_type)}, {dimensions}, {layered}, {cube}]\n"
        )

    # Coordinates

    @staticmethod
    def _lane(name, mojo_type, index):
        return name if mojo_type_lanes(mojo_type)[1] == 1 else f"{name}[{index}]"

    def _place(self, resource_type, name, mojo_type, texel=False, divisor=None):
        """A CrossGL coordinate spread into x, y, z and the array layer.

        ``texel`` coordinates name a cube's face as their third component; ``divisor`` divides a projective one.
        """
        dimensions, layered, cube = self.mojo_texture_shape(resource_type)
        count = 3 if cube and not texel else dimensions
        lanes = [self._lane(name, mojo_type, index) for index in range(count)]
        if divisor is not None:
            lanes = [f"{lane} / {divisor}" for lane in lanes]
        lanes += ["0"] * (3 - count)
        layer = "0"
        if layered or (cube and texel):
            layer = self._lane(name, mojo_type, count)
        return f"{_INT4 if texel else _FLOAT4}({', '.join([*lanes, layer])})"

    def _offset(self, resource_type, name, mojo_type):
        dimensions, _layered, _cube = self.mojo_texture_shape(resource_type)
        lanes = [self._lane(name, mojo_type, index) for index in range(dimensions)]
        return f"{_INT4}({', '.join(lanes + ['0'] * (4 - dimensions))})"

    def _result(self, call, return_type, dtype):
        """A four-component texel as the type a helper returns."""
        width = mojo_type_lanes(return_type)[1]
        if width == 4:
            return f"    return {call}\n\n"
        if width == 1:
            return f"    return {call}[0]\n\n"
        return f"    var texel = {call}\n    return SIMD[{dtype}, {width}](texel[0], texel[1])\n\n"

    # Sampling

    def mojo_sampling_body(
        self, helper_base, resource_type, operands, return_type, separate_sampler
    ):
        """The body of a sampling helper; ``operands`` maps an operand's label to its name and Mojo type."""
        dtype = self.mojo_texture_dtype(resource_type)
        sampler = "sampler" if separate_sampler else "tex.sampler"
        if helper_base in {
            "texture_query_lod",
            "calculate_level_of_detail",
            "calculate_level_of_detail_unclamped",
        }:
            self.required_texture_runtime.add("lod")
            call = f"_crossgl_query_lod(tex, {sampler})"
            if helper_base != "texture_query_lod":
                call += "[1]" if helper_base.endswith("unclamped") else "[0]"
            return f"    return {call}\n\n"
        name, coordinate_type = operands["coordinate"]
        divisor = None
        if "proj" in helper_base:
            divisor = self._lane(name, coordinate_type, operands["divisor"][0])
        place = self._place(resource_type, name, coordinate_type, divisor=divisor)
        reference = operands.get("depth", (None, None))[0]
        if "combined" in operands:
            reference = self._lane(name, coordinate_type, operands["combined"][0])
        if reference is not None and divisor is not None:
            reference = f"{reference} / {divisor}"
        compare = "[True]" if reference is not None else ""
        if "gather" in helper_base:
            return self._gather_body(
                resource_type, operands, return_type, place, sampler, compare, reference
            )
        offset = f"{_INT4}(0)"
        if "offset" in operands:
            offset = self._offset(resource_type, *operands["offset"])
        lod = "0.0"
        for label in ("lod", "bias"):
            if label in operands:
                lod = operands[label][0]
        if "ddx" in operands:
            self.required_texture_runtime.add("gradient")
            changes = ", ".join(
                self._place(resource_type, *operands[label]) for label in ("ddx", "ddy")
            )
            lod = f"_crossgl_gradient_lod(tex, {place}, {changes})"
        self.required_texture_runtime.add("sample")
        arguments = ["tex", sampler, place, offset, lod]
        if reference is not None:
            arguments.append(reference)
        return self._result(
            f"_crossgl_sample{compare}({', '.join(arguments)})", return_type, dtype
        )

    def _gather_body(
        self, resource_type, operands, return_type, place, sampler, compare, reference
    ):
        self.required_texture_runtime.add("gather")
        lanes = []
        for corner, shifts in enumerate(_GATHER_CORNERS):
            for axis, shift in enumerate(shifts):
                moved = operands.get(f"offset{corner}")
                if "offsets" in operands:
                    lanes.append(f"{operands['offsets'][0]}[{corner}][{axis}]")
                elif moved is not None:
                    # Each texel of textureGatherOffsets is the lower left one of its own footprint.
                    lanes.append(self._lane(*moved, axis))
                elif "offset" in operands:
                    lane = self._lane(*operands["offset"], axis)
                    lanes.append(f"{lane} + {shift}" if shift else lane)
                else:
                    lanes.append(str(shift))
        arguments = [
            "tex",
            sampler,
            place,
            f"SIMD[DType.int32, 8]({', '.join(lanes)})",
            operands.get("component", ("0", "Int32"))[0],
        ]
        if reference is not None:
            arguments.append(reference)
        call = f"_crossgl_gather{compare}({', '.join(arguments)})"
        return self._result(call, return_type, self.mojo_texture_dtype(resource_type))

    def _fixed_sampling_helper(self, helper_base, resource_type, separate_sampler):
        coordinate_type = self.resource_sample_coord_type(resource_type)
        return_type = self.resource_sample_return_type(resource_type)
        operands = {"coordinate": ("coord", coordinate_type)}
        if helper_base == "sample_lod":
            operands["lod"] = ("lod", "Float32")
        if helper_base == "sample_grad":
            operands["ddx"] = ("ddx", coordinate_type)
            operands["ddy"] = ("ddy", coordinate_type)
        parameters = [f"tex: {resource_type}"]
        if separate_sampler:
            parameters.append("sampler: Sampler")
        parameters += [f"{name}: {kind}" for name, kind in operands.values()]
        suffix = "_sampler" if separate_sampler else ""
        body = self.mojo_sampling_body(
            helper_base, resource_type, operands, return_type, separate_sampler
        )
        return (
            f"def {helper_base}{suffix}({', '.join(parameters)}) -> {return_type}:\n"
            + body
        )

    def generate_resource_builtin_helper(self, helper):
        """A sampling, gathering or level query helper, or an image atomic one."""
        arg_types = helper["arg_types"]
        if helper["base"] in MOJO_IMAGE_ATOMIC_BUILTINS.values():
            return self._image_atomic_helper(helper)
        names = ["tex"]
        separate_sampler = len(arg_types) > 1 and arg_types[1] == "Sampler"
        if separate_sampler:
            names.append("sampler")
        operands = {}
        for label, mojo_type in zip(helper["labels"], arg_types[len(names) :]):
            operand = "coord" if label == "coordinate" else label
            operands[label] = (operand, mojo_type)
            names.append(operand)
        if helper["combined"]:
            # GLSL's coordinate of a depth comparison ends with the reference; a 1D one leaves out its second lane.
            dimensions, layered, cube = self.mojo_texture_shape(arg_types[0])
            lane = max(2, dimensions + layered + cube)
            operands["combined"] = (lane, "Int32")
        if helper.get("divisor") is not None:
            operands["divisor"] = (helper["divisor"], "Int32")
        parameters = ", ".join(
            f"{name}: {mojo_type}" for name, mojo_type in zip(names, arg_types)
        )
        return (
            f"def {helper['name']}({parameters}) -> {helper['return_type']}:\n"
            + self.mojo_sampling_body(
                helper["base"],
                arg_types[0],
                operands,
                helper["return_type"],
                separate_sampler,
            )
        )

    # Texel access

    def generate_texel_fetch_helper(self, resource_type, with_offset=False):
        coordinate_type = self.resource_texel_coord_type(resource_type)
        return_type = self.resource_sample_return_type(resource_type)
        name = "texel_fetch"
        parameters = f"tex: {resource_type}, coord: {coordinate_type}, lod: Int32"
        place = self._place(resource_type, "coord", coordinate_type, texel=True)
        if with_offset:
            offset_type = self.resource_offset_coord_type(resource_type)
            name += "_offset"
            parameters += f", offset: {offset_type}"
            place += " + " + self._offset(resource_type, "offset", offset_type)
        self.required_texture_runtime.add("texture")
        level = "Int(lod), 0"
        if self.is_multisample_resource_type(resource_type):
            level = "0, Int(lod)"
        return f"def {name}({parameters}) -> {return_type}:\n" + self._result(
            f"tex.fetch({place}, {level})",
            return_type,
            self.mojo_texture_dtype(resource_type),
        )

    def _image_parameters(self, resource_type):
        coordinate_type = self.resource_texel_coord_type(resource_type)
        parameters = [f"image: {resource_type}", f"coord: {coordinate_type}"]
        sample = "0"
        if self.is_multisample_resource_type(resource_type):
            parameters.append("sample: Int32")
            sample = "Int(sample)"
        place = self._place(resource_type, "coord", coordinate_type, texel=True)
        return parameters, place, sample

    def generate_image_load_helper(self, resource_type):
        value_type = self.image_value_type(resource_type)
        parameters, place, sample = self._image_parameters(resource_type)
        self.required_texture_runtime.add("load")
        return (
            f"def image_load({', '.join(parameters)}) -> {value_type}:\n"
            + self._result(
                f"_crossgl_load_texel(image, {place}, {sample})",
                value_type,
                self.mojo_texture_dtype(resource_type),
            )
        )

    def generate_image_store_helper(self, resource_type):
        value_type = self.image_value_type(resource_type)
        dtype = self.mojo_texture_dtype(resource_type)
        parameters, place, sample = self._image_parameters(resource_type)
        parameters.append(f"value: {value_type}")
        width = mojo_type_lanes(value_type)[1]
        value = "value"
        if width != 4:
            lanes = [
                self._lane("value", value_type, index) if index < width else fill
                for index, fill in enumerate(("0", "0", "0", "1"))
            ]
            value = f"SIMD[{dtype}, 4]({', '.join(lanes)})"
        self.required_texture_runtime.add("store")
        return (
            f"def image_store({', '.join(parameters)}):\n"
            f"    _crossgl_store_texel(image, {place}, {sample}, {value})\n\n"
        )

    def _image_atomic_helper(self, helper):
        resource_type = helper["arg_types"][0]
        parameters, place, sample = self._image_parameters(resource_type)
        value_type = helper["return_type"]
        swaps = helper["base"] == "image_atomic_comp_swap"
        if swaps:
            parameters.append(f"compare: {value_type}")
        parameters.append(f"value: {value_type}")
        self.required_texture_runtime.add("atomic")
        self.requires_atomic_import = True
        operation = _ATOMIC_OPERATIONS[helper["base"]]
        operands = "value, compare" if swaps else "value"
        return (
            f"def {helper['name']}({', '.join(parameters)}) -> {value_type}:\n"
            f"    return _crossgl_atomic_texel[{operation}](image, {place}, {sample}, {operands})\n\n"
        )

    # Sampler states

    def mojo_sampler_state(self, constructor=None):
        """The Mojo ``Sampler`` a ``sampler(...)`` constructor builds; without one, the default state."""
        state = (
            SamplerState() if constructor is None else decode_sampler_state(constructor)
        )
        modes = [state.s_address, state.t_address, state.r_address]
        fields = [
            f"{name}=True"
            for name, value in (
                ("min_linear", state.min_filter),
                ("mag_linear", state.mag_filter),
                ("mip_linear", state.mip_filter),
            )
            if value == "linear"
        ]
        fields += [
            f"address_{axis}={_ADDRESS_MODES[mode]}"
            for axis, mode in zip("uvw", modes)
            if mode != "clamp_to_edge"
        ]
        if state.compare_func != "less_equal":
            fields.append(f"compare={_COMPARE_FUNCTIONS[state.compare_func]}")
        if state.mip_filter == "none":
            fields.append(f"max_lod={_BASE_LEVEL_LOD}")
        elif state.lod_clamp is not None:
            fields += [f"min_lod={state.lod_clamp[0]}", f"max_lod={state.lod_clamp[1]}"]
        border = _BORDER_COLORS.get(state.border_color)
        if border is not None and "clamp_to_border" in modes:
            fields.append(f"border={_FLOAT4}({border})")
        if state.coord == "pixel":
            fields.append("normalized=False")
        self.map_type("sampler")
        return f"Sampler({', '.join(fields)})"

    # Kernel arguments

    def mojo_texture_argument_type(self, type_name):
        """The type a texture, image or sampler declaration is passed to the kernel as, or None.

        An array is passed by value like any other uniform array, and one without a size as a pointer to its first
        element.
        """
        element = type_name
        size = 0
        if self.is_array_type_name(type_name):
            element, size = self.parse_array_type_name(type_name)
        if not self.is_resource_type_name(element):
            return None
        mapped = self.map_type(element)
        if mapped != "Sampler" and self.resource_size_return_type(mapped) is None:
            return None
        return f"{element}*" if size in (None, "") else type_name

    # Formats

    def register_mojo_image_format(self, node, type_name):
        """Remember the format of a storage image, which the kernel gives the image before its first use."""
        name = getattr(node, "name", None)
        self.mojo_image_formats.pop(name, None)
        element = type_name
        while self.is_array_type_name(element):
            element = self.parse_array_type_name(element)[0]
        if name is None or not self.is_image_resource_type(self.map_type(element)):
            return
        image_format = texel_type = None
        for attribute in getattr(node, "attributes", None) or []:
            label = str(getattr(attribute, "name", "") or "").strip().lower()
            arguments = [
                str(self.attribute_value_to_string(argument)).strip().lower()
                for argument in getattr(attribute, "arguments", None) or []
            ]
            if label in IMAGE_FORMAT_METADATA_NAMES:
                image_format = label
            elif label == "format" and arguments and arguments[0] != "unknown":
                image_format = arguments[0]
            elif label == "texel" and arguments:
                texel_type = arguments[-1]
        code = image_format_code(image_format, texel_type)
        if code:
            self.mojo_image_formats[name] = code

    def mojo_formatted_images(self, param_infos, extra_param_infos):
        """The storage images of a kernel that have a format, which it sets before it uses them."""
        for parameter, param_type in param_infos:
            self.register_mojo_image_format(parameter, param_type)
        parameters = [
            (getattr(parameter, "name", None), param_type)
            for parameter, param_type in param_infos
        ]
        return [
            (name, type_name)
            for name, type_name in (*parameters, *extra_param_infos)
            if name in self.mojo_image_formats
        ]

    def mojo_image_format_statements(self, parameters, indent):
        """The statements that give the images among a kernel's parameters their formats."""
        code = ""
        pad = "    " * indent
        for name, type_name in parameters:
            format_code = self.mojo_image_formats.get(name)
            if format_code is None:
                continue
            spelled = self.mojo_identifier(name)
            if not self.is_array_type_name(type_name):
                code += f"{pad}{spelled}.format = {format_code}\n"
                continue
            size = self.parse_array_type_name(type_name)[1]
            if size in (None, ""):
                raise MojoRefusal(
                    f"Mojo cannot give the images of the unsized array {name} a format"
                )
            code += (
                f"{pad}for cgl_image in range({size}):\n"
                f"{pad}    var image = {spelled}[cgl_image]\n"
                f"{pad}    image.format = {format_code}\n"
                f"{pad}    {spelled}[cgl_image] = image\n"
            )
        return code

    # Emission

    def generate_mojo_resource_helpers(self, resource_types):
        """The runtime parts, types and helpers of the textures, images, samplers and buffers a module uses."""
        self.required_texture_runtime = set()
        code = ""
        for resource_type in sorted(self.required_resource_sample_types):
            code += self._fixed_sampling_helper("sample", resource_type, False)
        for resource_type in sorted(self.required_resource_sample_sampler_types):
            code += self._fixed_sampling_helper("sample", resource_type, True)
        for resource_type in sorted(self.required_resource_lod_types):
            code += self._fixed_sampling_helper("sample_lod", resource_type, False)
        for resource_type in sorted(self.required_resource_lod_sampler_types):
            code += self._fixed_sampling_helper("sample_lod", resource_type, True)
        for resource_type in sorted(self.required_resource_grad_types):
            code += self._fixed_sampling_helper("sample_grad", resource_type, False)
        for resource_type in sorted(self.required_resource_grad_sampler_types):
            code += self._fixed_sampling_helper("sample_grad", resource_type, True)
        if any(
            helper_name == "texture_size"
            for helper_name, _resource_type in self.required_resource_size_helpers
        ):
            code += self.generate_mip_dimension_helper()
        for helper_name, resource_type in sorted(self.required_resource_size_helpers):
            code += self.generate_resource_size_helper(helper_name, resource_type)
        for resource_type in sorted(self.required_resource_query_level_types):
            code += self.generate_resource_query_levels_helper(resource_type)
        for helper_name, resource_type in sorted(
            self.required_resource_sample_count_helpers
        ):
            code += self.generate_resource_sample_count_helper(
                helper_name, resource_type
            )
        for resource_type in sorted(self.required_resource_texel_fetch_types):
            code += self.generate_texel_fetch_helper(resource_type)
        for resource_type in sorted(self.required_resource_texel_fetch_offset_types):
            code += self.generate_texel_fetch_helper(resource_type, with_offset=True)
        for resource_type in sorted(self.required_image_load_types):
            code += self.generate_image_load_helper(resource_type)
        for resource_type in sorted(self.required_image_store_types):
            code += self.generate_image_store_helper(resource_type)
        for key in sorted(self.required_resource_builtin_helpers):
            code += self.generate_resource_builtin_helper(
                self.required_resource_builtin_helpers[key]
            )
        for key in sorted(self.required_buffer_load_helpers):
            code += self.generate_buffer_load_helper(*key)
        for key in sorted(self.required_buffer_store_helpers):
            code += self.generate_buffer_store_helper(*key)
        for key in sorted(self.required_buffer_append_helpers):
            code += self.generate_buffer_append_helper(*key)
        for key in sorted(self.required_buffer_consume_helpers):
            code += self.generate_buffer_consume_helper(*key)
        for key in sorted(self.required_buffer_dimensions_helpers):
            code += self.generate_buffer_dimensions_helper(*key)
        for key in sorted(self.required_byte_address_vector_load_helpers):
            code += self.generate_byte_address_vector_load_helper(*key)
        for key in sorted(self.required_byte_address_vector_store_helpers):
            code += self.generate_byte_address_vector_store_helper(*key)
        types = "".join(
            self.generate_resource_type(resource_type)
            for resource_type in sorted(resource_types)
        ) + "".join(
            self.generate_buffer_resource_type(buffer_type)
            for buffer_type in sorted(self.required_buffer_resource_types)
        )
        if "CrossGLTexture[" in types:
            self.required_texture_runtime.add("texture")
        if "Sampler" in resource_types:
            self.required_texture_runtime.add("sampler")
        if not (types or code or self.required_texture_runtime):
            return ""
        return (
            "# CrossGL resources\n"
            + mojo_runtime_source(self.required_texture_runtime)
            + (f"{types}\n" if types else "")
            + code
            + "\n"
        )
