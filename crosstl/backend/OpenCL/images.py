"""OpenCL C image reads, writes and samplers written as CrossGL texture and storage-image operations."""

from __future__ import annotations

import re

from crosstl.translator.diagnostics import CODE_PREFIX, TranslationDiagnostic

from .conversions import format_conversion
from .OpenCLAst import (
    BinaryOpNode,
    FunctionCallNode,
    MemberAccessNode,
    TypeAliasNode,
    UnaryOpNode,
)


class OpenCLImageWriteUnsupportedError(TranslationDiagnostic):
    """An OpenCL C ``write_image*`` call that no CrossGL ``imageStore`` keeps."""

    code = CODE_PREFIX + "opencl-image-write-unsupported"


class OpenCLImageReadUnsupportedError(TranslationDiagnostic):
    """An OpenCL C ``read_image*`` call, image query or ``sampler_t`` value that CrossGL cannot carry exactly."""

    code = CODE_PREFIX + "opencl-image-read-unsupported"


class OpenCLImageMixin:
    """Converter methods for OpenCL C image arguments (OpenCL C 3.0 section 6.15.15)."""

    # OpenCL images carry no element type; the access function names it, so an
    # image read with read_imagei or written with write_imagei is an integer image.
    OPENCL_IMAGE_WRITE_PREFIXES = {
        "write_imagef": "image",
        "write_imagei": "iimage",
        "write_imageui": "uimage",
        "write_imageh": "image",
    }
    OPENCL_IMAGE_READ_PREFIXES = {
        "read_imagef": "image",
        "read_imagei": "iimage",
        "read_imageui": "uimage",
        "read_imageh": "image",
    }
    # OpenCL uses the HIP function emitter. Its own image calls also
    # supply the resource types of helper parameters.
    EXTRA_RESOURCE_CALLS = frozenset(OPENCL_IMAGE_READ_PREFIXES) | frozenset(
        OPENCL_IMAGE_WRITE_PREFIXES
    )
    OPENCL_IMAGE_STORE_SHAPES = {"1D", "1DArray", "Buffer", "2D", "2DArray", "3D"}
    # OpenCL addresses 3D images and 2D image arrays with a four-component
    # coordinate; imageStore and the reads take the three the image has.
    OPENCL_IMAGE_INT4_COORD_SHAPES = {"3D", "2DArray", "2DMSArray"}
    OPENCL_DEPTH_IMAGE_TYPES = {
        "image2d_depth_t",
        "image2d_array_depth_t",
        "image2d_msaa_depth_t",
        "image2d_array_msaa_depth_t",
    }

    def collect_program_resource_hints(self, program, functions, textures, surfaces):
        self._image_reads = {}
        super().collect_program_resource_hints(program, functions, textures, surfaces)
        # With no integer fetch every sampled image already has the default element type.
        if (
            len(functions) > 1
            and self._uses_resource_calls
            and not self.source_identifier_names.isdisjoint(
                ("read_imagei", "read_imageui")
            )
        ):
            self._link_image_parameters(program, functions)

    def _image_parameters(self, program, functions):
        """Image parameter names by function and argument position, including aliases declared at file scope."""
        images = set(self.OPENCL_SAMPLED_IMAGE_TYPES)
        for item in program.statements:
            if (
                isinstance(item, TypeAliasNode)
                and self.strip_type_qualifiers(item.alias_type) in images
            ):
                images.add(item.name)
        return {
            function.name: {
                i: self.opencl_parameter_name(param)
                for i, param in enumerate(function.params or [])
                if self.strip_type_qualifiers(self.opencl_parameter_type(param))
                in images
            }
            for function in functions
            if function.body is not None
        }

    def _link_image_parameters(self, program, functions):
        """A helper's image and the argument passed to it have one element type, even across several calls."""
        parameters = self._image_parameters(program, functions)
        links, reads = {}, []
        for function in functions:
            names = parameters.get(function.name)
            if not names:
                continue
            names = set(names.values())
            for call in self.iter_opencl_function_calls(function.body):
                if not isinstance(call.name, str):
                    continue
                args = call.args or []
                if call.name in parameters:
                    for i, formal in parameters[call.name].items():
                        if i >= len(args):
                            continue
                        actual = self.get_resource_object_expression_name(args[i])
                        if actual in names:
                            left, right = (function.name, actual), (call.name, formal)
                            links.setdefault(left, set()).add(right)
                            links.setdefault(right, set()).add(left)
                elif (
                    args
                    and call.name in self.OPENCL_IMAGE_READ_PREFIXES
                    and not self.is_user_defined_function(call.name)
                ):
                    image = self.get_resource_object_expression_name(args[0])
                    if image in names:
                        reads.append(
                            (
                                (function.name, image),
                                self.OPENCL_IMAGE_READ_PREFIXES[call.name],
                            )
                        )

        # A helper may only forward or query the image, so propagate in both directions.
        while reads:
            key, kind = reads.pop()
            if key not in links:
                continue
            function, name = key
            hints = self._image_reads.setdefault(function, {})
            if name not in hints:
                hints[name] = kind
                reads.extend((neighbour, kind) for neighbour in links[key])
            elif hints[name] != kind:
                raise OpenCLImageReadUnsupportedError(
                    f"image {name} of {function} is read with more than one element type through helper calls"
                )

    def collect_resource_object_type_hints(self, node, declared_names=None):
        hints = super().collect_resource_object_type_hints(node, declared_names)
        if getattr(self, "_image_reads", None):
            hints.update(self._image_reads.get(getattr(node, "name", None), {}))
        return hints

    def opencl_image_write_prefix(self, func_name):
        if not isinstance(func_name, str) or self.is_user_defined_function(func_name):
            return None
        return self.OPENCL_IMAGE_WRITE_PREFIXES.get(func_name)

    def get_resource_object_call_hint(self, function_name, args=None):
        prefix = self.opencl_image_write_prefix(function_name)
        if prefix is None and not self.is_user_defined_function(function_name):
            prefix = self.OPENCL_IMAGE_READ_PREFIXES.get(function_name)
        if prefix is not None:
            return 0, prefix
        return super().get_resource_object_call_hint(function_name, args)

    def convert_hip_resource_object_base_type(self, hip_type, hint):
        if hint not in self.OPENCL_IMAGE_WRITE_PREFIXES.values():
            return super().convert_hip_resource_object_base_type(hip_type, hint)
        hip_type = self.resolve_opencl_type_alias_chain(hip_type)
        image_type = self.OPENCL_SCALAR_TYPE_MAPPING.get(hip_type, "")
        if not image_type.startswith("image"):
            return None
        return hint + image_type[len("image") :]

    def format_opencl_image_write(self, func_name, args):
        """Lower write_image{f,i,ui}(image, coord, color) to imageStore."""
        prefix = self.opencl_image_write_prefix(func_name)
        if prefix is None:
            return None
        if len(args) != 3:
            raise OpenCLImageWriteUnsupportedError(
                f"{func_name} with {len(args)} arguments: only "
                f"{func_name}(image, coord, color) has an imageStore lowering"
            )
        image, coord, color = args
        image_name = image if isinstance(image, str) else getattr(image, "name", None)
        image_type = (self.lookup_variable_type(image_name) if image_name else "") or ""
        declared, _access = self.opencl_image_access.get(image_name, ("", None))
        if declared in self.OPENCL_DEPTH_IMAGE_TYPES:
            raise OpenCLImageWriteUnsupportedError(
                f"writing to {declared}: CrossGL has no depth storage image"
            )
        shape = image_type[len(prefix) :] if image_type.startswith(prefix) else None
        if shape not in self.OPENCL_IMAGE_STORE_SHAPES:
            raise OpenCLImageWriteUnsupportedError(
                f"{func_name} on {image_name or 'an image expression'} of type "
                f"{image_type or 'unknown'}: {func_name} needs an {prefix}* image "
                "(an image written with more than one of write_imagef, "
                "write_imagei and write_imageui has no single type)"
            )
        if prefix != "image" and self.opencl_current_function_name is not None:
            raise OpenCLImageWriteUnsupportedError(
                f"{func_name} on parameter {image_name} of helper function "
                f"{self.opencl_current_function_name}: an integer image type is "
                "inferred from the writes in the kernel that declares the image"
            )
        rendered_coord = self.visit(coord)
        if shape in self.OPENCL_IMAGE_INT4_COORD_SHAPES:
            rendered_coord = f"({rendered_coord}).xyz"
        value = self.visit(color)
        if func_name == "write_imageh":
            value = f"vec4<f32>({value})"
        return f"imageStore({self.visit(image)}, {rendered_coord}, {value})"

    # A read_only image (the OpenCL default access) is read through a sampler
    # or a texel fetch, so it is a sampled texture rather than a storage image.
    OPENCL_SAMPLED_IMAGE_TYPES = {
        "image1d_t": "texture1D",
        "image1d_array_t": "texture1DArray",
        "image2d_t": "texture2D",
        "image2d_array_t": "texture2DArray",
        "image3d_t": "texture3D",
        # A depth image is read as the first channel of its texels.
        "image2d_depth_t": "texture2D",
        "image2d_array_depth_t": "texture2DArray",
        "image1d_buffer_t": "samplerBuffer",
        # cl_khr_gl_msaa_sharing: read-only images with several samples in each texel.
        "image2d_msaa_t": "texture2DMS",
        "image2d_array_msaa_t": "texture2DMSArray",
        "image2d_msaa_depth_t": "texture2DMS",
        "image2d_array_msaa_depth_t": "texture2DMSArray",
    }
    # The CrossGL sampler state each OpenCL C sampler flag selects. A field no
    # flag names is zero: unnormalized coordinates and CLK_ADDRESS_NONE.
    # CLK_ADDRESS_NONE leaves out-of-range reads undefined, so clamp_to_edge
    # keeps it; CLK_ADDRESS_CLAMP returns (0, 0, 0, 0), or (0, 0, 0, 1) for a
    # format without alpha, which is clamp_to_zero.
    OPENCL_SAMPLER_FLAGS = {
        "CLK_NORMALIZED_COORDS_TRUE": ("coord", "normalized"),
        "CLK_NORMALIZED_COORDS_FALSE": ("coord", "pixel"),
        "CLK_ADDRESS_NONE": ("address", "clamp_to_edge"),
        "CLK_ADDRESS_CLAMP_TO_EDGE": ("address", "clamp_to_edge"),
        "CLK_ADDRESS_CLAMP": ("address", "clamp_to_zero"),
        "CLK_ADDRESS_REPEAT": ("address", "repeat"),
        "CLK_ADDRESS_MIRRORED_REPEAT": ("address", "mirrored_repeat"),
        "CLK_FILTER_NEAREST": ("filter", "nearest"),
        "CLK_FILTER_LINEAR": ("filter", "linear"),
    }

    def opencl_resource_parameter_type(self, raw_type, name, crossgl_type):
        """Record an image parameter's access; a read_only image is a texture."""
        image_type = self.resolve_opencl_type_alias_chain(str(raw_type))
        if image_type == "sampler_t":
            # A sampler parameter has its caller's state, not a constant's.
            self.opencl_sampler_states.pop(name, None)
        if not image_type.startswith("image"):
            return crossgl_type
        words = {word.lstrip("_") for word in str(raw_type).split()}
        access = next(
            (access for access in ("read_write", "write_only") if access in words),
            "read_only",
        )
        self.opencl_image_access[name] = (image_type, access)
        if access != "read_only":
            return crossgl_type
        sampled = self.OPENCL_SAMPLED_IMAGE_TYPES.get(image_type, crossgl_type)
        # ``iimage2D`` is the storage image of integers; its sampled form is ``itexture2D``.
        kind = crossgl_type[0] if crossgl_type.startswith(("iimage", "uimage")) else ""
        return kind + sampled

    def opencl_storage_format_attribute(self, name, crossgl_type):
        """Use the kernel argument's source name, before identifier escaping."""
        if self.bound_storage_formats is None:
            return ""
        _, access = self.opencl_image_access.get(name, ("", None))
        if access not in ("write_only", "read_write"):
            return ""
        prefix, _, shape = crossgl_type.partition("image")
        kind = {"": "float", "i": "int", "u": "uint"}.get(prefix)
        if kind is None or shape not in self.OPENCL_IMAGE_STORE_SHAPES:
            return ""
        fmt = self.bound_storage_formats.by_component(name, kind)
        return f"@{fmt} " if fmt else ""

    def format_opencl_sampler_state(self, value):
        """The CrossGL ``sampler(...)`` constructor for a CLK_* sampler value."""
        flags = {}
        for flag in self.opencl_sampler_flags(value):
            field, _setting = self.OPENCL_SAMPLER_FLAGS[flag]
            if flags.setdefault(field, flag) != flag:
                raise OpenCLImageReadUnsupportedError(
                    f"sampler_t value {self.visit(value)} names two {field} flags"
                )
        state = {"coord": "pixel", "address": "clamp_to_edge"}
        state.update(self.OPENCL_SAMPLER_FLAGS[flag] for flag in flags.values())
        if "filter" not in state:
            raise OpenCLImageReadUnsupportedError(
                f"sampler_t value {self.visit(value)} names no CLK_FILTER_* flag"
            )
        if state["coord"] == "pixel" and "repeat" in state["address"]:
            raise OpenCLImageReadUnsupportedError(
                f"sampler_t value {self.visit(value)} repeats unnormalized "
                "coordinates; OpenCL repeats only with CLK_NORMALIZED_COORDS_TRUE"
            )
        return (
            f"sampler(coord::{state['coord']}, address::{state['address']}, "
            f"filter::{state['filter']})"
        )

    def opencl_sampler_flags(self, value):
        if isinstance(value, BinaryOpNode) and value.op == "|":
            return [
                *self.opencl_sampler_flags(value.left),
                *self.opencl_sampler_flags(value.right),
            ]
        if isinstance(value, str) and value in self.OPENCL_SAMPLER_FLAGS:
            return [value]
        raise OpenCLImageReadUnsupportedError(
            f"sampler_t value {self.visit(value)}: only CLK_* sampler flags joined "
            "with | have CrossGL sampler state"
        )

    def opencl_image_argument(self, image):
        """``(name, OpenCL C type, access, CrossGL type)`` of an image argument."""
        name = image if isinstance(image, str) else getattr(image, "name", None)
        image_type, access = self.opencl_image_access.get(name, ("", None))
        return name, image_type, access, str(self.lookup_variable_type(name) or "")

    def format_opencl_image_read(self, func_name, args):
        """Lower ``read_image{f,i,ui,h}`` to textureLod, texelFetch or imageLoad.

        A read through a sampler samples level 0 (a kernel has no derivatives)
        with that sampler's state, so CLK_NORMALIZED_COORDS_FALSE keeps pixel
        coordinates. A read without a sampler takes integer coordinates and
        fetches one texel; a read_write image is read with imageLoad.
        """
        prefix = self.OPENCL_IMAGE_READ_PREFIXES.get(func_name)
        if prefix is None or self.is_user_defined_function(func_name):
            return None
        image = args[0] if args else None
        image_name, image_type, access, crossgl_type = self.opencl_image_argument(image)
        shape_match = re.fullmatch(
            r"(?P<kind>[iu]?)(?P<form>texture|image|sampler)(?P<shape>\w+)",
            crossgl_type,
        )
        sampled = shape_match is not None and shape_match["form"] != "image"
        shape = shape_match["shape"] if shape_match is not None else ""

        def refuse(reason):
            return OpenCLImageReadUnsupportedError(
                f"{func_name} on {image_name or 'an image expression'}: {reason}"
            )

        if len(args) not in (2, 3):
            raise refuse(
                f"the {len(args)}-argument form has no CrossGL lowering, only "
                f"{func_name}(image, coord) and {func_name}(image, sampler, coord)"
            )
        if shape_match is None or (not sampled and access != "read_write"):
            raise refuse(
                f"{access or 'an unknown'} {image_type or crossgl_type or 'image'} "
                "is not a read_only or read_write image argument"
            )
        if shape_match["kind"] != prefix[: -len("image")]:
            raise refuse(
                f"the reads and writes of the image name more than one element type "
                f"({crossgl_type}), and a CrossGL image has one"
            )
        # A multisample image is read as ``read_imagef(image, coord, sample)``.
        multisample = shape in ("2DMS", "2DMSArray")
        if multisample and len(args) != 3:
            raise refuse("a multisample image is read with a coordinate and a sample")
        position = args[1] if multisample else args[-1]
        kind = self.opencl_image_coordinate_kind(position)
        coord = self.visit(position)
        if kind is None:
            raise refuse(f"the element type of coordinate {coord} is unknown")
        if shape in self.OPENCL_IMAGE_INT4_COORD_SHAPES:
            coord = f"({coord}).xyz"
        rendered_image = self.visit(image)

        def value(read):
            if "depth" in image_type:
                return f"{read}.x"
            return f"vec4<f16>({read})" if func_name == "read_imageh" else read

        if multisample:
            if kind == "float":
                raise refuse("a multisample image takes integer coordinates")
            sample = self.visit(args[2])
            return value(f"texelFetch({rendered_image}, {coord}, {sample})")
        if len(args) == 2:
            if kind == "float":
                raise refuse("a read without a sampler takes integer coordinates")
            if shape == "Buffer" and sampled:
                return value(f"texelFetch({rendered_image}, {coord})")
            if sampled:
                return value(f"texelFetch({rendered_image}, {coord}, 0)")
            return value(f"imageLoad({rendered_image}, {coord})")
        if not sampled or shape == "Buffer":
            raise refuse(
                f"a {'buffer' if sampled else 'read_write'} image is read without a sampler"
            )
        sampler = args[1]
        if isinstance(sampler, str) and self.lookup_variable_type(sampler) == "sampler":
            sampler = self.visit(sampler)
        else:
            # The sampler argument may be the CLK_* flags themselves.
            sampler = self.format_opencl_sampler_state(sampler)
        # OpenCL reads integer coordinates through a sampler with unnormalized
        # coordinates and nearest filtering, whose addressing still applies, so
        # they are sampled as pixel coordinates.
        if kind == "int":
            lanes = {"1D": "", "2DArray": "3", "3D": "3"}.get(shape, "2")
            coord = format_conversion(
                f"convert_float{lanes}", coord, self.convert_hip_type_to_crossgl
            )
        return value(f"textureLod({rendered_image}, {sampler}, {coord}, 0.0)")

    # The component of ``textureSize`` each size query reads (OpenCL C 3.0 section 6.15.15.5).
    OPENCL_IMAGE_SIZE_QUERIES = {
        "get_image_width": 0,
        "get_image_height": 1,
        "get_image_depth": 2,
        "get_image_array_size": -1,
        "get_image_dim": None,
    }

    def format_opencl_image_query(self, func_name, args):
        """Lower the ``get_image_*`` queries to textureSize, imageSize and textureQueryLevels."""
        if len(args) != 1 or self.is_user_defined_function(func_name):
            return None
        if func_name in ("get_image_channel_data_type", "get_image_channel_order"):
            if (
                self.normalize_target_safe_cgl
                or getattr(self, "target", None) == "opencl"
            ):
                return f"{func_name}({self.visit(args[0])})"
            raise OpenCLImageReadUnsupportedError(
                f"{func_name}: the channel format of an image is host state that "
                "requires an OpenCL C image query"
            )
        if func_name not in self.OPENCL_IMAGE_SIZE_QUERIES and (
            func_name not in ("get_image_num_mip_levels", "get_image_num_samples")
        ):
            return None
        _name, _type, _access, crossgl_type = self.opencl_image_argument(args[0])
        match = re.fullmatch(r"[iu]?(texture|image|sampler)(\w+)", crossgl_type)
        if match is None:
            return None
        form, shape = match.groups()
        image = self.visit(args[0])
        if func_name == "get_image_num_mip_levels":
            return f"textureQueryLevels({image})" if form == "texture" else None
        multisample = shape in ("2DMS", "2DMSArray")
        if func_name == "get_image_num_samples":
            return f"textureSamples({image})" if multisample else None
        shape = shape.replace("MS", "")
        lanes = {"1D": 1, "Buffer": 1, "2D": 2, "1DArray": 2, "2DArray": 3, "3D": 3}
        count = lanes.get(shape)
        if count is None:
            return None
        if form == "image":
            size = f"imageSize({image})"
        elif shape == "Buffer" or multisample:
            size = f"textureSize({image})"
        else:
            size = f"textureSize({image}, 0)"
        if func_name == "get_image_dim":
            if shape == "3D":
                return f"vec4<i32>({size}, 0)"
            return f"{size}.xy" if shape in ("2D", "2DArray") else None
        component = self.OPENCL_IMAGE_SIZE_QUERIES[func_name]
        if component == -1:
            if not shape.endswith("Array"):
                return None
            component = count - 1
            size = f"u32({size}.{'xyz'[component]})"
            return size
        dimensions = count - shape.endswith("Array")
        if component >= dimensions:
            return None
        return size if count == 1 else f"{size}.{'xyz'[component]}"

    def opencl_image_coordinate_kind(self, coord):
        """``"float"`` or ``"int"`` for an image coordinate, ``None`` if unknown."""
        if isinstance(coord, (BinaryOpNode, UnaryOpNode)):
            operands = (
                (coord.left, coord.right)
                if isinstance(coord, BinaryOpNode)
                else (coord.operand,)
            )
            kinds = [self.opencl_image_coordinate_kind(item) for item in operands]
            # An integer operand converts to a float one, never the reverse.
            if "float" in kinds:
                return "float"
            return "int" if all(kind == "int" for kind in kinds) else None
        type_name = self.expression_declared_type(coord)
        if type_name is None and isinstance(coord, MemberAccessNode):
            # A swizzle keeps the element type of the vector it reads.
            return self.opencl_image_coordinate_kind(coord.object)
        if type_name is None and isinstance(coord, FunctionCallNode):
            # (float2)(x, y) is a call named after its type, as is the result
            # of convert_<type> and as_<type>.
            name = str(coord.name)
            type_name = re.sub(r"^(?:convert|as)_", "", name).split("_")[0]
        if type_name is None and isinstance(coord, str):
            type_name = coord
        if not type_name:
            return None
        text = self.convert_hip_type_to_crossgl(str(type_name))
        if re.fullmatch(r"(?:vec\d<)?f\d+>?", text) or re.fullmatch(
            r"-?(?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?[fF]?", text
        ):
            return "float"
        if re.fullmatch(r"(?:vec\d<)?[iu]\d+>?", text) or re.fullmatch(
            r"-?\d+[uU]?", text
        ):
            return "int"
        return None
