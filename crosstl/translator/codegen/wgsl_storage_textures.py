"""Storage textures, samplers and resource type names in the WGSL generator."""

from ..ast import NamedType
from ..refusals import WGSLRefusal
from ..semantics.image_atomic_formats import ATOMIC_TEXELS
from .image_access_contracts import explicit_image_access
from .wgsl_storage_texel_formats import (
    WGSL_TEXEL_COMPONENTS,
    image_component_kind,
    storage_texel_format,
)
from .wgsl_wide_texels import is_wide_image, wide_texel_value


class WGSLStorageTextureMixin:
    """Storage texture members of ``WGSLCodeGen``."""

    def storage_texture_type(self, vtype, node):
        type_name = self.resource_type_name(vtype)
        dimension = self.STORAGE_TEXTURE_DIMENSION_MAP.get(type_name or "")
        if dimension is None:
            return None
        texture_format = storage_texel_format(
            node, type_name, self.generate_attribute_argument
        )
        access = self.storage_texture_access(node)
        return f"texture_storage_{dimension}<{texture_format}, {access}>"

    def storage_image_element(self, image):
        """``f32``, ``i32`` or ``u32``: the texel component of the storage image ``image``, else ``None``."""
        type_name = self.resource_type_name(self.expression_type(image))
        if self.STORAGE_TEXTURE_DIMENSION_MAP.get(type_name or "") is None:
            return None
        return WGSL_TEXEL_COMPONENTS[image_component_kind(type_name)]

    def storage_image_load_type(self, expr, function_name):
        """``vec4<T>``, the type of WGSL's ``textureLoad`` of a storage texture, for an ``imageLoad`` call."""
        if function_name != "imageLoad" or len(expr.arguments) != 2:
            return None
        if self.is_user_function_name(function_name):
            return None
        if is_wide_image(self, expr.arguments[0]):
            return "vec2<u32>"
        element = self.storage_image_element(expr.arguments[0])
        return None if element is None else f"vec4<{element}>"

    def storage_image_store_value(self, image, value):
        """The ``vec4<T>`` texel ``textureStore`` writes for the value of a CrossGL ``imageStore``.

        CrossGL stores a scalar to an image as GLSL output does, into the first channel, and WGSL's ``textureStore``
        takes a four-component texel only (WGSL section 17.7.13).
        """
        rendered = self.generate_expression(value)
        if is_wide_image(self, image):
            return f"vec4<u64>({wide_texel_value(self, rendered)}, 0, 0, 1)"
        element = self.storage_image_element(image)
        value_type = self.expression_type(value)
        if element is None or value_type is None:
            return rendered
        if self.scalar_type_name(value_type) is not None:
            splat = self.vector_splat_expression(
                rendered, f"vec4<{element}>", value_type, value
            )
            return rendered if splat is None else splat
        shape = self.vector_shape(value_type)
        if shape is not None and shape[1] != 4:
            raise WGSLRefusal(
                "WGSL target requires imageStore() to store a scalar or a "
                f"four-component texel; {rendered} has {shape[1]} components"
            )
        return rendered

    def storage_texture_access(self, node):
        if any(
            attribute.name == ATOMIC_TEXELS
            for attribute in getattr(node, "attributes", None) or []
        ):
            # An access of naga, which also permits loads and stores.
            return "atomic"
        explicit_access = explicit_image_access(node, self.generate_attribute_argument)
        if explicit_access is not None:
            return explicit_access
        names = self.resource_qualifier_attribute_names(node)
        if "constant" in names:
            return "read"
        if names & {"rw", "coherent"}:
            return "read_write"
        name = getattr(node, "name", None)
        if name:
            inferred_access = self._inferred_storage_texture_access_modes.get(name)
            if inferred_access is not None:
                return inferred_access
        diagnostic_name = name or "storage texture"
        raise WGSLRefusal(
            "WGSL target requires storage image resource "
            f"{diagnostic_name} to declare an access mode "
            "(@readonly, @writeonly, or @readwrite) or use it in "
            "imageLoad/imageStore so access can be inferred"
        )

    def resource_qualifier_attribute_names(self, node):
        names = {
            self.semantic_key(str(qualifier))
            for qualifier in getattr(node, "qualifiers", []) or []
        }
        names.update(
            self.semantic_key(str(getattr(attr, "name", attr)))
            for attr in getattr(node, "attributes", []) or []
        )
        return names

    def require_writable_storage_texture_resource(self, resource, function_name):
        resource_type = self.expression_type(resource)
        if (
            self.STORAGE_TEXTURE_DIMENSION_MAP.get(
                self.resource_type_name(resource_type) or ""
            )
            is None
        ):
            raise WGSLRefusal(
                f"WGSL target requires {function_name}() to use a storage image "
                "resource"
            )
        access = self.storage_texture_access_for_expression(resource)
        if access == "read":
            raise WGSLRefusal(
                "WGSL target cannot store through read-only storage image "
                f"resource in {function_name}()"
            )

    def require_readable_storage_texture_resource(self, resource, function_name):
        resource_type = self.expression_type(resource)
        if (
            self.STORAGE_TEXTURE_DIMENSION_MAP.get(
                self.resource_type_name(resource_type) or ""
            )
            is None
        ):
            raise WGSLRefusal(
                f"WGSL target requires {function_name}() to use a storage image "
                "resource"
            )
        access = self.storage_texture_access_for_expression(resource)
        if access == "write":
            raise WGSLRefusal(
                "WGSL target cannot load from write-only storage image "
                f"resource in {function_name}()"
            )

    def storage_texture_access_for_expression(self, expr):
        access_path = self.expression_access_path(expr)
        if access_path is None:
            return None
        root_name, path = access_path
        if path:
            return None
        return self._module_storage_texture_access_modes.get(root_name)

    def storage_texture_dimension_for_expression(self, expr):
        resource_type = self.expression_type(expr)
        return self.STORAGE_TEXTURE_DIMENSION_MAP.get(
            self.resource_type_name(resource_type) or ""
        )

    def storage_texture_coordinate_args(self, image, coords):
        coord_expr = self.generate_expression(coords)
        if self.storage_texture_dimension_for_expression(image) != "2d_array":
            return [coord_expr]
        return [f"({coord_expr}).xy", f"({coord_expr}).z"]

    def is_depth_texture_type(self, vtype):
        type_name = self.resource_type_name(vtype)
        return type_name in {
            "sampler2darrayshadow",
            "sampler2dshadow",
            "samplercubearrayshadow",
            "samplercubeshadow",
        }

    def is_sampler_type(self, vtype):
        type_name = self.resource_type_name(vtype)
        return (
            type_name in self.SAMPLER_TYPE_NAMES
            or type_name in self.COMPARISON_SAMPLER_TYPE_NAMES
        )

    def is_comparison_sampler_type(self, vtype):
        return self.resource_type_name(vtype) in self.COMPARISON_SAMPLER_TYPE_NAMES

    def sampler_type(self, vtype):
        if self.is_comparison_sampler_type(vtype):
            return "sampler_comparison"
        return "sampler"

    def companion_sampler_type(self, texture_type):
        if self.is_depth_texture_type(texture_type):
            return "sampler_comparison"
        return "sampler"

    def resource_type_name(self, vtype):
        if isinstance(vtype, NamedType) and not vtype.generic_args:
            return str(vtype.name).lower()
        if isinstance(vtype, str):
            return vtype.strip().lower()
        return None

    def struct_member_resource_type_name(self, member):
        member_type = getattr(member, "member_type", None)
        type_name = self.resource_type_name(member_type)
        if type_name is None or not self.is_resource_type_name(type_name):
            return None
        if isinstance(member_type, NamedType):
            return str(member_type.name)
        return str(member_type)

    def supported_struct_resource_member(self, member):
        return self.sampled_texture_type(
            getattr(member, "member_type", None)
        ) is not None or self.is_sampler_type(getattr(member, "member_type", None))
