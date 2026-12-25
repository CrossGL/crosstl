"""Access qualifiers of GLSL ES storage images.

GLSL ES 3.10 (section 4.10) lets only ``r32f``, ``r32i`` and ``r32ui`` images be both read and written, so an image of
any other format is declared ``readonly`` or ``writeonly``. An image that the program both loads from and stores to is
declared once for each, on the same image unit:

.. code-block:: glsl

    layout(rgba32f, binding = 0) writeonly uniform image2D colour;
    layout(rgba32f, binding = 0) readonly uniform image2D colour_read;

Neither declaration is ``restrict``, so a compiler has to assume that the two access the same texels (section 4.10),
and an invocation reads what it stored before.
"""

import re

from ..refusals import OpenGLRefusal

__all__ = ["GLSLESImageMixin"]

_READ_WRITE_FORMATS = frozenset({"r32f", "r32i", "r32ui"})


class GLSLESImageMixin:
    """Image declarations and loads of ``GLSLCodeGen`` that depend on what GLSL ES lets an image do."""

    glsl_es_read_images = {}

    def glsl_es_image_uses(self, vtype, node, qualifiers):
        """How the program uses a GLSL ES image that needs an access qualifier, or ``None``."""
        if (
            not self.glsl_es_target
            or {"readonly", "writeonly"} & set(qualifiers)
            or not self.is_storage_image_type(vtype)
        ):
            return None
        image_format = self.image_format_qualifier(vtype, node)
        if not image_format or image_format in _READ_WRITE_FORMATS:
            return None
        names = {self.resource_node_name(node)}
        if getattr(node, "name", None):
            names.add(self.glsl_global_identifier_name(node.name))
        uses = set()
        for name in names:
            uses |= self.glsl_image_usages.get(name, set())
        if "atomic" in uses:
            raise OpenGLRefusal(
                f"GLSL ES storage image '{self.resource_node_name(node)}' has format {image_format}; GLSL ES "
                "allows atomic operations only on r32f, r32i and r32ui images"
            )
        # The uses a program function makes of an image parameter are uses of the images it is called with.
        return uses - {"call"}

    def glsl_es_image_parameters(self, function):
        """The storage image parameters of ``function`` in GLSL ES output."""
        if not self.glsl_es_target:
            return []
        return [
            parameter
            for parameter in getattr(function, "parameters", None) or []
            if self.is_storage_image_type(
                self.type_name_string(getattr(parameter, "param_type", None))
            )
        ]

    def image_declaration_memory_qualifiers(self, vtype, node, names):
        """Memory qualifiers of an opaque resource declaration, with the access its image needs added.

        An image without a format that is only written is ``writeonly``.
        """
        qualifiers = self.resource_memory_qualifiers(node).split()
        if (
            names & self.glsl_write_only_unknown_format_images
            and "writeonly" not in qualifiers
        ):
            qualifiers.append("writeonly")
        uses = self.glsl_es_image_uses(vtype, node, qualifiers)
        if uses is not None:
            qualifiers.append("writeonly" if "store" in uses else "readonly")
            if {"load", "store"} <= uses:
                name = self.glsl_global_identifier_name(node.name)
                self.glsl_es_read_images[name] = self.glsl_generated_module_identifier(
                    ("image-read", name), f"{name}_read"
                )
        return " ".join(qualifiers)

    def glsl_opaque_resource_declaration(
        self, source_name, name, qualifiers, declaration, mapped_type, array_suffix
    ):
        """The declaration of a texture, image or sampler ``name``, and of the image its loads read from."""
        code = self.glsl_vulkan_resources.declaration(
            source_name, name, qualifiers, declaration, mapped_type, array_suffix
        )
        read_name = self.glsl_es_read_images.get(name)
        if read_name is not None:
            readable = re.sub(r"\bwriteonly\b", "readonly", qualifiers)
            declared = re.sub(rf"\b{re.escape(name)}\b", read_name, declaration)
            code += f"{readable} {declared};\n"
        return code

    def glsl_loaded_image_name(self, image):
        """The expression an ``imageLoad`` of ``image`` reads from.

        No local variable has the name of an image here (see ``semantics/resource_shadows.py``).
        """
        rendered = self.generate_expression(image)
        name = re.match(r"\w*", rendered).group()
        read_name = self.glsl_es_read_images.get(name)
        if read_name is None:
            return rendered
        return read_name + rendered[len(name) :]
