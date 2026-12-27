"""Texel widths of rust-gpu image calls as CrossGL four-component texels.

CrossGL's image and texture calls follow GLSL: ``imageLoad`` and ``texture`` return a four-component vector and
``imageStore`` takes one (GLSL 4.60 sections 8.9 and 8.12). rust-gpu's ``Image`` methods instead read and write
``SampledType::SampleResult``, whose width is the image's component count: one for ``format = r32f``, two for
``rg32f``, three for ``r11f_g11f_b10f``, the ``components = N`` argument of an ``unknown`` format, and four otherwise
(``spirv-std`` ``Image!`` macro). The importer narrows each read to that width with a swizzle and widens each written
value to four components, so ``let v: f32 = img.read(c)`` becomes ``float v = imageLoad(img, c).x``.
"""

import re

__all__ = ["RustImageTexelMixin"]

# The component counts of spirv-std's ImageFormat variants, by the lower-case names the Image! macro accepts.
_FORMAT_COMPONENTS = {
    **dict.fromkeys(
        "rgba32f rgba16f rgba8 rgba8_snorm rgba16 rgb10_a2 rgba16_snorm rgba32i rgba16i rgba8i rgba32ui rgba16ui "
        "rgba8ui rgb10_a2ui".split(),
        4,
    ),
    "r11f_g11f_b10f": 3,
    **dict.fromkeys(
        "rg32f rg16f rg16 rg8 rg16_snorm rg8_snorm rg32i rg16i rg8i rg32ui rg16ui rg8ui".split(),
        2,
    ),
    **dict.fromkeys(
        "r32f r16f r16 r8 r16_snorm r8_snorm r32i r16i r8i r32ui r16ui r8ui r64ui r64i".split(),
        1,
    ),
}
# The Image methods whose result is SampledType::SampleResult (spirv-std src/image.rs). Gathers, depth-reference
# samples and size queries return fixed-width values and keep their CrossGL spelling.
_SAMPLE_RESULT_METHODS = frozenset(
    {
        "read",
        "read_subpass",
        "fetch",
        "fetch_with",
        "fetch_with_lod",
        "sample",
        "sample_bias",
        "sample_by_lod",
        "sample_by_gradient",
        "sample_with",
        "sample_with_project_coordinate",
    }
)
_DEPTH_REFERENCE_METHODS = frozenset(
    {
        "sample_depth_reference",
        "sample_depth_reference_by_lod",
        "sample_depth_reference_by_gradient",
        "sample_depth_reference_with",
        "sample_depth_reference_with_project_coordinate",
        "sample_depth_reference_with_project_coordinate_by_lod",
        "sample_depth_reference_with_project_coordinate_by_gradient",
        "sample_depth_reference_with_project_coordinate_with",
    }
)
_VECTORS = {"f32": "Vec", "u32": "UVec", "i32": "IVec"}
_SAMPLED_IMAGE = re.compile(r"(?:\w+::)*SampledImage\s*<(.*)>", re.DOTALL)
_SWIZZLES = {1: ".x", 2: ".xy", 3: ".xyz"}
_REFERENCE_PREFIX = re.compile(r"^&\s*(?:'\w+\s+)?(?:mut\s+)?")
_INTEGER_RESOURCE = re.compile(r"^([iu])(?:image|sampler|texture|subpassInput)")


class RustImageTexelMixin:
    """Narrows rust-gpu image reads and widens image writes to CrossGL's four-component texels."""

    def image_texel_components(self, obj, receiver_type=None):
        """The width of an ``Image!`` receiver's texels, or ``None`` when its type is not an ``Image!`` macro."""
        if receiver_type is None:
            receiver_type = self.lookup_value_type(obj)
        found = self.image_macro_of(receiver_type)
        return None if found is None else self.image_macro_components(*found)

    def image_macro_of(self, receiver_type):
        """The ``Image!`` macro behind ``receiver_type``, as its text and its arguments, or ``None``."""
        seen = set()
        while isinstance(receiver_type, str) and receiver_type not in seen:
            seen.add(receiver_type)
            raw_type = _REFERENCE_PREFIX.sub("", receiver_type.strip())
            config = self.parse_image_macro_type(raw_type)
            if config is not None:
                return raw_type, config
            receiver_type = self.resolve_type_alias_target(raw_type)
        return None

    def image_method_value_type(self, receiver_type, method_name):
        """The Rust type of the value that the ``Image`` method ``method_name`` returns, or ``None``."""
        if not isinstance(receiver_type, str):
            return None
        if method_name in _DEPTH_REFERENCE_METHODS:
            return "f32" if self.image_macro_of(receiver_type) else None
        if method_name != "gather" and method_name not in _SAMPLE_RESULT_METHODS:
            return None
        combined = _SAMPLED_IMAGE.fullmatch(
            _REFERENCE_PREFIX.sub("", receiver_type.strip())
        )
        found = self.image_macro_of(combined[1] if combined else receiver_type)
        if found is None:
            return None
        text, config = found
        scalar = config.get("type")
        if scalar is None:
            image_format = str(config.get("format") or "").rsplit("::", 1)[-1].lower()
            ending = re.search(r"\d(ui|i)?$", image_format.strip())
            scalar = {"ui": "u32", "i": "i32"}.get(ending and ending[1], "f32")
        vector = _VECTORS.get(scalar)
        if vector is None:
            return None
        width = (
            4 if method_name == "gather" else self.image_macro_components(text, config)
        )
        return scalar if width == 1 else f"{vector}{width}"

    def image_macro_components(self, raw_type, config):
        image_format = (
            str(config.get("format") or "").rsplit("::", 1)[-1].strip().lower()
        )
        components = _FORMAT_COMPONENTS.get(image_format)
        if components is not None:
            return components
        match = re.search(r"\bcomponents\s*=\s*(\d+)", raw_type)
        return int(match.group(1)) if match else 4

    def narrow_image_texel(self, method_name, call, components):
        """Swizzle a four-component CrossGL read down to the width the rust-gpu method returns."""
        if components in _SWIZZLES and method_name in _SAMPLE_RESULT_METHODS:
            return f"{call}{_SWIZZLES[components]}"
        return call

    def widen_image_texel(self, value, components, mapped_resource_type):
        """Pad a written texel of ``components`` components to the four CrossGL's ``imageStore`` takes."""
        if components not in _SWIZZLES:
            return value
        match = _INTEGER_RESOURCE.match(mapped_resource_type)
        prefix = match.group(1) if match else ""
        zero = {"i": "0", "u": "0u"}.get(prefix, "0.0")
        if components == 1:
            return f"{prefix}vec4({value})"
        padding = ", ".join([zero] * (4 - components))
        return f"{prefix}vec4({value}, {padding})"
