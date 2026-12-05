"""Formatted surface stores and loads for storage images whose bound view decides the texel format.

A CrossGL storage image with ``@texel(unorm, vec4)`` or ``@texel(snorm, float)`` (HLSL
``RWTexture2D<unorm float4>``) holds normalized texels in the format of the view bound to it: ``rgba8``,
``rgba16`` and ``r8_snorm`` all fit. The generator cannot name the surface element that ``surf2Dwrite`` writes
as raw bytes (:mod:`.cuda_surface_texels`), so the hardware converts the value instead:

- CUDA: PTX ``sust.p`` is a formatted store. It writes a vector of 32-bit values to a surface sample, converting
  them to the surface's format; components the format lacks are ignored, and the x coordinate counts samples
  rather than bytes (PTX ISA, "Surface Instructions: sust"; ``.1d``, ``.2d`` and ``.3d`` geometries). PTX has no
  formatted surface load (``suld`` reads raw bytes only), so ``imageLoad`` of such an image is refused.
- HIP: ``__ockl_image_store_*`` and ``__ockl_image_load_*`` (``hip/amd_detail/ockl_image.h``, the functions HIP's
  own ``surf*write`` and ``surf*read`` call) store and load a ``float4`` through the image descriptor's format at a
  pixel coordinate, for 1D, 2D and 3D images and 1D and 2D arrays.

A value narrower than four components takes the texel fill for the components it lacks (0, 0, 1), and a scalar is
splatted, as a store to an image with a known format does. A load in a narrower context keeps the leading
components. Cube images have no formatted surface access here and are refused.
"""

from dataclasses import dataclass

NORMALIZATIONS = frozenset({"unorm", "snorm"})

COMPONENTS = "xyzw"


@dataclass(frozen=True)
class FormattedSurfaceTexel:
    """A normalized float texel whose size and format the bound view decides."""

    name: str
    normalization: str
    count: int
    kind: str = "float"

    @property
    def vector(self):
        """The four-component CUDA type a formatted access converts through."""
        return "float4"

    def value_type(self, width):
        """The CUDA type of a CrossGL value of ``width`` components."""
        return "float" if width == 1 else f"float{width}"

    @property
    def spelled(self):
        """The ``@texel`` attribute this texel came from, for diagnostics."""
        texel_type = "float" if self.count == 1 else f"vec{self.count}"
        return f"@texel({self.normalization}, {texel_type})"


def formatted_surface_texel(arguments, texel_types):
    """The :class:`FormattedSurfaceTexel` of ``@texel(unorm|snorm, T)`` arguments, or ``None``.

    ``texel_types`` maps a CrossGL texel type to its component kind and count.
    """
    if len(arguments) != 2 or arguments[0] not in NORMALIZATIONS:
        return None
    kind, count = texel_types.get(arguments[1], (None, None))
    if kind != "float":
        return None
    return FormattedSurfaceTexel(f"{arguments[0]}_{arguments[1]}", arguments[0], count)


# The CrossGL coordinate components of each image dimension; a 1D image's coordinate is a scalar.
_COORDINATES = {
    "1D": (),
    "1DArray": ("x", "y"),
    "2D": ("x", "y"),
    "2DArray": ("x", "y", "z"),
    "3D": ("x", "y", "z"),
}

# PTX sust.p geometry and coordinate vector of each CUDA image dimension; a 3d vector has four elements.
_CUDA_GEOMETRIES = {
    "1D": ("1d", "{%1}"),
    "2D": ("2d", "{%1, %2}"),
    "3D": ("3d", "{%1, %2, %3, %3}"),
}

# The ockl image function suffix and ockl coordinate of each HIP image dimension; a layer follows x and y.
_HIP_GEOMETRIES = {
    "1D": ("1D", "(int)coord"),
    "1DArray": ("1Da", "int2((int)coord.x, (int)coord.y).data"),
    "2D": ("2D", "int2((int)coord.x, (int)coord.y).data"),
    "2DArray": ("2Da", "int4((int)coord.x, (int)coord.y, (int)coord.z, 0).data"),
    "3D": ("3D", "int4((int)coord.x, (int)coord.y, (int)coord.z, 0).data"),
}


def image_dimension(image_type):
    """``1D``, ``1DArray``, ``2D``, ``2DArray`` or ``3D`` for a CrossGL image type; ``None`` for cubes and others."""
    text = str(image_type)
    if "Cube" in text or "MS" in text:
        return None
    for dimension in ("1DArray", "2DArray", "1D", "2D", "3D"):
        if dimension in text:
            return dimension
    return None


class CudaFormattedSurfaceMixin:
    """Formatted ``imageStore`` and ``imageLoad`` of the CUDA and HIP generators.

    The generator provides ``helper_functions``, ``refuse_lowering``, ``resource_backend_name``,
    ``zero_float4`` and :meth:`.CudaSurfaceTexelMixin.surface_texel_store_value`.
    """

    def formatted_surface_call(
        self, func_name, raw_args, args, image_type, texel, width=4
    ):
        """The formatted access of ``imageLoad`` or ``imageStore`` on an image of ``texel``."""
        backend = self.resource_backend_name()
        hip = backend == "HIP"
        dimension = image_dimension(image_type)
        geometries = _HIP_GEOMETRIES if hip else _CUDA_GEOMETRIES
        placeholder = self.zero_float4 if func_name == "imageLoad" else "((void)0)"
        image_name = args[0]
        if func_name == "imageLoad" and not hip:
            return self.refuse_lowering(
                f"{backend} imageLoad on storage image '{image_name}': {texel.spelled} "
                "leaves the texel format to the bound view, and PTX has no formatted "
                "surface load (suld reads raw bytes)",
                placeholder,
            )
        if dimension not in geometries:
            return self.refuse_lowering(
                f"{backend} {func_name} on storage image '{image_name}': {texel.spelled} "
                f"leaves the texel format to the bound view, and {image_type} has no "
                f"formatted surface {'load' if func_name == 'imageLoad' else 'store'} "
                f"in {backend}",
                placeholder,
            )
        coord = args[1]
        if func_name == "imageLoad":
            helper = self._hip_formatted_load_helper(dimension, width)
            return f"{helper}({image_name}, {coord})"
        value = self.surface_texel_store_value(raw_args[2], args[2], texel)
        helper = (
            self._hip_formatted_store_helper(dimension)
            if hip
            else self._cuda_formatted_store_helper(dimension)
        )
        return f"{helper}({image_name}, {coord}, {value})"

    def formatted_surface_value(self, value, width):
        """``value``, of ``width`` components, as the ``float4`` a formatted store converts."""
        if width not in {1, 2, 3}:
            return value
        name = f"cgl_formatted_texel{width}"
        parameter = "float" if width == 1 else f"float{width}"
        sources = [
            "v" if width == 1 else f"v.{COMPONENTS[index]}" if index < width else fill
            for index, fill in enumerate(("0.0f", "0.0f", "0.0f", "1.0f"))
        ]
        self.helper_functions.setdefault(
            name,
            f"__device__ inline float4 {name}({parameter} v)\n"
            "{\n"
            f"    return make_float4({', '.join(sources)});\n"
            "}",
        )
        return f"{name}({value})"

    def _cuda_formatted_store_helper(self, dimension):
        geometry, coordinates = _CUDA_GEOMETRIES[dimension]
        name = f"cgl_formatted_store_{geometry}"
        components = _COORDINATES[dimension]
        operands = [f'"r"((int)coord.{c})' for c in components] or ['"r"((int)coord)']
        values = ", ".join(f"%{len(operands) + 1 + index}" for index in range(4))
        inputs = ", ".join(
            ['"l"(surface)']
            + operands
            + [f'"f"(value.{component})' for component in COMPONENTS]
        )
        self.helper_functions.setdefault(
            name,
            "// PTX sust.p converts the value to the surface's format; x counts samples.\n"
            "template <typename Coord>\n"
            f"__device__ inline void {name}(cudaSurfaceObject_t surface, Coord coord, "
            "float4 value)\n"
            "{\n"
            f'    asm volatile("sust.p.{geometry}.v4.b32.trap [%0, {coordinates}], '
            f'{{{values}}};"\n'
            f"                 :: {inputs}\n"
            '                 : "memory");\n'
            "}",
        )
        return name

    def _hip_formatted_store_helper(self, dimension):
        suffix, coordinates = _HIP_GEOMETRIES[dimension]
        name = f"cgl_formatted_store_{suffix}"
        self.helper_functions.setdefault(
            name,
            "// The image descriptor's format converts the value; x counts pixels.\n"
            "template <typename Coord>\n"
            f"__device__ inline void {name}(hipSurfaceObject_t surface, Coord coord, "
            "float4 value)\n"
            "{\n"
            f"    __ockl_image_store_{suffix}(\n"
            "        (unsigned int ADDRESS_SPACE_CONSTANT*)surface,\n"
            f"        {coordinates},\n"
            "        value.data);\n"
            "}",
        )
        return name

    def _hip_formatted_load_helper(self, dimension, width):
        suffix, coordinates = _HIP_GEOMETRIES[dimension]
        name = f"cgl_formatted_load_{suffix}" + ("" if width == 4 else str(width))
        result_type = "float" if width == 1 else f"float{width}"
        if width == 4:
            result = "texel"
        elif width == 1:
            result = "texel.x"
        else:
            leading = ", ".join(f"texel.{c}" for c in COMPONENTS[:width])
            result = f"make_{result_type}({leading})"
        self.helper_functions.setdefault(
            name,
            "// The image descriptor's format converts the texel; x counts pixels.\n"
            "template <typename Coord>\n"
            f"__device__ inline {result_type} {name}(hipSurfaceObject_t surface, "
            "Coord coord)\n"
            "{\n"
            "    float4 texel;\n"
            f"    texel.data = __ockl_image_load_{suffix}(\n"
            "        (unsigned int ADDRESS_SPACE_CONSTANT*)surface,\n"
            f"        {coordinates});\n"
            f"    return {result};\n"
            "}",
        )
        return name
