"""CUDA and HIP emission of CrossGL storage texel buffers.

A CrossGL ``imageBuffer`` (``iimageBuffer``, ``uimageBuffer``; HLSL ``RWBuffer<T>``, Metal
``texture_buffer<T, access::read_write>``) is a one-dimensional array of formatted texels that a program loads,
stores and changes atomically by integer index. A CUDA surface object cannot be bound to linear memory (CUDA C++
Programming Guide, "Surface Object API": surfaces are created from arrays), so the buffer is passed as the linear
memory itself: ``cgl_image_buffer`` holds the address of the first texel and the number of texels, and the host fills
in both.

The texels have the layout of the declared format, as they have in a surface, and the conversions of
:mod:`.cuda_surface_texels` turn an element into the value ``imageLoad`` returns and back. An access outside the
buffer reads zero and changes nothing (GLSL 4.60, 8.12; Vulkan, "Out-of-bounds texel buffer access").
"""

from ..unhandled import UNHANDLED
from .cuda_surface_texels import (
    TEXEL_VECTOR_TYPES,
    SurfaceTexel,
    UnsupportedSurfaceTexel,
)

STORAGE_TEXEL_BUFFER_KINDS = {
    "imageBuffer": "float",
    "iimageBuffer": "int",
    "uimageBuffer": "uint",
}

STORAGE_TEXEL_BUFFER_TYPE = "cgl_image_buffer"

_ATOMIC_FUNCTIONS = {
    "imageAtomicAdd": ("add", "atomicAdd"),
    "imageAtomicMin": ("min", "atomicMin"),
    "imageAtomicMax": ("max", "atomicMax"),
    "imageAtomicAnd": ("and", "atomicAnd"),
    "imageAtomicOr": ("or", "atomicOr"),
    "imageAtomicXor": ("xor", "atomicXor"),
    "imageAtomicExchange": ("exchange", "atomicExch"),
    "imageAtomicCompSwap": ("compare_exchange", "atomicCAS"),
}
# The atomic operations CUDA and HIP define for ``float``.
_FLOAT_ATOMICS = frozenset({"imageAtomicAdd", "imageAtomicExchange"})

_DESCRIPTOR = f"""// A storage texel buffer: linear memory of texels in the declared format, and their number.
struct {STORAGE_TEXEL_BUFFER_TYPE}
{{
    void* texels;
    unsigned int width;
}};"""

_READ = f"""template <typename T>
__device__ inline T cgl_image_buffer_read({STORAGE_TEXEL_BUFFER_TYPE} image, int index)
{{
    return (unsigned int)index < image.width ? static_cast<const T*>(image.texels)[index] : T{{}};
}}"""

_WRITE = f"""template <typename T>
__device__ inline void cgl_image_buffer_write({STORAGE_TEXEL_BUFFER_TYPE} image, int index, T texel)
{{
    if ((unsigned int)index < image.width)
        static_cast<T*>(image.texels)[index] = texel;
}}"""


def storage_texel_buffer_type(type_name):
    """The CrossGL storage texel-buffer type ``type_name`` names, or ``None``."""
    text = str(type_name or "").split("[", 1)[0].strip()
    return text if text in STORAGE_TEXEL_BUFFER_KINDS else None


def _atomic_helper(name, function, compares):
    expected = "T expected, " if compares else ""
    operands = "expected, value" if compares else "value"
    return (
        "template <typename T>\n"
        f"__device__ inline T {name}({STORAGE_TEXEL_BUFFER_TYPE} image, int index, {expected}T value)\n"
        "{\n"
        "    if ((unsigned int)index >= image.width)\n"
        "        return T(0);\n"
        f"    return {function}(static_cast<T*>(image.texels) + index, {operands});\n"
        "}"
    )


class CudaStorageTexelBufferMixin:
    """Storage texel-buffer accesses of the CUDA and HIP generators.

    The generator provides ``helper_functions``, ``resource_base_type``, ``resource_expression_type``,
    ``refuse_lowering``, ``resource_backend_name`` and the surface elements of :class:`.CudaSurfaceTexelMixin`.
    """

    def declare_storage_texel_buffer(self, type_name):
        """Write the descriptor's definition for a program that names a storage texel buffer."""
        if storage_texel_buffer_type(type_name) is not None:
            self.helper_functions.setdefault(STORAGE_TEXEL_BUFFER_TYPE, _DESCRIPTOR)

    def resource_call_result_type(self, func_name, raw_args):
        """The type of a load, atomic operation or size of a storage texel buffer without a format."""
        buffer_type = (
            storage_texel_buffer_type(
                self.resource_base_type(self.resource_expression_type(raw_args[0]))
            )
            if raw_args
            else None
        )
        if buffer_type is not None:
            kind = STORAGE_TEXEL_BUFFER_KINDS[buffer_type]
            if func_name == "imageLoad" and (
                self.storage_image_texel(raw_args[0]) is None
            ):
                return TEXEL_VECTOR_TYPES[kind]
            if func_name in _ATOMIC_FUNCTIONS:
                return kind
            if func_name in {"imageSize", "textureSize"}:
                return "int"
        return super().resource_call_result_type(func_name, raw_args)

    def storage_texel_buffer_call(self, func_name, raw_args, args):
        """An ``image*`` call on a storage texel buffer, or ``UNHANDLED`` for any other call."""
        if not (raw_args and func_name) or not func_name.startswith(
            ("image", "texture", "texel")
        ):
            return UNHANDLED
        buffer_type = storage_texel_buffer_type(
            self.resource_base_type(self.resource_expression_type(raw_args[0]))
        )
        if buffer_type is None:
            return UNHANDLED
        self.declare_storage_texel_buffer(buffer_type)
        if func_name in {"imageSize", "textureSize"}:
            return f"((int){args[0]}.width)"
        kind = STORAGE_TEXEL_BUFFER_KINDS[buffer_type]
        texel = self.storage_image_texel(raw_args[0])
        backend = self.resource_backend_name()
        if func_name == "imageLoad" and len(args) == 2:
            return self._storage_texel_buffer_load(raw_args, args, kind, texel)
        if func_name == "imageStore" and len(args) == 3:
            return self._storage_texel_buffer_store(raw_args, args, kind, texel)
        if func_name in _ATOMIC_FUNCTIONS:
            return self._storage_texel_buffer_atomic(
                func_name, raw_args, args, kind, texel
            )
        return self.refuse_lowering(
            f"{backend} storage texel buffer call: '{func_name}' with {len(args)} "
            f"argument(s) is not an operation on a {buffer_type}",
            "0",
        )

    def _storage_texel_element(self, func_name, args, kind, texel, placeholder):
        """``(element type, None)`` of the texels, or ``(None, refusal)``."""
        if texel is None:
            return TEXEL_VECTOR_TYPES[kind], None
        if isinstance(texel, SurfaceTexel):
            return texel.element, None
        if isinstance(texel, UnsupportedSurfaceTexel):
            return None, self.surface_texel_refusal(
                func_name, args[0], texel, placeholder
            )
        return None, self.refuse_lowering(
            f"{self.resource_backend_name()} {func_name} on storage texel buffer "
            f"'{args[0]}': {texel.spelled} leaves the texel format to the bound view, "
            "and linear memory has none",
            placeholder,
        )

    def _storage_texel_buffer_load(self, raw_args, args, kind, texel):
        denied = self.image_access_diagnostic(
            "imageLoad", f"{kind} texel buffer", raw_args[0]
        )
        if denied is not None:
            return denied
        element, refusal = self._storage_texel_element(
            "imageLoad",
            args,
            kind,
            texel,
            f"make_{TEXEL_VECTOR_TYPES[kind]}(0, 0, 0, 0)",
        )
        if refusal is not None:
            return refusal
        self.helper_functions.setdefault("cgl_image_buffer_read", _READ)
        read = f"cgl_image_buffer_read<{element}>({args[0]}, {args[1]})"
        return self.surface_texel_load(
            read, texel, self.surface_texel_load_width(raw_args)
        )

    def _storage_texel_buffer_store(self, raw_args, args, kind, texel):
        denied = self.image_access_diagnostic(
            "imageStore", f"{kind} texel buffer", raw_args[0]
        )
        if denied is not None:
            return denied
        element, refusal = self._storage_texel_element(
            "imageStore", args, kind, texel, "((void)0)"
        )
        if refusal is not None:
            return refusal
        self.helper_functions.setdefault("cgl_image_buffer_write", _WRITE)
        value = self.surface_texel_store_value(raw_args[2], args[2], texel)
        return f"cgl_image_buffer_write<{element}>({args[0]}, {args[1]}, {value})"

    def _storage_texel_buffer_atomic(self, func_name, raw_args, args, kind, texel):
        """An atomic operation on a texel of one 32-bit channel, the only ones GLSL and HLSL allow."""
        denied = self.image_atomic_access_diagnostic(
            func_name, f"{kind} texel buffer", raw_args[0]
        )
        if denied is not None:
            return denied
        compares = func_name == "imageAtomicCompSwap"
        if len(args) != (4 if compares else 3) or not (
            isinstance(texel, SurfaceTexel) and texel.passes_through(1)
        ):
            return self.refuse_lowering(
                f"{self.resource_backend_name()} {func_name} on storage texel buffer "
                f"'{args[0]}': an atomic operation needs a format of one 32-bit channel",
                "0",
            )
        if kind == "float" and func_name not in _FLOAT_ATOMICS:
            return self.refuse_lowering(
                f"{self.resource_backend_name()} {func_name} on storage texel buffer "
                f"'{args[0]}': there is no such atomic operation on float",
                "0",
            )
        suffix, function = _ATOMIC_FUNCTIONS[func_name]
        name = f"cgl_image_buffer_atomic_{suffix}"
        self.helper_functions.setdefault(name, _atomic_helper(name, function, compares))
        return f"{name}<{texel.element}>({', '.join(args)})"
