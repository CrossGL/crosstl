"""Names a CrossGL program may use that OpenCL C reserves.

OpenCL C 3.0 reserves the C99 keywords, its own address-space, access and function qualifiers (section 6.7), its
built-in type names (section 6.3) and the names of its built-in functions (section 6.15). Clang declares every
built-in function ``overloadable``, so a program function of the same name does not compile, and a variable named
like a qualifier does not parse. :func:`cl_name` gives each such program name a trailing underscore; a name that
then collides with another program name is refused by the emitter.
"""

from __future__ import annotations

import re

from ..semantics.opencl_intrinsics import (
    ENQUEUE_CONSTANTS,
    ENQUEUE_FUNCTIONS,
    PIPE_FUNCTIONS,
)

__all__ = ["cl_name", "is_reserved"]

_KEYWORDS = frozenset("""
    auto break case char const continue default do double else enum extern float for goto if inline int long
    register restrict return short signed sizeof static struct switch typedef union unsigned void volatile while
    _Bool _Complex _Imaginary bool true false half uchar ushort uint ulong size_t ptrdiff_t intptr_t uintptr_t
    __global global __local local __constant constant __private private __generic generic __kernel kernel
    __read_only read_only __write_only write_only __read_write read_write uniform pipe __attribute__ main
    image1d_t image2d_t image3d_t image1d_array_t image2d_array_t image1d_buffer_t image2d_depth_t
    image2d_array_depth_t image2d_msaa_t image2d_array_msaa_t image2d_msaa_depth_t image2d_array_msaa_depth_t
    kernel_enqueue_flags_t clk_profiling_info
    sampler_t event_t queue_t ndrange_t clk_event_t reserve_id_t cl_mem_fence_flags memory_order memory_scope
    atomic_int atomic_uint atomic_long atomic_ulong atomic_float atomic_double atomic_half atomic_intptr_t
    atomic_uintptr_t atomic_size_t atomic_ptrdiff_t atomic_flag NULL
    CLK_LOCAL_MEM_FENCE CLK_GLOBAL_MEM_FENCE CLK_IMAGE_MEM_FENCE CLK_NULL_RESERVE_ID
    """.split())
# The built-in functions of OpenCL C 3.0 (section 6.15) whose names have no family prefix below.
_BUILTIN_FUNCTIONS = frozenset("""
    abs abs_diff acos acosh acospi add_sat all any asin asinh asinpi atan atan2 atan2pi atanh atanpi barrier
    bit_reverse bitselect cbrt ceil clamp clz copysign cos cosh cospi cross ctz degrees distance dot erf erfc exp
    exp10 exp2 expm1 fabs fast_distance fast_length fast_normalize fdim floor fma fmax fmin fmod fract frexp hadd
    hypot ilogb isequal isfinite isgreater isgreaterequal isinf isless islessequal islessgreater isnan isnormal
    isnotequal isordered isunordered ldexp length lgamma lgamma_r log log10 log1p log2 logb mad mad24 mad_hi
    mad_sat max maxmag min minmag mix modf mul24 mul_hi nan nextafter normalize popcount pow pown powr radians
    remainder remquo rhadd rint rootn rotate round rsqrt select shuffle shuffle2 sign signbit sin sincos sinh sinpi
    smoothstep sqrt step sub_sat tan tanh tanpi tgamma trunc upsample printf vec_step
    """.split())
# Families of built-in functions, each named by its prefix (sections 6.15.3 to 6.15.17).
_BUILTIN_PREFIXES = (
    "convert_",
    "as_",
    "get_",
    "atomic_",
    "atom_",
    "sub_group_",
    "work_group_",
    "vload",
    "vstore",
    "read_image",
    "write_image",
    "native_",
    "half_",
    "async_",
    "mem_fence",
    "read_mem_fence",
    "write_mem_fence",
    "prefetch",
    "enqueue_",
    "to_global",
    "to_local",
    "to_private",
    "wait_group_events",
    "__",
)
# A built-in vector type name: float4, uchar16, ...
_VECTOR_TYPE = re.compile(
    r"(?:char|uchar|short|ushort|int|uint|long|ulong|half|float|double|bool)(?:2|3|4|8|16)"
)


def is_reserved(name: str) -> bool:
    """Whether a program may not declare ``name`` in OpenCL C."""
    return (
        name in _KEYWORDS
        or name in _BUILTIN_FUNCTIONS
        or name in PIPE_FUNCTIONS
        or name in ENQUEUE_CONSTANTS
        or name in ENQUEUE_FUNCTIONS
        or name.startswith(_BUILTIN_PREFIXES)
        or _VECTOR_TYPE.fullmatch(name) is not None
    )


def cl_name(name: str) -> str:
    """The OpenCL C spelling of a program-declared name.

    A reserved word or built-in function name gains a trailing underscore; a name that starts like a family of
    built-in functions (``as_``, ``get_``, ``__``...) is still reserved with one, so it gains a ``cgl_`` prefix.
    """
    if name.startswith(_BUILTIN_PREFIXES):
        return f"cgl_{name.lstrip('_')}"
    if is_reserved(name):
        return f"{name}_"
    return name
