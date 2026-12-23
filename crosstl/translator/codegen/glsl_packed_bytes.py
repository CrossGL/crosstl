"""Result types of HLSL's 8-bit packing intrinsics, and CrossGL ``infinity()``, in GLSL output.

The GLSL generator lowers HLSL ``pack_u8``, ``pack_s8``, ``pack_clamp_u8``, ``pack_clamp_s8``, ``unpack_u8u32``,
``unpack_s8s32``, ``unpack_u8u16``, ``unpack_s8s16``, ``dot4add_u8packed`` and ``dot4add_i8packed`` to bit operations
(``OpenGLTables.PACKED_BYTE_INTRINSICS`` and ``PACKED_DOT4ADD_LANES``). HLSL converts their results implicitly to a
variable of the other signedness, as in ``int4 v = unpack_u8u32(p);``; GLSL has no implicit conversion from an
unsigned to a signed integer type (GLSL 4.60 section 4.1.10), so the generator converts such an assignment when it
knows the value's type. These are the HLSL result types (HLSL Shader Model 6.6, "Packed 8-Bit Integer Intrinsics"):
the packed forms are 32-bit ``uint8_t4_packed``/``int8_t4_packed`` words, which CrossGL holds as ``uint``.

CrossGL's ``infinity()`` is positive infinity. GLSL has no such function or literal; ``uintBitsToFloat`` of the
binary32 infinity encoding gives it (GLSL 4.60 section 8.4), the form the generator's numeric helpers already use.
"""

PACKED_BYTE_RESULT_TYPES = {
    "pack_u8": "uint",
    "pack_s8": "uint",
    "pack_clamp_u8": "uint",
    "pack_clamp_s8": "uint",
    "unpack_u8u32": "uvec4",
    "unpack_s8s32": "ivec4",
    # The 16-bit unpacks return uint16_t4/int16_t4, which GLSL output holds
    # as uvec4/ivec4, the same lanes the byte split produces.
    "unpack_u8u16": "uvec4",
    "unpack_s8s16": "ivec4",
    "dot4add_u8packed": "uint",
    "dot4add_i8packed": "int",
}

GLSL_POSITIVE_INFINITY = "uintBitsToFloat(0x7f800000u)"


def packed_byte_result_type(generator, func_name):
    """The GLSL type of a call to an HLSL 8-bit packing intrinsic, or ``None`` for any other call."""
    if not isinstance(func_name, str) or func_name in generator.function_return_types:
        return None
    return PACKED_BYTE_RESULT_TYPES.get(func_name)


def glsl_infinity_call(generator, func_name, arguments):
    """``uintBitsToFloat(0x7f800000u)`` for CrossGL ``infinity()``, or ``None`` when the call is not that built-in."""
    if func_name != "infinity" or func_name in generator.function_return_types:
        return None
    if arguments:
        return None
    return GLSL_POSITIVE_INFINITY
