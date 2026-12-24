"""The ``<simd/simd.h>`` aliases of Metal's vector and matrix types.

Apple's SIMD library names the Metal vector and matrix types with C aliases that both Metal and host code share:
``simd_float2`` and ``vector_float2`` are ``float2``, and ``simd_float4x3`` and ``matrix_float4x3`` are
``float4x3`` (four columns of three rows, as in Metal); its C++ interface spells them ``simd::float2`` and
``simd::float4x3``. Metal shaders use them as types and as constructors (``vector_float2(viewport)``). :data:`SIMD_TYPE_ALIASES` maps each alias to its Metal type, so the importer maps it
like that type wherever it appears. :func:`expand_simd_type_aliases` writes the Metal type in the preprocessed source, so
template and member function lowering resolve ``void grow(simd::float3 point)`` like ``void grow(float3 point)``.
"""

import re

_VECTOR_ELEMENTS = ("float", "half", "int", "uint", "short", "ushort", "char", "uchar")
_MATRIX_ELEMENTS = ("float", "half")
_SIZES = (2, 3, 4)

SIMD_TYPE_ALIASES = {
    **{
        f"{prefix}_{element}{size}": f"{element}{size}"
        for prefix in ("simd", "vector")
        for element in _VECTOR_ELEMENTS
        for size in _SIZES
    },
    **{
        f"{prefix}_{element}{columns}x{rows}": f"{element}{columns}x{rows}"
        for prefix in ("simd", "matrix")
        for element in _MATRIX_ELEMENTS
        for columns in _SIZES
        for rows in _SIZES
    },
    **{
        f"simd::{element}{size}": f"{element}{size}"
        for element in _VECTOR_ELEMENTS
        for size in _SIZES
    },
    **{
        f"simd::{element}{columns}x{rows}": f"{element}{columns}x{rows}"
        for element in _MATRIX_ELEMENTS
        for columns in _SIZES
        for rows in _SIZES
    },
}

_ALIAS_RE = re.compile(
    r"(?<![\w.:])(?<!->)(?:::\s*)?(?P<alias>simd\s*::\s*[a-z]+[2-4](?:x[2-4])?|(?:simd|vector|matrix)_[a-z]+[2-4](?:x[2-4])?)\b"
)


def _declares(code, name):
    """Whether ``code`` declares the type ``name`` itself, whose uses are then its own."""
    return (
        re.search(
            rf"\b(?:struct|class|union|enum|using)\s+{name}\b|\btypedef\b[^;{{}}]*\b{name}\s*;",
            code,
        )
        is not None
    )


def expand_simd_type_aliases(preprocessor, code):
    """Replace each SIMD library alias in ``code`` by the Metal type it names.

    A name the source declares itself keeps the source's meaning, as do names in comments and literals.
    """
    matches = [
        (match, re.sub(r"\s+", "", match.group("alias")))
        for match in _ALIAS_RE.finditer(code)
    ]
    own_names = {
        alias
        for alias in {alias for _match, alias in matches}
        if "::" not in alias and _declares(code, alias)
    }
    matches = [
        (match, SIMD_TYPE_ALIASES[alias])
        for match, alias in matches
        if alias in SIMD_TYPE_ALIASES and alias not in own_names
    ]
    if not matches:
        return code
    ignored_spans = preprocessor._find_comment_and_literal_spans(code)
    return preprocessor._apply_text_replacements(
        code,
        [
            (match.start(), match.end(), metal_type)
            for match, metal_type in matches
            if preprocessor._containing_span(match.start(), ignored_spans) is None
        ],
    )
