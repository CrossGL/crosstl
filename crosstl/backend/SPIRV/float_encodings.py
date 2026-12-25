"""SPIR-V floating-point encodings, which the importer refuses.

``OpTypeFloat`` takes a width and, since SPIR-V 1.6 revision 5, an optional *Floating Point Encoding* operand
(SPIR-V 1.6 section 3.59): ``BFloat16KHR`` (SPV_KHR_bfloat16), ``Float8E4M3EXT`` and ``Float8E5M2EXT``
(SPV_EXT_float8). Without one the type is IEEE 754 binary16, binary32 or binary64. The importer read the width alone,
so ``OpTypeFloat 16 BFloat16KHR`` imported as ``half`` and every bfloat16 value, constant and conversion changed
meaning without a diagnostic.

A type with an encoding operand is refused instead. CrossGL spells no 8-bit float, and the bfloat16 values the
generators read (``bfloat16``, ``bfloat16vecN``) are not yet the importer's names for any SPIR-V type, its constants
or its conversions.
"""

from __future__ import annotations

from ...translator.diagnostics import CODE_PREFIX, TranslationDiagnostic

__all__ = ["SpirvFloatEncodingUnsupportedError", "check_float_encoding"]


class SpirvFloatEncodingUnsupportedError(TranslationDiagnostic):
    """An ``OpTypeFloat`` whose floating-point encoding operand CrossGL has no type for."""

    def __init__(self, width, encoding):
        self.width = width
        self.encoding = encoding
        self.missing_capabilities = (f"spirv.FPEncoding.{encoding}",)
        super().__init__(
            f"SPIR-V OpTypeFloat {width} {encoding}: the importer has no CrossGL type for the {encoding} "
            "floating-point encoding",
            target="cgl",
            code=f"{CODE_PREFIX}spirv-float-encoding-unsupported",
        )


def check_float_encoding(operands):
    """Refuse an ``OpTypeFloat`` whose ``operands`` add a floating-point encoding to the width."""
    if len(operands) > 1:
        raise SpirvFloatEncodingUnsupportedError(operands[0], operands[1])
