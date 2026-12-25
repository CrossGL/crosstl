"""Checks of the 64-bit interlocked members of an HLSL byte-address buffer.

``RWByteAddressBuffer`` has ``InterlockedAdd64`` and seven others for a 64-bit word, and ``InterlockedCompareStore64``.
DXC converts any argument without a warning: a ``float`` value is truncated to an integer and a ``bool`` becomes 0 or
1. The 32-bit members refuse such a value, and these do as well. An integer of either width is a value of the word,
and ``InterlockedMin64`` and ``InterlockedMax64`` choose the signed operation from it.
"""

from __future__ import annotations

from ..refusals import DirectXRefusal

__all__ = ["DirectXWideByteAtomicMixin"]

_VALUE = ((2, 3), ((1, "value"),), 2)
_OPERATIONS = {
    **{
        f"Interlocked{name}64": _VALUE
        for name in ("Add", "Min", "Max", "And", "Or", "Xor", "Exchange")
    },
    "InterlockedCompareExchange64": ((4,), ((1, "compare value"), (2, "value")), 3),
    "InterlockedCompareStore64": ((3,), ((1, "compare value"), (2, "value")), None),
}
_WIDE = frozenset({"int64_t", "uint64_t"})
_INTEGERS = _WIDE | {"int", "uint", "int16_t", "uint16_t", "min16int", "min16uint"}


class DirectXWideByteAtomicMixin:
    """64-bit byte-address atomic members of ``HLSLCodeGen``."""

    def hlsl_wide_byte_atomic_operations(self):
        """Argument counts, value arguments and position of the original value, by member name."""
        return _OPERATIONS

    def hlsl_wide_byte_atomic_type(self, argument):
        """The HLSL type of ``argument``, or ``None`` when it cannot be told."""
        name = self.type_name_string(self.expression_result_type(argument))
        name = (
            str(self.map_type(name)) if name else self.scalar_expression_kind(argument)
        )
        return name or None

    def validate_hlsl_wide_byte_atomic(self, method_name, args):
        """Refuse the arguments of ``method_name`` that DXC would convert to other values."""
        prefix = self.hlsl_byteaddress_interlocked_error_prefix(method_name)
        _arities, values, original = _OPERATIONS[method_name]
        self.validate_hlsl_byteaddress_interlocked_uint_input(
            method_name, args, 0, "address"
        )
        for index, role in values:
            found = self.hlsl_wide_byte_atomic_type(args[index])
            if found is not None and found not in _INTEGERS:
                raise DirectXRefusal(
                    f"{prefix} {role} argument must be scalar int64_t or uint64_t, got {found}"
                )
        if original is None or len(args) <= original:
            return
        found = self.hlsl_wide_byte_atomic_type(args[original])
        if found is not None and found not in _WIDE:
            raise DirectXRefusal(
                f"{prefix} original argument must be scalar int64_t or uint64_t, got {found}"
            )
        if not self.hlsl_typed_buffer_atomic_original_is_lvalue(args[original]):
            raise DirectXRefusal(
                f"{prefix} original argument must be an assignable scalar int64_t or uint64_t target"
            )
