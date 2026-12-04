Slang input imports the core module's `bit_cast<T>`, `reinterpret<T>` and `floatCast<T>` between 32-bit scalars or
vectors as CrossGL bit casts (`floatBitsToInt`, `uintBitsToFloat`, ...) or conversions, and drops calls of the empty
`unused` and `unmodified` marker functions. Casts of 16- or 64-bit values, structures or operands of unknown type, and
marker calls whose argument has an effect, are refused.
