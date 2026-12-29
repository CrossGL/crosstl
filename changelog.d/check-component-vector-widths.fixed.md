CrossGL now reports mismatched vector widths in component-wise math calls before code generation, including a vector exponent that HLSL could silently truncate in `ldexp`.
