`abs` and `sign` of unsigned integers, which HLSL accepts, are written for the targets that have neither. SPIR-V output returned -1 for the `sign` of numbers above 2147483647.
