Round binary16 `fma` once in HLSL output, including vector calls. This avoids double rounding when a Direct3D driver computes `mad` through binary32.
