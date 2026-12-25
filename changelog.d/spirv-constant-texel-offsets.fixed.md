SPIR-V output accepts any constant integer expression as a texel offset, such
as `textureOffset(line, u, -1)` on a 1D texture or `STEP + 1` with a constant
`STEP`. It used to refuse them as non-constant offsets (#4434).
