HLSL output types each node of an operator expression once while it generates the expression. Generating
`c32 + z * (c31 + z * (... c0))` typed the whole tree again at every level, so the time grew with the square of the
depth: a Horner polynomial of depth 32 now takes 0.2 s instead of 1.1 s, and a CUDA sum of 250 terms 0.6 s instead
of 15 s. The generated HLSL is unchanged.
