HLSL texels of writable textures translate inside expressions, such as `x = t[p] = v` and `t[p]++`, and as arguments of
`inout` and `out` parameters. `InterlockedCompareStore` on a texture and `Load` with a status of narrow texels translate
as well, and `t[i++] += v` evaluates its coordinate once.
