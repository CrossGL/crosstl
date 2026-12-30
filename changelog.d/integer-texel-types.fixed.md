HLSL output keeps the integer type of texels in expressions such as `-t[p]`, and writes the exchange of a floating-point
texel as `InterlockedExchange`. SPIR-V output finds texels of cube map arrays with three coordinates.
