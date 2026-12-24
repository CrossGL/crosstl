SPIR-V and HLSL output accepts `long` and `ulong` members, their vectors and
arrays in uniform blocks that keep another language's layout, such as a Metal
`constant` struct. These translations were refused before (#5483).
