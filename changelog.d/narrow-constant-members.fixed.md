HLSL output reads 8-bit members of a Metal `constant` structure, which it refused. OpenGL output reads such structures from the source's bytes with `narrow_buffer_layout="source"`.
