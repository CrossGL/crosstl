HLSL's 16-bit arithmetic keeps its 16 bits: in `h * 0.1`, `u + 1`, `~u / v` and `max(i, u)` a literal takes the type of
a 16-bit operand, and mixed operands convert as DXC converts them. Before, such expressions were computed in 32 bits in
every target.
