OpenGL output reads the 8- and 16-bit members of a constant buffer from the bytes that the source language gives them,
as every other target does. Before, each such member took 32 bits, and the members after it moved. HLSL output no longer
writes a `packoffset` that DXC refuses for a vector of 16-bit numbers.
