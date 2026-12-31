- Metal output takes an HLSL structure that both a constant buffer and a structured buffer hold; the structured buffer
  becomes words that are read and written at HLSL's offsets.
- Metal output gives each value of `Light l = {...}` to its member where the structure has padding or arrays of
  registers, in functions, constants and GLSL's storage blocks. It gave them to the padding.
- Metal output takes HLSL constant buffers whose arrays of structures, matrices or 64-bit integers, or whose nested
  structures, share their last register with the next member, and stores to elements of such arrays.
