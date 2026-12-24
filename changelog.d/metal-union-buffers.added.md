- Metal unions translate to HLSL and GLSL inside device and constant buffers, with the bytes that Metal gives them and
  the members beside them. A member can be a `typedef`, a structure with vectors, packed vectors or arrays, or a named
  member of an unnamed structure type, and a union can be two bytes long, such as `union { half f; ushort u; }`. These
  were refused, or in HLSL and GLSL placed the members after a union at other offsets than Metal. A buffer that holds a
  union beside `half` or 16-bit members is refused in HLSL when its elements would lie at other offsets, as one without
  a union is.
