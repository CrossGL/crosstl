SPIR-V and WGSL output translates half-precision arithmetic on values read
through a pointer, such as `block->scale / 16.h` and `half4x4(*matrix)`, which
was refused as an operand of unknown type (#5489).
WGSL output puts parentheses around a dereferenced pointer before an index or a
member.
