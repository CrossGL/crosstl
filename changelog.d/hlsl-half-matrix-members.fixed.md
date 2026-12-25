HLSL output of Metal buffers whose structures hold `packed_half3`, `ushort3` or `half2x2` members no longer fails, a
column of a half matrix beside other half members is stored as halves instead of their bit patterns, and `p[i].m[0][1] =
v` works in a buffer whose padding is declared.
