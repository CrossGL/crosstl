HLSL output reads and writes an array of structured buffers without a declared
layout by std430 rules, as it does a single buffer and as every other target
does. `StructuredBuffer<vec3> b[2]` used to take HLSL's 12-byte stride. An
array of buffers, or one buffer of it, can also be passed to a function when
the buffer is stored as words.
