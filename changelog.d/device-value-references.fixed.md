Metal arguments such as `device uint& count` and `const device float3& origin`
bind element 0 of a buffer on every target. HLSL, GLSL and Slang output refused
several of them, and references to structures kept the target's layout instead of
Metal's.
