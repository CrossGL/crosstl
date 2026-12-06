A matrix ``select`` whose value argument is a call to a user function with no
side effects now lowers to a conditional on Metal, WGSL, Slang and GLSL
instead of refusing; only a value argument that can write or discard still
refuses. A
matrix constructor in a value argument lowers on Metal too (#4525).
