A `cbuffer` without a register no longer gets the OpenGL binding of a `ConstantBuffer<T>` variable in GLSL output, and `(float[2][3])0` gives a valid GLSL constructor.
