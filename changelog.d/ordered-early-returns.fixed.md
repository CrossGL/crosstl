Fragment shaders with rasterizer-ordered resources that return early translate to GLSL and SPIR-V: the critical section is opened and closed around a call of the shader's body.
