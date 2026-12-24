Rust and Mojo output bind a GLSL or SPIR-V std430 storage block as a buffer of its elements. Rust refused such a block,
and Mojo wrote it as a local variable of the kernel, so nothing the shader stored reached the buffer (#5422, #5423).
Mojo output also refuses a std430 buffer whose members Mojo would place at other bytes, such as `{ vec3 a; float b; }`.
