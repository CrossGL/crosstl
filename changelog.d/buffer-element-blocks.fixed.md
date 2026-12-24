Rust and Mojo output bind every std430 storage block of a GLSL or SPIR-V source whose members are all sized, or that is
one runtime array, as a buffer of its elements. Before, Rust refused most of them, and Mojo wrote them as local variables
of the kernel, so nothing the shader stored reached the buffer (#5422, #5423). Mojo output also refuses a std140 block
and a std430 buffer whose members Mojo would place at other bytes, such as `{ vec3 a; float b; }`.
