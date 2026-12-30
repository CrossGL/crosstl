- HLSL's `TextureBuffer<T>` is a constant buffer with HLSL's packing in the output for every other language, as a
  `tbuffer` block already was. The output declared a `TextureBuffer<T>`, which only HLSL has.
- A function that takes a `ConstantBuffer<T>` or a `TextureBuffer<T>` gets the value of the buffer outside HLSL output.
  Metal output named a type that Metal doesn't have, and SPIR-V and WGSL refused the program.
- A `tbuffer` in OpenGL output no longer gets the binding of a constant buffer that is declared as an object.
