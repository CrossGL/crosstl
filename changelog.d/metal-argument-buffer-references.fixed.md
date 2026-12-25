- Metal argument buffers with members that refer to other buffers (`constant Uniforms& uniforms`, `device float& total`)
  translate as if the members were pointers. CUDA, HIP and Mojo output no longer copies such data into the structure,
  and the other targets bind the buffer that the host encoded.
- Metal output accepts writes and atomic operations through the `device` pointers and references of a structure in
  `constant` memory, and keeps `alignof` of a structure that holds pointers.
