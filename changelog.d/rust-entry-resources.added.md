- Rust output binds the textures, images and samplers that CUDA, HIP and Metal kernels take as parameters, storage
  images without a format, as HLSL, Slang, Metal and OpenCL C declare them, and every resource of a Metal vertex or
  fragment function. It refused them.
- Rust output translates files with several kernels whose parameters use the same names or slots. It refused CUDA, HIP
  and OpenCL files, and gave a Metal kernel another kernel's slot when a buffer of the same name had another index.
- A CUDA or HIP kernel whose value parameter has the name of another kernel's is no longer refused in Slang and WGSL
  output.
