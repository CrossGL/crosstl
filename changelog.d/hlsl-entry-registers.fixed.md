HLSL output accepts resources that share a register when no entry point uses
both, such as the constant buffers at index 0 of two Metal kernels, or of a
vertex and a pixel shader. It refused them as conflicting bindings. Each entry
point copies only the block it reads. Ray tracing entry points compile as one
library, so their registers must still differ.
