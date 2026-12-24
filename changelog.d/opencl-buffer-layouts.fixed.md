OpenCL C kernel buffers whose element holds a `float3` before another member
keep the offsets the host uses in GLSL, SPIR-V, WGSL and Slang output, where they
were read at other offsets. The `packed`, `aligned` and `#pragma pack` attributes
of a struct and its members are honoured, an element no CrossGL buffer layout
describes is refused, and `sizeof` counts a three-component vector as four
components.
