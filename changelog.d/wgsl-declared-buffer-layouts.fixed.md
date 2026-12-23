WGSL output reads and writes storage buffers marked `@buffer_layout(metal)` or `@buffer_layout(hlsl_structured)` at
the marked offsets and stride, as 32-bit words, or refuses them with `project.translate.structured-layout-unsupported`.
It used to declare the element struct unchanged, so a Metal `{ float3 a; float b; }` or an HLSL `{ float a; float3 b; }`
buffer read other bytes than the host wrote.
