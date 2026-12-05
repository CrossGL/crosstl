Every output except CrossGL now refuses, with `member-placement-unsupported`, a
storage buffer whose element struct, or buffer-block struct, carries `@offset`
or `@align` placements that move a member from where the buffer's layout puts
it, such as HLSL `[[vk::offset(16)]]` in a `StructuredBuffer` element or GLSL
`layout(offset = 16)` in a buffer block. Previously, every generator declared
the struct without the placement and read the member from other bytes (#5253).
Placements that agree with the buffer's layout are still accepted.
