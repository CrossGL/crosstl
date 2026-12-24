Slang modules that declare a `cbuffer` after or between other resources keep the Vulkan
bindings slangc gives them in SPIR-V, WGSL, Rust and Slang output. CrossTL used to number the
constant buffers first, so a host's descriptors reached the wrong resources (#5434, #5435, #5472).
HLSL's `[[vk::binding(n, set)]]` now also sets the binding in WGSL, Rust and Slang output, next
to a different `register`.
An omitted `set` is 0, as in DXC, also where the `register` names another space.
