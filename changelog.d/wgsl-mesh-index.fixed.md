WGSL mesh shaders now provide a single local invocation index for both
workgroup initialization and mesh export. This avoids duplicate Vulkan built-in
inputs when Naga compiles a mesh stage that only reads the thread ID.
