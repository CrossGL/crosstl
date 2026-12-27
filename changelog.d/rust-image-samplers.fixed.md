Rust input keeps a sampled `Image!` separate from its `Sampler`. Two images that use the same sampler now keep all three bindings when their GLSL output is compiled for Vulkan (#5939).
