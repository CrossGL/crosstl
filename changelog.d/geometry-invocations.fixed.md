Rust and SPIR-V geometry shaders now declare the default invocation count of one, so Vulkan pipelines can use them without an explicit invocation layout. Rust rejects invalid explicit counts.
