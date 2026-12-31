Compare triangle-domain tessellation evaluation on Vulkan for GLSL, HLSL, Slang, SPIR-V and Rust.
Check the original shader and its translation against all four patches, including level inputs, corner order
and untouched pixels. Use the same validated, optimized rust-gpu profile on both sides.
