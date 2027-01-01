SPIR-V output gives an HLSL `ConstantBuffer<T>` its own block type when another `cbuffer` holds a member or an array of `T`. Vulkan can now read the two buffers independently.
