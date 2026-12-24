`f16tof32(f32tof16(x))` rounds on Vulkan drivers that remove the pair of conversions, and a `dot4add_i8packed` result stored in an unsigned variable is converted in WGSL.
