Slang and SPIR-V output accept compute shaders with HLSL's `[WaveSize(...)]`. Slang output keeps the attribute for one
size. For a range, and in SPIR-V, the shader returns at once when it runs with another wave size (#3154).
