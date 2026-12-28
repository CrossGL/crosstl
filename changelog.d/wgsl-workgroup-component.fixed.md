WGSL output reads a literal `gl_WorkGroupSize` index directly from its dimension. This keeps the pipeline override live and avoids a Naga failure when compiling specialized SPIR-V workgroup sizes.
