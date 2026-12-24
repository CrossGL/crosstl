Slang output reads `gl_WorkGroupSize` in a helper function as
`uint3(WorkgroupSize())`, as it does in a compute entry point, instead of
refusing the shader.
