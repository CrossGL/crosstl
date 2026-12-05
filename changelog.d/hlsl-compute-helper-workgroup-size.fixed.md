HLSL compute helpers now receive the workgroup size from the entry point that calls them. This works for fixed sizes and for sizes the host defines when compiling the shader (#5257).
