The HLSL generator reuses read-only program and function walks while analyzing resources. Shared subtrees no longer multiply the memory used to retain these walks in HLSL and GLSL.
