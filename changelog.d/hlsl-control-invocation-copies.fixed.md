HLSL output accepts a tessellation control stage that writes its point through a
copy of `gl_InvocationID`, such as `uint id = uint(gl_InvocationID)`.
