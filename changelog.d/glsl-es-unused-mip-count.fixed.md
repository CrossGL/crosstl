GLSL ES and WebGL 2 now translate HLSL GetDimensions calls that use the texture dimensions and discard the mip count. Queries with an observable mip count still report an unsupported operation.
