GLSL's `textureQueryLod` on arrays of textures and on shadow samplers translates to HLSL, OpenGL, Metal and Slang, and so
do offsets, projections and gradients on one-dimensional shadow samplers and integer textures. WGSL output takes gather
offsets from a constant array, and refuses offsets on one-dimensional textures, which WGSL has not.
