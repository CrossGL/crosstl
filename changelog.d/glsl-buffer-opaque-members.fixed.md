GLSL, GLSL ES and WebGL output refuse a storage buffer whose element type holds a texture, sampler, image or atomic
counter, such as a Metal argument buffer of textures, with a typed diagnostic instead of writing a block that glslang
rejects: GLSL interface blocks cannot hold opaque types.
